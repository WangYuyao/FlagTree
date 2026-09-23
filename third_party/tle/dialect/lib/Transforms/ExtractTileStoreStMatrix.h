//===----------------------------------------------------------------------===//
// Shared NVIDIA stmatrix feasibility analysis for tle.extract_tile_store.
//===----------------------------------------------------------------------===//

#ifndef TRITON_TLE_EXTRACT_TILE_STORE_STMATRIX_H
#define TRITON_TLE_EXTRACT_TILE_STORE_STMATRIX_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "tle/dialect/include/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace mlir::triton::tle::detail {

namespace ttg = mlir::triton::gpu;

struct StMatrixStorePlan {
  LinearLayout storeLayout;
  std::vector<std::vector<unsigned>> sourceRegs;
  bool transpose;
};

// A generic function argument is not assumed uniform: this may be a device
// function called with lane-dependent data.
inline bool isUniformExtractTileStoreIndex(Value value, unsigned depth = 0) {
  if (depth > 24)
    return false;
  APInt constant;
  if (matchPattern(value, m_ConstantInt(&constant)))
    return true;
  if (auto arg = dyn_cast<BlockArgument>(value)) {
    auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
    if (!loop || arg.getArgNumber() != 0)
      return false;
    return isUniformExtractTileStoreIndex(loop.getLowerBound(), depth + 1) &&
           isUniformExtractTileStoreIndex(loop.getUpperBound(), depth + 1) &&
           isUniformExtractTileStoreIndex(loop.getStep(), depth + 1);
  }
  Operation *def = value.getDefiningOp();
  if (!def)
    return false;
  StringRef name = def->getName().getStringRef();
  if (name == "tt.get_program_id" || name == "tt.get_num_programs")
    return true;
  if (def->getName().getDialectNamespace() != "arith" ||
      def->getNumRegions() != 0 || def->getNumOperands() == 0)
    return false;
  return llvm::all_of(def->getOperands(), [&](Value operand) {
    return isUniformExtractTileStoreIndex(operand, depth + 1);
  });
}

inline bool hasUniformExtractTileStoreControlFlow(Operation *op) {
  for (Operation *parent = op->getParentOp(); parent;
       parent = parent->getParentOp()) {
    if (auto loop = dyn_cast<scf::ForOp>(parent)) {
      if (!isUniformExtractTileStoreIndex(loop.getLowerBound()) ||
          !isUniformExtractTileStoreIndex(loop.getUpperBound()) ||
          !isUniformExtractTileStoreIndex(loop.getStep()))
        return false;
    } else if (auto branch = dyn_cast<scf::IfOp>(parent)) {
      if (!isUniformExtractTileStoreIndex(branch.getCondition()))
        return false;
    } else if (isa<scf::WhileOp>(parent)) {
      bool insideWarpSpecialize = false;
      for (Operation *ancestor = parent->getParentOp(); ancestor;
           ancestor = ancestor->getParentOp()) {
        StringRef name = ancestor->getName().getStringRef();
        if (name == "ttg.warp_specialize" ||
            name == "ttg.warp_specialize.partitions") {
          insideWarpSpecialize = true;
          break;
        }
      }
      if (!insideWarpSpecialize)
        return false;
      continue;
    } else {
      StringRef name = parent->getName().getStringRef();
      if (name == "tt.func" || name == "llvm.func" ||
          name == "ttg.warp_specialize" ||
          name == "ttg.warp_specialize.partitions" || name == "builtin.module")
        continue;
      return false;
    }
  }
  return true;
}

// Equivalent to SharedMemoryObject::getMaskSpanOffsets, kept at the layout
// analysis level so the TTGIR fusion pass does not depend on LLVM conversion.
inline uint64_t getExtractTileStoreMaskSpan(ttg::MemDescType dstTy) {
  auto shape = dstTy.getShape();
  auto allocShape = dstTy.getAllocShape();
  if (allocShape.size() < shape.size() || allocShape.size() - shape.size() > 1)
    return ~uint64_t(0);
  allocShape = allocShape.take_back(shape.size());
  if (allocShape == shape)
    return 0;
  if (isa<ttg::PaddedSharedEncodingAttr>(dstTy.getEncoding()))
    return ~uint64_t(0);

  auto *ctx = dstTy.getContext();
  auto dimNames = standardOutDimNames(ctx, shape.size());
  auto kOffset = StringAttr::get(ctx, "offset");
  LinearLayout totalLayout =
      ttg::toLinearLayout(allocShape, dstTy.getEncoding());
  totalLayout = totalLayout.sublayout({kOffset}, dimNames);
  LinearLayout inverse = totalLayout.invert();
  SmallVector<std::pair<StringAttr, int32_t>> logicalOffsets;
  for (StringAttr dim : dimNames)
    logicalOffsets.push_back({dim, 0});

  uint64_t mask = 0;
  for (auto [dim, extents] : llvm::enumerate(llvm::zip(shape, allocShape))) {
    auto [viewExtent, allocExtent] = extents;
    for (int bit = llvm::Log2_32(viewExtent); bit < llvm::Log2_32(allocExtent);
         ++bit) {
      logicalOffsets[dim].second = 1 << bit;
      mask |= inverse.apply(logicalOffsets)[0].second;
    }
    logicalOffsets[dim].second = 0;
  }
  return mask;
}

// Match the fixed 16-bit NVIDIA stmatrix row/transpose candidates.
inline LogicalResult
matchExtractTileStoreStMatrixLayout(LinearLayout cvt, bool transpose,
                                    uint64_t maskSpanAffineOffset) {
  auto *ctx = cvt.getInDimNames().begin()->getContext();
  auto S = [ctx](StringRef name) { return StringAttr::get(ctx, name); };
  auto kReg = S("register"), kLane = S("lane"), kWarp = S("warp");
  auto kOffset = S("offset");
  if (cvt.hasInDim(S("block")) || !cvt.hasInDim(kReg) || !cvt.hasInDim(kLane) ||
      !cvt.hasInDim(kWarp) || cvt.getInDimSize(kLane) != 32 ||
      cvt.getNumOutDims() != 1 || !cvt.hasOutDim(kOffset))
    return failure();

  SmallVector<int32_t> laneContig =
      transpose ? SmallVector<int32_t>{2, 3, 4} : SmallVector<int32_t>{0, 1};
  SmallVector<int32_t> laneAddr =
      transpose ? SmallVector<int32_t>{0, 1} : SmallVector<int32_t>{2, 3, 4};
  SmallVector<size_t> laneOrder;
  for (int32_t laneBit : laneContig) {
    if (laneBit < 0 || laneBit >= cvt.getInDimSizeLog2(kLane) ||
        llvm::is_contained(laneOrder, size_t(laneBit)))
      return failure();
    laneOrder.push_back(laneBit);
  }
  for (int i = 0; i < cvt.getInDimSizeLog2(kLane); ++i)
    if (!llvm::is_contained(laneOrder, size_t(i)))
      laneOrder.push_back(i);
  cvt = ColumnAction(laneOrder, kLane, cvt.getInDimSizeLog2(kLane)).apply(cvt);

  constexpr int bitwidth = 16;
  int registerBases = llvm::Log2_32(128 / bitwidth) - laneContig.size();
  int addressRegisterBases = 3 - laneAddr.size();
  if (registerBases < 0 || addressRegisterBases < 0 ||
      registerBases + addressRegisterBases > cvt.getInDimSizeLog2(kReg))
    return failure();
  LinearLayout tile =
      LinearLayout::identity1D(1 << registerBases, kReg, kOffset) *
      LinearLayout::identity1D(1 << laneContig.size(), kLane, kOffset);
  auto permutation = regPermForDivide(cvt, tile, /*left=*/true);
  if (!permutation || !divideLeft(permutation->apply(cvt), tile))
    return failure();
  if (maskSpanAffineOffset & (tile.getOutDimSize(kOffset) - 1))
    return failure();
  return success();
}

inline FailureOr<StMatrixStorePlan>
buildStMatrixStorePlan(RankedTensorType srcTy, ttg::MemDescType dstTy,
                       Value indexValue, ArrayRef<int64_t> shape,
                       Operation *controlFlowAnchor, bool supportsStMatrix) {
  if (!srcTy || !dstTy || srcTy.getRank() != 2 || dstTy.getRank() != 2 ||
      !isa<ttg::NvidiaMmaEncodingAttr>(srcTy.getEncoding()) ||
      !supportsStMatrix ||
      !isa<ttg::SharedMemorySpaceAttr>(dstTy.getMemorySpace()) ||
      !dstTy.getMutableMemory() ||
      srcTy.getElementType() != dstTy.getElementType() ||
      !isa<IntegerType, FloatType>(srcTy.getElementType()) ||
      srcTy.getElementType().getIntOrFloatBitWidth() != 16 ||
      isa<ttg::PaddedSharedEncodingAttr>(dstTy.getEncoding()) ||
      !hasUniformExtractTileStoreControlFlow(controlFlowAnchor))
    return failure();

  if (shape.size() != 2 || !llvm::equal(shape, dstTy.getShape()))
    return failure();
  auto allocShape = dstTy.getAllocShape();
  if (allocShape.size() < 2 || allocShape.size() > 3)
    return failure();
  std::optional<uint32_t> staticIndex;
  APInt index;
  if (matchPattern(indexValue, m_ConstantInt(&index)))
    staticIndex = uint32_t(index.zextOrTrunc(32).getZExtValue());
  else if (!isUniformExtractTileStoreIndex(indexValue))
    return failure();

  auto *ctx = srcTy.getContext();
  auto kReg = StringAttr::get(ctx, "register");
  auto kLane = StringAttr::get(ctx, "lane");
  auto kWarp = StringAttr::get(ctx, "warp");
  auto kBlock = StringAttr::get(ctx, "block");
  auto dimNames = standardOutDimNames(ctx, 2);
  LinearLayout srcLayout = ttg::toLinearLayout(srcTy).transposeOuts(dimNames);
  if (!srcLayout.hasInDim(kReg) || !srcLayout.hasInDim(kLane) ||
      !srcLayout.hasInDim(kWarp) || !srcLayout.hasInDim(kBlock) ||
      srcLayout.getInDimSize(kBlock) != 1 ||
      srcLayout.getInDimSize(kLane) != 32 || !srcLayout.isInjective() ||
      !srcLayout.isSurjective())
    return failure();
  for (StringAttr dim : srcLayout.getInDimNames())
    if (dim != kReg && dim != kLane && dim != kWarp && dim != kBlock)
      return failure();

  auto powerOfTwo = [](int64_t size) {
    return size > 0 && llvm::isPowerOf2_64(uint64_t(size));
  };
  auto srcShape = srcTy.getShape();
  for (unsigned d = 0; d < 2; ++d)
    if (!powerOfTwo(srcShape[d]) || !powerOfTwo(shape[d]) ||
        srcShape[d] > (int64_t{1} << 30) || shape[d] > srcShape[d])
      return failure();
  if (srcLayout.getInDimSizeLog2(kReg) > 12)
    return failure();
  uint64_t gridN = srcShape[1] / shape[1];
  uint64_t numTiles = (srcShape[0] / shape[0]) * gridN;
  if ((staticIndex && *staticIndex >= numTiles) ||
      (!staticIndex && numTiles > 8))
    return failure();

  LinearLayout tileLayout = ttg::toLinearLayout(shape, srcTy.getEncoding())
                                .transposeOuts(dimNames)
                                .removeZeroBasesAlongDim(kReg);
  if (!tileLayout.isInvertible() ||
      tileLayout.getInDimSize(kLane) != srcLayout.getInDimSize(kLane) ||
      tileLayout.getInDimSize(kWarp) != srcLayout.getInDimSize(kWarp) ||
      tileLayout.getInDimSize(kBlock) != 1)
    return failure();

  LinearLayout srcInverse = srcLayout.invert();
  LinearLayout ownerMap = tileLayout.compose(srcInverse);
  auto registerMap = ownerMap.quotient({kLane, kWarp, kBlock});
  if (!registerMap || !registerMap->isInjective() ||
      !registerMap->hasInDim(kReg) || !registerMap->hasOutDim(kReg))
    return failure();
  auto coord = [](ArrayRef<std::pair<StringAttr, int32_t>> values,
                  StringAttr dim) -> int32_t {
    auto it = llvm::find_if(
        values, [&](const auto &entry) { return entry.first == dim; });
    assert(it != values.end());
    return it->second;
  };
  SmallVector<unsigned> zeroOriginRegs;
  for (unsigned reg = 0; reg < unsigned(tileLayout.getInDimSize(kReg)); ++reg) {
    auto sourceReg = registerMap->apply({{kReg, int32_t(reg)}});
    zeroOriginRegs.push_back(unsigned(coord(sourceReg, kReg)));
  }

  std::vector<std::vector<unsigned>> sourceRegs;
  unsigned rows = staticIndex ? 1 : unsigned(numTiles);
  for (unsigned row = 0; row < rows; ++row) {
    uint64_t index = staticIndex ? *staticIndex : row;
    int32_t originM = int32_t((index / gridN) * shape[0]);
    int32_t originN = int32_t((index % gridN) * shape[1]);
    auto owner =
        srcInverse.apply({{dimNames[0], originM}, {dimNames[1], originN}});
    if (coord(owner, kLane) != 0 || coord(owner, kWarp) != 0 ||
        coord(owner, kBlock) != 0)
      return failure();
    unsigned originReg = unsigned(coord(owner, kReg));
    std::vector<unsigned> selected;
    selected.reserve(zeroOriginRegs.size());
    for (unsigned reg : zeroOriginRegs)
      selected.push_back(reg ^ originReg);
    sourceRegs.push_back(std::move(selected));
  }

  LinearLayout memLayout = ttg::toLinearLayout(dstTy);
  auto cvt = tileLayout.invertAndCompose(memLayout);
  auto localCvt = cvt.quotient({kBlock});
  if (!localCvt)
    return failure();
  uint64_t maskSpan = getExtractTileStoreMaskSpan(dstTy);
  for (bool transpose : {false, true})
    if (succeeded(matchExtractTileStoreStMatrixLayout(*localCvt, transpose,
                                                      maskSpan)))
      return StMatrixStorePlan{*localCvt, std::move(sourceRegs), transpose};
  return failure();
}

inline FailureOr<StMatrixStorePlan>
buildStMatrixStorePlan(ExtractTileStoreOp op, bool supportsStMatrix) {
  return buildStMatrixStorePlan(
      dyn_cast<RankedTensorType>(op.getSrc().getType()),
      dyn_cast<ttg::MemDescType>(op.getDst().getType()), op.getIndex(),
      op.getTileShape(), op, supportsStMatrix);
}

} // namespace mlir::triton::tle::detail

#endif // TRITON_TLE_EXTRACT_TILE_STORE_STMATRIX_H
