// NVIDIA backend only. This source lives beside the TLE fusion pass, but is
// compiled exclusively by TritonNVIDIAGPUToLLVM when FLAGTREE_TLE is enabled.
// Requires NVIDIA TargetInfo and lowerLdStMatrix. Both the matrix fast path
// and scalar fallback are registered together; no scratch relay is introduced.
#ifdef __TLE__
/*
 * Copyright 2025-     FlagOS Contributors
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sublicense, and/or sell copies of the Software, and to permit
 * persons to whom the Software is furnished to do so, subject to the
 * following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */


#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "tle/dialect/include/IR/Dialect.h"
#include "tle/dialect/include/Transforms/PatternTleToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/TargetInfoBase.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/ADT/STLExtras.h"
#include "../../../../nvidia/lib/TritonNVIDIAGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "../../../../nvidia/lib/TritonNVIDIAGPUToLLVM/Utility.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"

using namespace mlir;
using namespace mlir::triton;

namespace {

namespace ttg = mlir::triton::gpu;
using namespace mlir::triton::tle;

/// Map a logical coordinate in the destination tile to a byte offset in the
/// concrete shared-memory object.  This mirrors LocalPointersOpToLLVM so that
/// memdesc views, swizzles, and padding are honored instead of treating the
/// destination as a flat scratch allocation.
static FailureOr<Value> computeSharedByteOffset(
    Location loc, ArrayRef<Value> tileCoords, ttg::MemDescType memDescTy,
    const SharedMemoryObject &smemObj, Type llvmElemTy,
    ConversionPatternRewriter &rewriter) {
  auto *ctx = rewriter.getContext();
  TritonLLVMOpBuilder b(loc, rewriter);
  auto i32Ty = rewriter.getI32Type();
  auto ensureI32 = [&](Value value) -> Value {
    if (value.getType() == i32Ty)
      return value;
    auto intTy = dyn_cast<IntegerType>(value.getType());
    if (!intTy)
      return Value();
    if (intTy.getWidth() > 32)
      return rewriter.create<LLVM::TruncOp>(loc, i32Ty, value);
    if (intTy.isUnsigned())
      return rewriter.create<LLVM::ZExtOp>(loc, i32Ty, value);
    return rewriter.create<LLVM::SExtOp>(loc, i32Ty, value);
  };

  auto smemOffsets = smemObj.getOffsets();
  if (smemOffsets.size() != tileCoords.size())
    return failure();

  SmallVector<Value> logicalCoords;
  logicalCoords.reserve(tileCoords.size());
  for (auto [coord, offset] : llvm::zip_equal(tileCoords, smemOffsets)) {
    Value coordI32 = ensureI32(coord);
    Value offsetI32 = ensureI32(offset);
    if (!coordI32 || !offsetI32)
      return failure();
    logicalCoords.push_back(b.add(coordI32, offsetI32));
  }

  Value elemOffset;
  auto sharedEnc = cast<ttg::SharedEncodingTrait>(memDescTy.getEncoding());
  if (auto paddedEnc = dyn_cast<ttg::PaddedSharedEncodingAttr>(sharedEnc)) {
    SmallVector<unsigned> shape;
    for (int64_t dim : memDescTy.getShape())
      shape.push_back(static_cast<unsigned>(dim));
    auto order = ttg::getOrder(sharedEnc, memDescTy.getShape());
    elemOffset = LLVM::linearize(rewriter, loc, logicalCoords, shape, order);
  } else {
    auto kOffset = StringAttr::get(ctx, "offset");
    auto dimNames = standardOutDimNames(ctx, memDescTy.getRank());
    SmallVector<std::pair<StringAttr, Value>> namedCoords;
    for (auto [dim, coord] : llvm::zip_equal(dimNames, logicalCoords))
      namedCoords.push_back(std::make_pair(dim, coord));

    LinearLayout sharedLayout = ttg::toLinearLayout(memDescTy);
    sharedLayout = sharedLayout.sublayout({kOffset}, dimNames);
    LinearLayout inverse = sharedLayout.invert();

    SmallVector<std::pair<StringAttr, Value>> orderedCoords;
    orderedCoords.reserve(inverse.getNumInDims());
    for (StringAttr inDim : inverse.getInDimNames()) {
      auto it = llvm::find_if(namedCoords, [&](const auto &entry) {
        return entry.first == inDim;
      });
      if (it == namedCoords.end())
        return failure();
      orderedCoords.push_back(*it);
    }

    auto mapped = applyLinearLayout(loc, rewriter, inverse, orderedCoords);
    auto it = llvm::find_if(mapped, [&](const auto &entry) {
      return entry.first == kOffset;
    });
    if (it == mapped.end())
      return failure();
    elemOffset = it->second;
  }

  int elemBits = llvmElemTy.getIntOrFloatBitWidth();
  if (elemBits % 8 != 0)
    return failure();
  int elemBytes = elemBits / 8;
  Value byteOffset = elemOffset;
  if (elemBytes > 1)
    byteOffset = b.mul(byteOffset, b.i32_val(elemBytes));
  if (auto paddedEnc = dyn_cast<ttg::PaddedSharedEncodingAttr>(sharedEnc)) {
    Value padding = emitPadding(loc, rewriter, paddedEnc, elemBits, byteOffset,
                                /*offsetInBytes=*/true);
    byteOffset = b.add(byteOffset, padding);
  }
  return byteOffset;
}

struct ExtractTileStoreOpConversion
    : public ConvertOpToLLVMPattern<ExtractTileStoreOp> {
  ExtractTileStoreOpConversion(LLVMTypeConverter &typeConverter,
                               const TargetInfoBase &targetInfo,
                               PatternBenefit benefit)
      : ConvertOpToLLVMPattern(typeConverter, benefit),
        targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(ExtractTileStoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto srcTy = dyn_cast<RankedTensorType>(op.getSrc().getType());
    auto dstTy = dyn_cast<ttg::MemDescType>(op.getDst().getType());
    if (!srcTy || !dstTy)
      return rewriter.notifyMatchFailure(op, "expected tensor and memdesc types");
    if (!isa<ttg::NvidiaMmaEncodingAttr>(srcTy.getEncoding()))
      return rewriter.notifyMatchFailure(op, "source is not an MMA layout");

    ArrayRef<int64_t> srcShape = srcTy.getShape();
    ArrayRef<int64_t> tileShape = op.getTileShape();
    int rank = srcTy.getRank();
    if (tileShape.size() != static_cast<size_t>(rank))
      return rewriter.notifyMatchFailure(op, "tile rank mismatch");

    Type llvmElemTy = getTypeConverter()->convertType(srcTy.getElementType());
    if (!llvmElemTy)
      return rewriter.notifyMatchFailure(op, "failed to convert element type");
    if (!isa<IntegerType, FloatType>(llvmElemTy))
      return rewriter.notifyMatchFailure(op,
                                         "expected an integer or float element");
    int elemBits = llvmElemTy.getIntOrFloatBitWidth();
    if (elemBits % 8 != 0)
      return rewriter.notifyMatchFailure(op, "element type is not byte addressable");
    int elemBytes = elemBits / 8;

    auto sourceValues = unpackLLElements(loc, adaptor.getSrc(), rewriter);
    auto sourceCoords = emitIndices(loc, rewriter, targetInfo,
                                    srcTy.getEncoding(), srcTy,
                                    /*withCTAOffset=*/false);
    if (sourceValues.size() != sourceCoords.size())
      return rewriter.notifyMatchFailure(op,
                                         "source value/index count mismatch");

    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getDst(), llvmElemTy, rewriter);
    auto i1Ty = rewriter.getI1Type();
    auto i8Ty = rewriter.getIntegerType(8);
    auto i32Ty = rewriter.getI32Type();
    auto smemPtrTy =
        LLVM::LLVMPointerType::get(rewriter.getContext(),
                                  targetInfo.getSharedAddressSpace());

    // Decode the row-major linear tile index exactly as extract_tile does.
    SmallVector<int64_t> logicalGrid(rank), suffix(rank, 1);
    for (int dim = 0; dim < rank; ++dim)
      logicalGrid[dim] = srcShape[dim] / tileShape[dim];
    for (int dim = rank - 2; dim >= 0; --dim)
      suffix[dim] = suffix[dim + 1] * logicalGrid[dim + 1];

    Value dynamicIndex = adaptor.getIndex();
    auto indexTy = dyn_cast<IntegerType>(dynamicIndex.getType());
    if (!indexTy)
      return rewriter.notifyMatchFailure(op, "index did not lower to an integer");
    if (indexTy.getWidth() > 32)
      dynamicIndex = rewriter.create<LLVM::TruncOp>(loc, i32Ty, dynamicIndex);
    else if (indexTy.getWidth() < 32)
      dynamicIndex = rewriter.create<LLVM::ZExtOp>(loc, i32Ty, dynamicIndex);

    SmallVector<Value> tileStarts(rank), tileEnds(rank);
    for (int dim = 0; dim < rank; ++dim) {
      Value suffixValue = rewriter.create<LLVM::ConstantOp>(
          loc, i32Ty, rewriter.getI32IntegerAttr(suffix[dim]));
      Value gridValue = rewriter.create<LLVM::ConstantOp>(
          loc, i32Ty, rewriter.getI32IntegerAttr(logicalGrid[dim]));
      Value extentValue = rewriter.create<LLVM::ConstantOp>(
          loc, i32Ty, rewriter.getI32IntegerAttr(tileShape[dim]));
      Value tileCoord = rewriter.create<LLVM::UDivOp>(
          loc, i32Ty, dynamicIndex, suffixValue);
      tileCoord = rewriter.create<LLVM::URemOp>(loc, i32Ty, tileCoord,
                                                gridValue);
      tileStarts[dim] = rewriter.create<LLVM::MulOp>(
          loc, i32Ty, tileCoord, extentValue);
      tileEnds[dim] = rewriter.create<LLVM::AddOp>(
          loc, i32Ty, tileStarts[dim], extentValue);
    }

    // Every source owner writes its selected values straight to the final
    // memdesc.  There is no destination register layout and no relay readback.
    for (auto [sourceValue, coordinates] :
         llvm::zip_equal(sourceValues, sourceCoords)) {
      if (coordinates.size() != static_cast<size_t>(rank))
        return rewriter.notifyMatchFailure(op, "source coordinate rank mismatch");

      Value inTile = rewriter.create<LLVM::ConstantOp>(
          loc, i1Ty, rewriter.getIntegerAttr(i1Ty, 1));
      SmallVector<Value> tileCoords;
      tileCoords.reserve(rank);
      for (int dim = 0; dim < rank; ++dim) {
        Value ge = rewriter.create<LLVM::ICmpOp>(
            loc, LLVM::ICmpPredicate::uge, coordinates[dim], tileStarts[dim]);
        Value lt = rewriter.create<LLVM::ICmpOp>(
            loc, LLVM::ICmpPredicate::ult, coordinates[dim], tileEnds[dim]);
        inTile = rewriter.create<LLVM::AndOp>(
            loc, inTile, rewriter.create<LLVM::AndOp>(loc, ge, lt));
        tileCoords.push_back(rewriter.create<LLVM::SubOp>(
            loc, i32Ty, coordinates[dim], tileStarts[dim]));
      }

      FailureOr<Value> byteOffset = computeSharedByteOffset(
          loc, tileCoords, dstTy, smemObj, llvmElemTy, rewriter);
      if (failed(byteOffset))
        return rewriter.notifyMatchFailure(op,
                                           "failed to map destination layout");

      Block *current = rewriter.getInsertionBlock();
      Block *storeBlock =
          rewriter.splitBlock(current, rewriter.getInsertionPoint());
      Block *continuation =
          rewriter.splitBlock(storeBlock, storeBlock->begin());

      rewriter.setInsertionPointToEnd(current);
      rewriter.create<LLVM::CondBrOp>(loc, inTile, storeBlock, continuation);

      rewriter.setInsertionPointToStart(storeBlock);
      TritonLLVMOpBuilder b(loc, rewriter);
      Value base = b.bitcast(smemObj.getBase(), smemPtrTy);
      Value pointer = b.gep(smemPtrTy, i8Ty, base, *byteOffset,
                            LLVM::GEPNoWrapFlags::inbounds);
      rewriter.create<LLVM::StoreOp>(loc, sourceValue, pointer, elemBytes);
      rewriter.create<LLVM::BrOp>(loc, continuation);
      rewriter.setInsertionPointToStart(continuation);
    }

    rewriter.eraseOp(op);
    return success();
  }

private:
  const TargetInfoBase &targetInfo;
};

} // namespace


namespace {
using namespace mlir;
using namespace mlir::triton;
namespace ttg = mlir::triton::gpu;
using mlir::triton::tle::ExtractTileStoreOp;

// Deliberately conservative. In particular, a generic function argument is
// NOT assumed uniform: this may be a device function called with lane data.
static bool isUniformIndex(Value value, unsigned depth = 0) {
  if (depth > 24)
    return false;
  APInt constant;
  if (matchPattern(value, m_ConstantInt(&constant)))
    return true;
  if (auto arg = dyn_cast<BlockArgument>(value)) {
    auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
    if (!loop || arg.getArgNumber() != 0)
      return false;
    return isUniformIndex(loop.getLowerBound(), depth + 1) &&
           isUniformIndex(loop.getUpperBound(), depth + 1) &&
           isUniformIndex(loop.getStep(), depth + 1);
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
    return isUniformIndex(operand, depth + 1);
  });
}

// Avoid issuing warp collectives from a lane-dependent branch. This first
// version rejects unfamiliar region constructs instead of assuming uniformity.
static bool hasUniformControlFlow(Operation *op) {
  for (Operation *parent = op->getParentOp(); parent;
       parent = parent->getParentOp()) {
    StringRef parentName = parent->getName().getStringRef();
    if (auto loop = dyn_cast<scf::ForOp>(parent)) {
      if (!isUniformIndex(loop.getLowerBound()) ||
          !isUniformIndex(loop.getUpperBound()) ||
          !isUniformIndex(loop.getStep()))
        return false;
    } else if (auto branch = dyn_cast<scf::IfOp>(parent)) {
      if (!isUniformIndex(branch.getCondition()))
        return false;
    } else if (isa<scf::WhileOp>(parent)) {
      // scf.while is allowed if it's inside ttg.warp_specialize, since the
      // entire warp is assigned to the same partition and executes uniformly.
      bool insideWarpSpecialize = false;
      for (Operation *ancestor = parent->getParentOp(); ancestor;
           ancestor = ancestor->getParentOp()) {
        StringRef ancestorName = ancestor->getName().getStringRef();
        if (ancestorName == "ttg.warp_specialize" ||
            ancestorName == "ttg.warp_specialize.partitions") {
          insideWarpSpecialize = true;
          break;
        }
      }
      if (!insideWarpSpecialize)
        return false;
      // Skip multi-block check for while loops inside warp_specialize.
      continue;
    } else {
      StringRef name = parent->getName().getStringRef();
      // Warp-specialization partitions are assigned whole warps. Any outer
      // scalar control flow is still checked on subsequent iterations.
      if (name == "tt.func" || name == "llvm.func" ||
          name == "ttg.warp_specialize" ||
          name == "ttg.warp_specialize.partitions" ||
          name == "builtin.module") {
        // These are known-safe container operations, skip multi-block check.
        continue;
      }
      // Unknown operation: reject it and check for multi-block regions.
      for (Region &region : parent->getRegions())
        if (!region.empty() && !llvm::hasSingleElement(region))
          return false;
      return false;
    }
  }
  return true;
}

struct StMatrixStorePlan {
  LinearLayout storeLayout;
  // One register selection for a static origin, or one per statically proven
  // origin for a uniform dynamic index.
  std::vector<std::vector<unsigned>> sourceRegs;
  bool transpose;
};

// Only register-selected tiles are supported here.  The MMA encoding supplies
// the tile layout; the inverse full layout proves that selecting a tile
// changes register ownership without changing lane or warp ownership.
static FailureOr<StMatrixStorePlan>
buildStMatrixStorePlan(ExtractTileStoreOp op,
                       const NVIDIA::TargetInfo &targetInfo) {
  auto srcTy = dyn_cast<RankedTensorType>(op.getSrc().getType());
  auto dstTy = dyn_cast<ttg::MemDescType>(op.getDst().getType());
  if (!srcTy || !dstTy || srcTy.getRank() != 2 || dstTy.getRank() != 2 ||
      !isa<ttg::NvidiaMmaEncodingAttr>(srcTy.getEncoding()) ||
      !targetInfo.supportStMatrix() ||
      !isa<ttg::SharedMemorySpaceAttr>(dstTy.getMemorySpace()) ||
      !dstTy.getMutableMemory() ||
      srcTy.getElementType() != dstTy.getElementType() ||
      !isa<IntegerType, FloatType>(srcTy.getElementType()) ||
      srcTy.getElementType().getIntOrFloatBitWidth() != 16 ||
      isa<ttg::PaddedSharedEncodingAttr>(dstTy.getEncoding()) ||
      !hasUniformControlFlow(op))
    return failure();

  auto shape = op.getTileShape();
  if (shape.size() != 2 || !llvm::equal(shape, dstTy.getShape()))
    return failure();
  auto allocShape = dstTy.getAllocShape();
  if (allocShape.size() < 2 || allocShape.size() > 3)
    return failure();
  std::optional<uint32_t> staticIndex;
  APInt index;
  if (matchPattern(op.getIndex(), m_ConstantInt(&index)))
    staticIndex = uint32_t(index.zextOrTrunc(32).getZExtValue());
  else if (!isUniformIndex(op.getIndex()))
    return failure();

  auto *ctx = op.getContext();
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
  for (auto dim : srcLayout.getInDimNames())
    if (dim != kReg && dim != kLane && dim != kWarp && dim != kBlock)
      return failure();
  // Ask the MMA encoding for the ownership of one tile.  Reducing the shape
  // may broadcast register, lane, or warp bases.  Only register broadcasts
  // can be removed here: every lane and warp must still own a distinct value.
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

  LinearLayout tileLayout =
      ttg::toLinearLayout(shape, srcTy.getEncoding())
          .transposeOuts(dimNames)
          .removeZeroBasesAlongDim(kReg);
  if (!tileLayout.isInvertible() ||
      tileLayout.getInDimSize(kLane) != srcLayout.getInDimSize(kLane) ||
      tileLayout.getInDimSize(kWarp) != srcLayout.getInDimSize(kWarp) ||
      tileLayout.getInDimSize(kBlock) != 1)
    return failure();

  // The full MMA layout is bijective.  Map each local tile owner back to its
  // physical source owner, then require lane/warp/block ownership to remain
  // unchanged.  The quotient maps just the local register to a source register
  // for a tile at the zero origin.
  LinearLayout srcInverse = srcLayout.invert();
  LinearLayout ownerMap = tileLayout.compose(srcInverse);
  auto registerMap = ownerMap.quotient({kLane, kWarp, kBlock});
  if (!registerMap || !registerMap->isInjective() ||
      !registerMap->hasInDim(kReg) || !registerMap->hasOutDim(kReg))
    return failure();
  auto coord = [](ArrayRef<std::pair<StringAttr, int32_t>> values,
                  StringAttr dim) -> int32_t {
    auto it = llvm::find_if(values, [&](const auto &entry) {
      return entry.first == dim;
    });
    assert(it != values.end());
    return it->second;
  };
  SmallVector<unsigned> zeroOriginRegs;
  for (unsigned reg = 0; reg < unsigned(tileLayout.getInDimSize(kReg)); ++reg) {
    auto sourceReg = registerMap->apply({{kReg, int32_t(reg)}});
    zeroOriginRegs.push_back(unsigned(coord(sourceReg, kReg)));
  }

  // Tile origins are multiples of the tile shape.  Their coordinate bits do
  // not overlap the local tile bits, so the inverse linear layout turns the
  // origin translation into an XOR on source register indices.
  std::vector<std::vector<unsigned>> sourceRegs;
  unsigned rows = staticIndex ? 1 : unsigned(numTiles);
  for (unsigned row = 0; row < rows; ++row) {
    uint64_t index = staticIndex ? *staticIndex : row;
    int32_t originM = int32_t((index / gridN) * shape[0]);
    int32_t originN = int32_t((index % gridN) * shape[1]);
    auto owner = srcInverse.apply(
        {{dimNames[0], originM}, {dimNames[1], originN}});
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

  // MemDesc's linear layout maps (offset, block) to logical coordinates.
  // Invert that fixed layout; quotient removes only the trivial CTA block.
  LinearLayout memLayout = ttg::toLinearLayout(dstTy);
  auto cvt = tileLayout.invertAndCompose(memLayout);
  auto localCvt = cvt.quotient({kBlock});
  if (!localCvt)
    return failure();
  uint64_t maskSpan = SharedMemoryObject::getMaskSpanOffsets(dstTy);
  for (bool transpose : {false, true}) {
    if (succeeded(LLVM::NVIDIA::matchStMatrixStoreLayout(
            *localCvt, transpose, /*bitwidth=*/16, maskSpan, targetInfo)))
      return StMatrixStorePlan{*localCvt, sourceRegs, transpose};
  }
  return failure();
}

static LogicalResult lowerExtractTileStoreWithStMatrix(
    ExtractTileStoreOp op, ExtractTileStoreOp::Adaptor adaptor,
    const StMatrixStorePlan &plan, const LLVMTypeConverter *typeConverter,
    const NVIDIA::TargetInfo &targetInfo, ConversionPatternRewriter &rewriter) {
  auto srcTy = cast<RankedTensorType>(op.getSrc().getType());
  auto dstTy = cast<ttg::MemDescType>(op.getDst().getType());
  Type llvmElemTy = typeConverter->convertType(srcTy.getElementType());
  if (!llvmElemTy)
    return failure();
  Location loc = op.getLoc();
  rewriter.setInsertionPoint(op);
  Operation *before = op->getPrevNode();
  auto rollback = [&] {
    while (op->getPrevNode() != before)
      rewriter.eraseOp(op->getPrevNode());
    rewriter.setInsertionPoint(op);
  };
  auto values = unpackLLElements(loc, adaptor.getSrc(), rewriter);
  if (values.size() != unsigned(ttg::toLinearLayout(srcTy).getInDimSize(
                           StringAttr::get(op.getContext(), "register")))) {
    rollback();
    return failure();
  }
  SmallVector<Value> tileValues;
  for (unsigned reg : plan.sourceRegs[0])
    tileValues.push_back(values[reg]);
  if (plan.sourceRegs.size() > 1) {
    Value indexValue = adaptor.getIndex();
    auto indexTy = dyn_cast<IntegerType>(indexValue.getType());
    if (!indexTy) {
      rollback();
      return failure();
    }
    auto i32Ty = rewriter.getI32Type();
    if (indexTy.getWidth() > 32)
      indexValue = rewriter.create<LLVM::TruncOp>(loc, i32Ty, indexValue);
    else if (indexTy.getWidth() < 32)
      indexValue = rewriter.create<LLVM::ZExtOp>(loc, i32Ty, indexValue);
    TritonLLVMOpBuilder b(loc, rewriter);
    indexValue = b.urem(indexValue, b.i32_val(plan.sourceRegs.size()));
    for (unsigned k = 1; k < plan.sourceRegs.size(); ++k) {
      Value take = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq,
                                                 indexValue, b.i32_val(k));
      for (unsigned j = 0; j < tileValues.size(); ++j)
        tileValues[j] = rewriter.create<LLVM::SelectOp>(
            loc, take, values[plan.sourceRegs[k][j]], tileValues[j]);
    }
  }
  auto smemObj = LLVM::getSharedMemoryObjectFromStruct(loc, adaptor.getDst(),
                                                       llvmElemTy, rewriter);
  Value affineOffset = smemObj.getShmemOffset(loc, rewriter, dstTy);
  uint64_t maskSpan = SharedMemoryObject::getMaskSpanOffsets(dstTy);
  if (failed(LLVM::NVIDIA::lowerLdStMatrix(
          loc, plan.storeLayout, plan.transpose, tileValues, smemObj.getBase(),
          affineOffset, maskSpan, llvmElemTy, rewriter, targetInfo))) {
    rollback();
    return failure();
  }
  rewriter.eraseOp(op);
  return success();
}

struct ExtractTileStoreMatrixConversion
    : ConvertOpToLLVMPattern<ExtractTileStoreOp> {
  ExtractTileStoreMatrixConversion(LLVMTypeConverter &converter,
                                   const NVIDIA::TargetInfo &info,
                                   PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit), targetInfo(info) {}

  LogicalResult
  matchAndRewrite(ExtractTileStoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto plan = buildStMatrixStorePlan(op, targetInfo);
    if (failed(plan))
      return failure();
    return lowerExtractTileStoreWithStMatrix(
        op, adaptor, *plan, getTypeConverter(), targetInfo, rewriter);
  }

  const NVIDIA::TargetInfo &targetInfo;
};
} // namespace

void mlir::triton::NVIDIA::populateExtractTileStoreOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, const TargetInfo &targetInfo,
    RewritePatternSet &patterns, PatternBenefit benefit) {
  patterns.add<ExtractTileStoreMatrixConversion>(typeConverter, targetInfo,
                                                 benefit.getBenefit() + 1);
  patterns.add<ExtractTileStoreOpConversion>(typeConverter, targetInfo,
                                             benefit.getBenefit());
}
#endif // __TLE__
