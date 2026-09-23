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
#include "ExtractTileStoreStMatrix.h"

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
using mlir::triton::tle::detail::StMatrixStorePlan;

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
    auto plan = mlir::triton::tle::detail::buildStMatrixStorePlan(
        op, targetInfo.supportStMatrix());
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
