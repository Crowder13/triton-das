// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include "BufferLdsAddress.h"
#include "TritonHCU/BufferLdsEncoding.h"
#include "amd/lib/TritonAMDGPUToLLVM/TargetInfo.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/LayoutUtils.h"

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;
using namespace mlir::triton::HCU;

namespace {

struct BufferLdsLocalLoadLowering : ConvertOpToLLVMPattern<LocalLoadOp> {
  BufferLdsLocalLoadLowering(LLVMTypeConverter &converter,
                             const AMD::TargetInfo &targetInfo,
                             PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit), targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(LocalLoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto srcTy = op.getSrc().getType();
    auto sharedEncoding =
        dyn_cast<HCUBufferLdsSharedEncodingAttr>(srcTy.getEncoding());
    // Matrix reads have their own coordinate-to-physical mapping in DsReadM.
    // Unmarked local loads and all ordinary local stores use common lowering.
    if (!sharedEncoding ||
        canUseBufferLdsMatrixRead(srcTy, dyn_cast<DotOperandEncodingAttr>(
                                             op.getType().getEncoding())))
      return failure();

    auto arch = targetInfo.getArch();
    auto profile =
        getBufferLdsTargetProfile(std::string_view(arch.data(), arch.size()));
    auto copyConfig = getBufferLdsConfig(sharedEncoding);
    if (!profile || !isBufferLdsConfigEncodable(copyConfig, *profile))
      return rewriter.notifyMatchFailure(
          op, "buffer-to-LDS layout is not encodable on this target");
    auto dstTy = op.getType();
    auto *ctx = op.getContext();
    auto loc = op.getLoc();
    auto elemTy = getTypeConverter()->convertType(srcTy.getElementType());
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(loc, adaptor.getSrc(),
                                                         elemTy, rewriter);
    unsigned elementBytes = srcTy.getElementTypeBitWidth() / 8;
    unsigned maxReadBytes = copyConfig.copyBytesPerLane;
    if (auto dot = dyn_cast<DotOperandEncodingAttr>(dstTy.getEncoding())) {
      auto mma = dyn_cast<AMDMfmaEncodingAttr>(dot.getParent());
      // MmacLayout only changes accumulator/C ownership. A/B ownership is
      // unchanged, so the same contiguous fragment width applies here.
      if (mma && sharedEncoding.getContiguousDim() == 1 - dot.getOpIdx())
        maxReadBytes = legacyContiguousReadBytes(elementBytes, dot.getKWidth(),
                                                 copyConfig.copyBytesPerLane);
    }
    // The linear component does not include M0 wrap. Rebuild the address from
    // the unwrapped byte offset inside the shared-load callback.
    auto regLayout =
        toLinearLayout(dstTy).removeZeroBasesAlongDim(str_attr("register"));
    auto cvt = invertAndComposeLocal(toLinearLayout(srcTy), regLayout,
                                     {str_attr("block")});
    auto removeBroadcast = actionRemoveBroadcastedRegs(cvt);
    auto [affineOffset, affineBlockOffset] =
        smemObj.getShmemOffsetAndBlock(loc, rewriter, srcTy);
    auto [maskSpanAffineOffset, maskSpanAffineBlock] =
        smemObj.getMaskSpanOffsetsAndBlocks(srcTy);
    SmallVector<Value> smemBases(smemObj.getBases().begin(),
                                 smemObj.getBases().end());
    auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
    auto smemPtrTy = ptr_ty(ctx, targetInfo.getSharedAddressSpace());
    LowerLdStCallback lowerInst =
        [&](RewriterBase &inner, Location innerLoc, ArrayRef<Value> vals,
            Value shmemAddr, int, VectorType vecTy,
            Value ctaId) -> SmallVector<Value> {
      assert(vals.empty());
      TritonLLVMOpBuilder b(innerLoc, inner);
      Value base = smemBases.front();
      Value offset =
          b.sub(b.ptrtoint(i32_ty, shmemAddr), b.ptrtoint(i32_ty, base));
      Value wrapped = emitBufferLdsWrappedByteOffset(b, copyConfig, offset);
      Value wrappedAddr = b.gep(smemPtrTy, i8_ty, base, wrapped);
      Value valsVec = targetInfo.loadDShared(inner, innerLoc, wrappedAddr,
                                             ctaId, vecTy, b.true_val(), op);
      return unpackLLVector(innerLoc, valsVec, inner);
    };
    auto outVals = lowerLdSt(
        loc, ctx, removeBroadcast.apply(cvt), {}, elemTy, smemBases, {},
        affineOffset, maskSpanAffineOffset, affineBlockOffset,
        maskSpanAffineBlock, laneId, warpId, rewriter, targetInfo,
        /*maybeMaxVecElems=*/static_cast<int>(maxReadBytes / elementBytes),
        lowerInst);
    if (!removeBroadcast.isIdentity())
      outVals = broadcastAs(outVals, cvt);
    rewriter.replaceOp(
        op, packLLElements(loc, getTypeConverter(), outVals, rewriter, dstTy));
    return success();
  }

  const AMD::TargetInfo &targetInfo;
};

} // namespace

namespace mlir::triton::HCU {
void populateBufferLdsLocalLoadPatterns(LLVMTypeConverter &typeConverter,
                                        RewritePatternSet &patterns,
                                        const AMD::TargetInfo &targetInfo,
                                        PatternBenefit benefit) {
  patterns.add<BufferLdsLocalLoadLowering>(typeConverter, targetInfo, benefit);
}
} // namespace mlir::triton::HCU
