#include "BufferLdsAddress.h"
#include "PatternTritonGPUOpToLLVM.h"
#include "TritonHCU/BufferLdsEncoding.h"
#include "TritonHCU/DsReadMLayout.h"
#include "TritonHCU/LdsReadAccessPatterns.h"
#include "TritonHCU/MlsGroup.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Types.h"
#include "triton/Tools/Sys/GetEnv.h"

#include <algorithm>
#include <optional>

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;
using namespace mlir::triton::HCU;

namespace {

enum class DsReadMKind { B32, B16, B8 };

struct DsReadMPlan {
  DsReadMKind kind;
  int64_t bk;
  int64_t bn;
  int64_t maxPhase;
  unsigned warpsN;
  unsigned nPanels;
  unsigned kTiles; // b32: BK/8; b16: BK/16; b8: BK/32
  int64_t ldsBk = 0;
  int64_t ldsBn = 0;
  bool panelMajor = false;
  unsigned perPhase = 0;
};

struct DsReadMPanelViewPlan {
  int64_t ldsBk;
  int64_t ldsBn;
  unsigned perPhase;
};

DsReadMKind dsReadMKind(const DsReadMLayoutSpec &spec) {
  switch (spec.elementBitWidth) {
  case 32:
    return DsReadMKind::B32;
  case 8:
    return DsReadMKind::B8;
  default:
    return DsReadMKind::B16;
  }
}

std::optional<DsReadMLayoutSpec>
getDsReadMLayoutSpecForTypes(Type srcElemTy, Type dstElemTy) {
  if (!srcElemTy.isIntOrFloat() || !dstElemTy.isIntOrFloat())
    return std::nullopt;

  unsigned srcBits = srcElemTy.getIntOrFloatBitWidth();
  unsigned dstBits = dstElemTy.getIntOrFloatBitWidth();
  if (srcBits != dstBits)
    return std::nullopt;
  return getDsReadMLayoutSpec(srcBits);
}

// TODO: ds_read_m may not strictly require maxPhase to match this
bool hasExpectedSharedLayout(SwizzledSharedEncodingAttr sharedEnc,
                             const DsReadMLayoutSpec &spec, int64_t bn) {
  if (!sharedEnc || sharedEnc.getOrder().size() != 2 ||
      sharedEnc.getOrder()[0] != 1 || sharedEnc.getOrder()[1] != 0)
    return false;

  return sharedEnc.getVec() == spec.vec &&
         sharedEnc.getPerPhase() == spec.perPhase &&
         sharedEnc.getMaxPhase() == getDsReadMFlatMaxPhase(spec, bn);
}

std::optional<DsReadMPanelViewPlan>
buildDsReadMPanelViewPlan(MemDescType viewTy,
                          const DsReadMLayoutSpec &spec) {
  auto panelEncoding =
      dyn_cast<SharedLinearEncodingAttr>(viewTy.getEncoding());
  ArrayRef<int64_t> viewShape = viewTy.getShape();
  ArrayRef<int64_t> allocShape = viewTy.getAllocShape();
  if (!panelEncoding || viewShape.size() != 2 || allocShape.size() < 2)
    return std::nullopt;

  ArrayRef<int64_t> panelShape = allocShape.take_back(2);
  auto perPhase = getDsReadMPanelPerPhase(panelEncoding, panelShape[0],
                                          panelShape[1], spec.elementBitWidth);
  if (!perPhase || viewShape[1] != panelShape[1] ||
      viewShape[0] > panelShape[0] || viewShape[0] % spec.kPerTile != 0)
    return std::nullopt;

  return DsReadMPanelViewPlan{panelShape[0], 32, *perPhase};
}

std::optional<DsReadMPlan> canUseDsReadM(LocalLoadOp op) {
  if (!isDsReadMEnabled())
    return std::nullopt;

  auto srcTy = cast<MemDescType>(op.getSrc().getType());
  auto dstTy = cast<RankedTensorType>(op.getType());
  auto dotEnc = dyn_cast<DotOperandEncodingAttr>(dstTy.getEncoding());
  auto sharedEncoding =
      dyn_cast<HCUBufferLdsSharedEncodingAttr>(srcTy.getEncoding());
  // Flat and panel layouts stay B-only. Buffer-to-LDS uses the same
  // non-K/K fragment for either operand.
  if (srcTy.getRank() != 2 || dstTy.getRank() != 2 || !dotEnc ||
      (dotEnc.getOpIdx() != 1 && !sharedEncoding))
    return std::nullopt;
  unsigned nonKDim = dotEnc.getOpIdx();
  unsigned kDim = 1 - nonKDim;

  auto spec = getDsReadMLayoutSpecForTypes(srcTy.getElementType(),
                                            dstTy.getElementType());
  if (!spec)
    return std::nullopt;
  unsigned kPerTile = spec->kPerTile;
  unsigned kWidth = spec->kWidth;
  std::optional<DsReadMPanelViewPlan> panelViewPlan =
      buildDsReadMPanelViewPlan(srcTy, *spec);
  bool panelMajor =
      spec->elementBitWidth != 32 && panelViewPlan.has_value();
  bool interleavedBufferLds = false;
  if (sharedEncoding) {
    if (srcTy.getAllocShape().take_back(srcTy.getRank()) != srcTy.getShape())
      return std::nullopt;
    if (!canUseBufferLdsMatrixRead(srcTy, dotEnc))
      return std::nullopt;
    interleavedBufferLds = true;
    panelMajor = false;
  }
  auto sharedEnc = dyn_cast<SwizzledSharedEncodingAttr>(srcTy.getEncoding());
  // Dense N-major B[BK, BN] only; affine/sliced LDS needs a separate vaddr path.
  if (LLVM::SharedMemoryObject::isAffineSharedMemoryAccess(srcTy) &&
      !panelMajor && !interleavedBufferLds)
    return std::nullopt;

  // b16: ds_read_m32x16 covers K=16; b8: ds_read_m32x32 covers K=32.
  int64_t bk = dstTy.getShape()[kDim], bn = dstTy.getShape()[nonKDim];
  if (!isDsReadMTileShape(bk, bn, *spec) ||
      (!panelMajor && !interleavedBufferLds &&
       !hasExpectedSharedLayout(sharedEnc, *spec, bn)))
    return std::nullopt;

  auto mfmaEnc = dyn_cast<AMDMfmaEncodingAttr>(dotEnc.getParent());
  if (!mfmaEnc)
    return std::nullopt;
  auto instrShape = mfmaEnc.getInstrShape();
  auto warpsPerCTA = mfmaEnc.getWarpsPerCTA();
  auto tilesPerWarp = mfmaEnc.getTilesPerWarp();
  // 16x16xK MFMA, tilesPerWarp={1,2} on B and {2,1} on A. Each non-K warp
  // owns at least one full 32-wide panel.
  unsigned warpsN = warpsPerCTA.size() == 2 ? warpsPerCTA[nonKDim] : 0;
  if (instrShape.size() != 3 || instrShape[0] != 16 || instrShape[1] != 16 ||
      instrShape[2] != kPerTile || dotEnc.getKWidth() != kWidth ||
      tilesPerWarp.size() != 2 || tilesPerWarp[kDim] != 1 ||
      tilesPerWarp[nonKDim] != 2 || warpsN == 0 || bn % (warpsN * 32))
    return std::nullopt;

  DsReadMPlan plan{dsReadMKind(*spec),
                   bk,
                   bn,
                   panelMajor ? spec->panelMaxPhase
                              : getDsReadMFlatMaxPhase(*spec, bn),
                   warpsN,
                   static_cast<unsigned>(bn / (warpsN * 32)),
                   static_cast<unsigned>(bk / kPerTile)};
  plan.panelMajor = panelMajor;
  plan.ldsBk = panelMajor ? panelViewPlan->ldsBk : bk;
  plan.ldsBn = panelMajor ? panelViewPlan->ldsBn : bn;
  plan.perPhase = panelMajor ? panelViewPlan->perPhase : spec->perPhase;
  return plan;
}

Value createDsReadM32x16B16(Location loc, RewriterBase &rewriter,
                            Type resultType, Value addr, Value offset) {
  auto call = LLVM::createLLVMIntrinsicCallOp(rewriter, loc,
                                              "llvm.hcu.ds.read.m32x16.b16",
                                              {resultType}, {addr, offset});
  return call.getResult(0);
}

Value createDsReadM32x32B8(Location loc, RewriterBase &rewriter,
                           Type resultType, Value addr, Value offset) {
  auto call = LLVM::createLLVMIntrinsicCallOp(rewriter, loc,
                                              "llvm.hcu.ds.read.m32x32.b8",
                                              {resultType}, {addr, offset});
  return call.getResult(0);
}

Value createDsReadM32x8B32(Location loc, RewriterBase &rewriter,
                           Type resultType, Value addr, Value offset) {
  auto call = LLVM::createLLVMIntrinsicCallOp(rewriter, loc,
                                              "llvm.hcu.ds.read.m32x8.b32",
                                              {resultType}, {addr, offset});
  return call.getResult(0);
}

SmallVector<Value> unpackI32Regs(Location loc, Type elemTy,
                                 ArrayRef<Value> regs, TritonLLVMOpBuilder &b) {
  SmallVector<Value> elems;
  unsigned elemsPerReg = 32 / elemTy.getIntOrFloatBitWidth();
  Type vecTy = vec_ty(elemTy, elemsPerReg);
  for (Value reg : regs) {
    Value regVec = b.bitcast(reg, vecTy);
    for (unsigned i = 0; i < elemsPerReg; ++i)
      elems.push_back(b.extract_element(elemTy, regVec, b.i32_val(i)));
  }
  return elems;
}

// Buffer-to-LDS b16/b8 reads share a 16-byte source span per lane. The view
// must be a full tile: smemBase is the only per-view translation.
SmallVector<SmallVector<Value>>
emitBufferLdsMatrixReads(Location loc, RewriterBase &rewriter,
                         TritonLLVMOpBuilder &b, Type smemPtrTy, Type elemTy,
                         Value smemBase, Value laneId, Value warpNonK,
                         const BufferLdsConfig &copyConfig,
                         const DsReadMPlan &plan) {
  SmallVector<SmallVector<Value>> fragments;
  bool b16 = plan.kind == DsReadMKind::B16;
  unsigned elementBytes = b16 ? 2 : 1;
  unsigned elementsPerLane = 16 / elementBytes;
  unsigned lanesPerRow = 32 / elementsPerLane;
  unsigned kPerTile = 64 / lanesPerRow;
  Type vecTy = b16 ? vec_ty(elemTy, 8) : vec_ty(rewriter.getI32Type(), 4);
  for (unsigned panel = 0; panel < plan.nPanels; ++panel)
    for (unsigned kt = 0; kt < plan.kTiles; ++kt) {
      Value row = b.add(b.udiv(laneId, b.i32_val(lanesPerRow)),
                        b.i32_val(kt * kPerTile));
      Value col = b.add(
          b.mul(b.add(warpNonK, b.i32_val(panel * plan.warpsN)), b.i32_val(32)),
          b.mul(b.urem(laneId, b.i32_val(lanesPerRow)),
                b.i32_val(elementsPerLane)));
      Value bytes =
          emitBufferLdsByteOffset(b, copyConfig, row, col, elementBytes);
      Value elementOffset = b.udiv(bytes, b.i32_val(elementBytes));
      Value addr = b.gep(smemPtrTy, elemTy, smemBase, elementOffset);
      if (b16) {
        Value result =
            createDsReadM32x16B16(loc, rewriter, vecTy, addr, b.i32_val(0));
        SmallVector<Value> elems;
        for (unsigned i = 0; i < 8; ++i)
          elems.push_back(b.extract_element(elemTy, result, b.i32_val(i)));
        fragments.push_back(elems);
      } else {
        Value result =
            createDsReadM32x32B8(loc, rewriter, vecTy, addr, b.i32_val(0));
        SmallVector<Value> regs;
        for (unsigned i = 0; i < 4; ++i)
          regs.push_back(b.extract_element(rewriter.getI32Type(), result,
                                           b.i32_val(i)));
        ArrayRef<Value> regRef(regs);
        fragments.push_back(unpackI32Regs(loc, elemTy, regRef.take_front(2), b));
        fragments.push_back(unpackI32Regs(loc, elemTy, regRef.drop_front(2), b));
      }
    }
  return fragments;
}

SmallVector<SmallVector<Value>>
emitB32Reads(Location loc, RewriterBase &rewriter, TritonLLVMOpBuilder &b,
             Type smemPtrTy, Type elemTy, Value smemBase, Value laneId,
             Value warpId, const DsReadMPlan &plan) {
  SmallVector<SmallVector<Value>> elemsByKTile;
  Type i32Ty = rewriter.getI32Type();
  Type vecTy = vec_ty(i32Ty, 4);

  Value vaddrElem =
      b.add(b.mul(b.lshr(laneId, b.i32_val(3)), b.i32_val(plan.bn)),
            b.add(b.mul(warpId, b.i32_val(32)),
                  b.mul(b.and_(laneId, b.i32_val(7)), b.i32_val(4))));
  Value loadAddress = b.gep(smemPtrTy, elemTy, smemBase, vaddrElem);

  for (unsigned nPanel = 0; nPanel < plan.nPanels; ++nPanel) {
    for (unsigned kTile = 0; kTile < plan.kTiles; ++kTile) {
      int64_t offsetBytes =
          (static_cast<int64_t>(kTile) * 8 * plan.bn +
           static_cast<int64_t>(nPanel) * plan.warpsN * 32) * 4;
      Value dsValue = createDsReadM32x8B32(
          loc, rewriter, vecTy, loadAddress, b.i32_val(offsetBytes));
      SmallVector<Value> elems;
      for (int i = 0; i < 4; ++i)
        elems.push_back(b.bitcast(
            b.extract_element(i32Ty, dsValue, b.i32_val(i)), elemTy));
      elemsByKTile.push_back(std::move(elems));
    }
  }
  return elemsByKTile;
}

// Emit ds_read_m32x16_b16 for each (nPanel, kTile).
//
// Contiguous N-major B[K,N] panel addressing:
//   k_addr = lane >> 2                         // 0..15, K row this lane addresses
//   c      = lane & 3                          // 4 lanes cover one K row
//   n0     = panel * 32 + c * 8                // logical N start of 8-half chunk
//   vaddr_half_contiguous = k_addr * N + n0
//
// Swizzled shared {vec=8, perPhase=2, maxPhase=2, order=[1,0]}:
//   phase(k)        = (k / perPhase) % maxPhase
//   swizzled_n(k,n) = ((n / vec) ^ phase(k)) * vec + (n % vec)
//   vaddr_half      = k * N + swizzled_n(k, n0)
//
// With vec=8, n0 is always 8-aligned, so this simplifies to:
//   phase = ((lane >> 2) / 2) % 2              // == (k_addr >> 1) & 1
//   vaddr_half =
//       (lane >> 2) * N + (((panel * 4 + (lane & 3)) ^ phase) * 8)
//
// Multi-warp / multi-K: panel = nPanel * warpsN + warpN; k_addr += kTile * 16.
SmallVector<SmallVector<Value>>
emitB16Reads(Location loc, RewriterBase &rewriter, TritonLLVMOpBuilder &b,
             Type smemPtrTy, Type elemTy, Value smemBase, Value laneId,
             Value warpId, const DsReadMPlan &plan) {
  SmallVector<SmallVector<Value>> elemsByKTile;
  Type vecTy = vec_ty(elemTy, 8);

  Value colInQuad = b.and_(laneId, b.i32_val(3)); // c = lane & 3
  if (plan.panelMajor) {
    Value kAddr = b.lshr(laneId, b.i32_val(2));
    Value phase = b.and_(b.lshr(kAddr, b.i32_val(1)), b.i32_val(1));
    Value nGroup = b.xor_(colInQuad, phase);
    Value vaddrElem =
        b.add(b.add(b.mul(kAddr, b.i32_val(plan.ldsBn)),
                    b.mul(nGroup, b.i32_val(8))),
              b.mul(warpId, b.i32_val(plan.ldsBk * plan.ldsBn)));
    Value loadAddress = b.gep(smemPtrTy, elemTy, smemBase, vaddrElem);
    for (unsigned nPanel = 0; nPanel < plan.nPanels; ++nPanel) {
      for (unsigned kTile = 0; kTile < plan.kTiles; ++kTile) {
        int64_t offsetBytes =
            (static_cast<int64_t>(kTile) * 16 * plan.ldsBn +
             static_cast<int64_t>(nPanel) * plan.warpsN * plan.ldsBk *
                 plan.ldsBn) * 2;
        Value dsValue = createDsReadM32x16B16(
            loc, rewriter, vecTy, loadAddress, b.i32_val(offsetBytes));
        SmallVector<Value> elems;
        for (int i = 0; i < 8; ++i)
          elems.push_back(b.extract_element(elemTy, dsValue, b.i32_val(i)));
        elemsByKTile.push_back(elems);
      }
    }
    return elemsByKTile;
  }

  for (unsigned nPanel = 0; nPanel < plan.nPanels; ++nPanel) {
    for (unsigned kTile = 0; kTile < plan.kTiles; ++kTile) {
      // k_addr = (lane >> 2) + kTile * 16
      Value kAddr =
          b.add(b.lshr(laneId, b.i32_val(2)), b.i32_val(kTile * 16));
      // phase = (k_addr / 2) % 2
      Value phase = b.and_(b.lshr(kAddr, b.i32_val(1)), b.i32_val(1));
      // nGroup = (panel * 4 + c) ^ phase, panel = nPanel * warpsN + warpN
      Value nPanelBase = b.mul(b.i32_val(nPanel * plan.warpsN), b.i32_val(4));
      Value nGroup = b.xor_(
          b.add(b.add(nPanelBase, b.mul(warpId, b.i32_val(4))), colInQuad),
          phase);
      // vaddr_half = k_addr * BN + nGroup * 8
      Value vaddrElem =
          b.add(b.mul(kAddr, b.i32_val(plan.bn)), b.mul(nGroup, b.i32_val(8)));

      Value loadAddress = b.gep(smemPtrTy, elemTy, smemBase, vaddrElem);
      Value dsValue = createDsReadM32x16B16(loc, rewriter, vecTy, loadAddress,
                                            b.i32_val(0));

      SmallVector<Value> elems;
      for (int i = 0; i < 8; ++i)
        elems.push_back(b.extract_element(elemTy, dsValue, b.i32_val(i)));
      elemsByKTile.push_back(elems);
    }
  }

  return elemsByKTile;
}

// Emit ds_read_m32x32_b8 for each (nPanel, kTile).
//
// Contiguous N-major B[K,N] panel addressing (16 i8 = 128-bit per lane):
//   k_addr = lane >> 1                         // 0..31, K row this lane addresses
//   c      = lane & 1                          // 2 lanes cover one K row
//   n0     = panel * 32 + c * 16               // logical N start of 16-i8 chunk
//   vaddr_i8_contiguous = k_addr * N + n0
//
// Swizzled shared {vec=16, perPhase=1, maxPhase=min(4, BN/16), order=[1,0]}:
//   phase(k)        = (k / perPhase) % maxPhase   // == k % maxPhase
//   swizzled_n(k,n) = ((n / vec) ^ phase(k)) * vec + (n % vec)
//   vaddr_i8        = k * N + swizzled_n(k, n0)
//
// With vec=16, n0 is always 16-aligned, so this simplifies to:
//   phase = k_addr % maxPhase
//   vaddr_i8 =
//       (lane >> 1) * N + (((panel * 2 + (lane & 1)) ^ phase) * 16)
//
// Multi-warp / multi-K: panel = nPanel * warpsN + warpN; k_addr += kTile * 32.
// Hardware returns 4xi32 = two 8-element MMAC-B K fragments (regs[0:2], [2:4]).
SmallVector<SmallVector<Value>>
emitB8Reads(Location loc, RewriterBase &rewriter, TritonLLVMOpBuilder &b,
            Type smemPtrTy, Type elemTy, Value smemBase, Value laneId,
            Value warpId, const DsReadMPlan &plan) {
  SmallVector<SmallVector<Value>> elemsByPanel;
  Value colInPair = b.and_(laneId, b.i32_val(1)); // c = lane & 1
  Type vecTy = vec_ty(rewriter.getI32Type(), 4);
  if (plan.panelMajor) {
    Value kAddr = b.lshr(laneId, b.i32_val(1));
    // perPhase=1 on 32 banks, 8 on 64 banks: K bit 3 supplies the N16 bank bit.
    Value phase =
        b.and_(b.udiv(kAddr, b.i32_val(plan.perPhase)), b.i32_val(1));
    Value nGroup = b.xor_(colInPair, phase);
    for (unsigned nPanel = 0; nPanel < plan.nPanels; ++nPanel) {
      Value panelId = b.add(warpId, b.i32_val(nPanel * plan.warpsN));
      Value panelK = b.and_(panelId, b.i32_val(3));
      Value physicalK = b.xor_(kAddr, panelK);
      Value vaddrElem =
          b.add(b.add(b.mul(physicalK, b.i32_val(plan.ldsBn)),
                      b.mul(nGroup, b.i32_val(16))),
                b.mul(warpId, b.i32_val(plan.ldsBk * plan.ldsBn)));
      Value loadAddress = b.gep(smemPtrTy, elemTy, smemBase, vaddrElem);
      for (unsigned kTile = 0; kTile < plan.kTiles; ++kTile) {
        int64_t offsetBytes =
            static_cast<int64_t>(kTile) * 32 * plan.ldsBn +
            static_cast<int64_t>(nPanel) * plan.warpsN * plan.ldsBk *
                plan.ldsBn;
        Value dsValue = createDsReadM32x32B8(
            loc, rewriter, vecTy, loadAddress, b.i32_val(offsetBytes));
        SmallVector<Value> regs;
        for (int i = 0; i < 4; ++i)
          regs.push_back(
              b.extract_element(rewriter.getI32Type(), dsValue, b.i32_val(i)));
        ArrayRef<Value> regRef(regs);
        elemsByPanel.push_back(
            unpackI32Regs(loc, elemTy, regRef.take_front(2), b));
        elemsByPanel.push_back(
            unpackI32Regs(loc, elemTy, regRef.drop_front(2), b));
      }
    }
    return elemsByPanel;
  }

  for (unsigned nPanel = 0; nPanel < plan.nPanels; ++nPanel) {
    for (unsigned kTile = 0; kTile < plan.kTiles; ++kTile) {
      // k_addr = (lane >> 1) + kTile * 32
      Value kAddr =
          b.add(b.lshr(laneId, b.i32_val(1)), b.i32_val(kTile * 32));
      // phase = k_addr % maxPhase
      Value phase = b.urem(kAddr, b.i32_val(plan.maxPhase));
      // nGroup = (panel * 2 + c) ^ phase, panel = nPanel * warpsN + warpN
      Value nPanelBase = b.mul(b.i32_val(nPanel * plan.warpsN), b.i32_val(2));
      Value nGroup = b.xor_(
          b.add(b.add(nPanelBase, b.mul(warpId, b.i32_val(2))), colInPair),
          phase);
      // vaddr_i8 = k_addr * BN + nGroup * 16
      Value vaddrElem = b.add(b.mul(kAddr, b.i32_val(plan.bn)),
                              b.mul(nGroup, b.i32_val(16)));

      Value loadAddress = b.gep(smemPtrTy, elemTy, smemBase, vaddrElem);
      Value dsValue = createDsReadM32x32B8(loc, rewriter, vecTy, loadAddress,
                                           b.i32_val(0));

      SmallVector<Value> regs;
      for (int i = 0; i < 4; ++i)
        regs.push_back(
            b.extract_element(rewriter.getI32Type(), dsValue, b.i32_val(i)));

      // Two 8-element MMAC-B K fragments: regs[0:2], regs[2:4].
      ArrayRef<Value> regRef(regs);
      elemsByPanel.push_back(
          unpackI32Regs(loc, elemTy, regRef.take_front(2), b));
      elemsByPanel.push_back(
          unpackI32Regs(loc, elemTy, regRef.drop_front(2), b));
    }
  }
  return elemsByPanel;
}

SmallVector<Value>
packDsReadMFragments(const SmallVector<SmallVector<Value>> &elemsByKTile,
                     const DsReadMPlan &plan) {
  SmallVector<Value> outVals;
  outVals.reserve(static_cast<size_t>(plan.bk) / 2 * plan.nPanels);

  if (plan.kind == DsReadMKind::B16) {
    // Triton's B dot operand struct is ordered by N-rep then K-rep.
    for (unsigned nPanel = 0; nPanel < plan.nPanels; ++nPanel)
      for (int nRep = 0; nRep < 2; ++nRep)
        for (unsigned kTile = 0; kTile < plan.kTiles; ++kTile)
          for (int k = 0; k < 4; ++k)
            outVals.push_back(
                elemsByKTile[nPanel * plan.kTiles + kTile][nRep * 4 + k]);
    return outVals;
  }

  if (plan.kind == DsReadMKind::B32) {
    for (unsigned nPanel = 0; nPanel < plan.nPanels; ++nPanel) {
      for (int nRep = 0; nRep < 2; ++nRep) {
        for (unsigned kTile = 0; kTile < plan.kTiles; ++kTile) {
          const SmallVector<Value> &frag =
              elemsByKTile[nPanel * plan.kTiles + kTile];
          outVals.push_back(frag[nRep * 2]);
          outVals.push_back(frag[nRep * 2 + 1]);
        }
      }
    }
    return outVals;
  }

  // B8: emitB8Reads stores (nPanel, kTile) → [nRep0, nRep1] (kTile-major).
  // Triton/MMAC B layout is nRep-major then kTile (for n / for k). Reindex;
  // do not flatten emit order — that mismatches when kTiles > 1.
  for (unsigned nPanel = 0; nPanel < plan.nPanels; ++nPanel)
    for (int nRep = 0; nRep < 2; ++nRep)
      for (unsigned kTile = 0; kTile < plan.kTiles; ++kTile) {
        const SmallVector<Value> &frag =
            elemsByKTile[nPanel * plan.kTiles * 2 + kTile * 2 + nRep];
        for (int k = 0; k < 8; ++k)
          outVals.push_back(frag[k]);
      }
  return outVals;
}

struct HCUDsReadMConversion : public ConvertOpToLLVMPattern<LocalLoadOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(LocalLoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto plan = canUseDsReadM(op);
    if (!plan)
      return failure();

    Location loc = op.getLoc();
    auto srcTy = cast<MemDescType>(op.getSrc().getType());
    auto dstTy = cast<RankedTensorType>(op.getType());
    auto typeConverter = getTypeConverter();
    Type elemTy = typeConverter->convertType(srcTy.getElementType());
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(loc, adaptor.getSrc(),
                                                         elemTy, rewriter);

    auto sharedEncoding =
        dyn_cast<HCUBufferLdsSharedEncodingAttr>(srcTy.getEncoding());
    if (sharedEncoding) {
      MatrixReadOpcode opcode = plan->kind == DsReadMKind::B16
                                    ? MatrixReadOpcode::M32x16B16
                                    : plan->kind == DsReadMKind::B32
                                          ? MatrixReadOpcode::M32x8B32
                                          : MatrixReadOpcode::M32x32B8;
      auto target = op->getParentOfType<ModuleOp>()->getAttrOfType<StringAttr>(
          "ttg.target");
      StringRef arch = target ? target.getValue() : "";
      if (arch.starts_with("hip:"))
        arch = arch.drop_front(4);
      if (!matrixReadBankPhases(arch, opcode))
        return rewriter.notifyMatchFailure(
            op, "target has no BufferLds matrix-read profile");
    }
    // Fold affine panel-view offsets into the base, as in 3.6.
    Value smemBase =
        !sharedEncoding &&
                LLVM::SharedMemoryObject::isAffineSharedMemoryAccess(srcTy)
            ? smemObj.getShmemAffineBase(loc, rewriter, srcTy)
            : smemObj.getBase();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
    auto dotEnc = cast<DotOperandEncodingAttr>(dstTy.getEncoding());
    auto mfmaEnc = cast<AMDMfmaEncodingAttr>(dotEnc.getParent());
    SmallVector<Value> warpIds =
        delinearize(rewriter, loc, warpId, mfmaEnc.getWarpsPerCTA(),
                    triton::gpu::getMatrixOrder(/*rank=*/2, /*rowMajor=*/true));
    Value warpNonK = warpIds[dotEnc.getOpIdx()];
    Type smemPtrTy = ptr_ty(rewriter.getContext(), 3);

    SmallVector<SmallVector<Value>> elemsByKTile =
        sharedEncoding
            ? emitBufferLdsMatrixReads(loc, rewriter, b, smemPtrTy, elemTy,
                                       smemBase, laneId, warpNonK,
                                       getBufferLdsConfig(sharedEncoding),
                                       *plan)
            : plan->kind == DsReadMKind::B32
            ? emitB32Reads(loc, rewriter, b, smemPtrTy, elemTy,
                           smemBase, laneId, warpNonK, *plan)
            : plan->kind == DsReadMKind::B16
            ? emitB16Reads(loc, rewriter, b, smemPtrTy, elemTy,
                           smemBase, laneId, warpNonK, *plan)
            : emitB8Reads(loc, rewriter, b, smemPtrTy, elemTy,
                          smemBase, laneId, warpNonK, *plan);

    SmallVector<Value> outVals = packDsReadMFragments(elemsByKTile, *plan);
    Value result = packLLElements(loc, typeConverter, outVals, rewriter, dstTy);
    rewriter.replaceOp(op, result);
    return success();
  }
};

} // namespace

namespace mlir::triton::HCU {
void populateDsReadMToLLVMPatterns(LLVMTypeConverter &typeConverter,
                                   RewritePatternSet &patterns,
                                   PatternBenefit benefit) {
  patterns.add<HCUDsReadMConversion>(typeConverter, benefit);
}
} // namespace mlir::triton::HCU
