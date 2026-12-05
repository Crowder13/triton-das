// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "TritonHCU/BufferLdsPipeline.h"
#include "TritonHCU/Utility.h"
#include "TritonHCU/WaspSplitPlan.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "triton/Analysis/Membar.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/Support/MathExtras.h"

#include <optional>

namespace mlir::triton::HCU {
namespace {

// Scale publication needs lgkmcnt(0) as well as CTA rendezvous. gpu.barrier
// and deferred publication barriers only rendezvous; they cannot retire ds2buf.
bool isScalePublicationBarrier(Operation *op) {
  auto barrier = dyn_cast<gpu::BarrierOp>(op);
  return barrier && barrier.hasAddrSpace(gpu::AddrSpace::Local) &&
         !op->hasAttr(kDropPublicationLgkmcnt);
}

// Resolve K views to the complete allocation of their defining scale_write.
// Conservatively track the whole allocation, including all view windows.
// Scale Buffer intervals are in rows, including alignment gaps;
// this analysis never mixes them with LDS byte intervals.
std::optional<Interval<size_t>>
getScaleMemoryRange(const MemoryEffects::EffectInstance &effect) {
  if (effect.getResource() != amdgpu::ScaledMemory::get())
    return std::nullopt;
  Value storage = effect.getValue();
  auto write = storage ? getScaleBufferView(storage).allocation
                       : amdgpu::ScaleWriteOp{};
  if (!write || !write.getRowBaseAttr())
    return std::nullopt;
  auto type = write.getResult().getType();
  auto layout = cast<amdgpu::ScaleEncodingAttr>(type.getEncoding());
  auto block = layout.getBlockShape();
  size_t rows = llvm::divideCeil(type.getShape()[0], block[0]) *
                llvm::divideCeil(type.getShape()[1], block[1]) *
                layout.getRowStride();
  size_t base = write.getRowBaseAttr().getInt();
  return Interval<size_t>(base, base + rows);
}

// Reuse native CFG traversal, function summaries and RAW/WAR/WAW checks.
// Existing wait-and-CTA barriers publish Scale Buffer writes. Shared membar runs
// afterwards and reuses Scale barriers for pending LDS dependencies.
class ScaleMembarAnalysis : public triton::PostOrderFunctionAnalysis<MembarInfo> {

private:
  void update(Operation *op, MembarInfo *info,
              FuncMapT *funcBlockInfoMap, OpBuilder *builder) override {
    if (isInAbarrierSeqInterval(op))
      return;

    auto *blockInfo = &info->pending;
    if (isScalePublicationBarrier(op)) {
      info->sync();
      return;
    }
    if (isa<ROCDL::SBarrierOp>(op) &&
        op->hasAttr(kConsumerPingpongBarrierAttrName)) {
      // This rendezvous already joins the consuming WASP partitions. Drain
      // ds2buf before it rather than adding another partition-local barrier.
      // A bare rendezvous only retires MMAC reads, never pending scale writes.
      auto wait =
          dyn_cast_or_null<amdgpu::MemoryCounterWaitOp>(op->getPrevNode());
      if (!blockInfo->syncWriteSlices.empty() &&
          (!wait || !wait.getDsAttr() || wait.getDsAttr().getInt() != 0)) {
        builder->setInsertionPoint(op);
        amdgpu::MemoryCounterWaitOp::create(
            *builder, op->getLoc(), /*load=*/nullptr, /*store=*/nullptr,
            /*ds=*/builder->getI32IntegerAttr(0));
      }
      info->sync();
      return;
    }
    auto barrier = dyn_cast<gpu::BarrierOp>(op);
    if (isa<mlir::gpu::BarrierOp>(op) ||
        (barrier && barrier.hasAddrSpace(gpu::AddrSpace::Local))) {
      // MMAC consumes scale as an instruction input. Joining its consuming
      // waves retires reads, but does not drain asynchronous ds2buf writes.
      blockInfo->syncReadSlices.clear();
      return;
    }

    BlockInfo current;
    if (auto call = dyn_cast<CallOpInterface>(op)) {
      if (auto summary = getCallSummary(call, *funcBlockInfoMap)) {
        if (blockInfo->isIntersected(summary->entryBlockInfo, nullptr, nullptr)) {
          builder->setInsertionPoint(op);
          gpu::BarrierOp::create(*builder, op->getLoc(), gpu::AddrSpace::Local);
          info->sync();
        }
        info->applyCallSummary(*summary);
      }
      return;
    } else if (auto effects = dyn_cast<MemoryEffectOpInterface>(op)) {
      SmallVector<MemoryEffects::EffectInstance> instances;
      effects.getEffects(instances);
      for (const auto &effect : instances) {
        auto range = getScaleMemoryRange(effect);
        if (!range)
          continue;
        if (isa<MemoryEffects::Read>(effect.getEffect()))
          current.syncReadSlices[AllocationSlice(*range)].insert(op);
        else if (isa<MemoryEffects::Write>(effect.getEffect()))
          current.syncWriteSlices[AllocationSlice(*range)].insert(op);
      }
    }

    if (blockInfo->isIntersected(current, nullptr, nullptr)) {
      builder->setInsertionPoint(op);
      gpu::BarrierOp::create(*builder, op->getLoc(), gpu::AddrSpace::Local);
      info->sync();
    }
    info->addBlockInfo(current);
  }
};

} // namespace

void addLocalBarrierForScaleMemory(ModuleAllocation *allocation) {
  bool hasScales = false;
  allocation->getModuleOp().walk([&](amdgpu::ScaleWriteOp) { hasScales = true; });
  if (!hasScales)
    return;
  // gfx946 keeps ttg.async_wait through asyncmark lowering. Expose its
  // rendezvous before Scale analysis, rather than waiting for Shared membar.
  allocation->getModuleOp().walk([&](gpu::AsyncWaitOp wait) {
    if (isInAbarrierSeqInterval(wait))
      return;
    auto next = wait->getNextNode();
    auto barrier = dyn_cast_or_null<gpu::BarrierOp>(next);
    if (isa_and_nonnull<mlir::gpu::BarrierOp>(next) ||
        (barrier && barrier.hasAddrSpace(gpu::AddrSpace::Local)))
      return;
    OpBuilder builder(wait);
    builder.setInsertionPointAfter(wait);
    gpu::BarrierOp::create(builder, wait.getLoc(), gpu::AddrSpace::Local);
  });
  ScaleMembarAnalysis::runModule(
      allocation->getModuleOp(),
      [](FunctionOpInterface) { return ScaleMembarAnalysis(); });
}

} // namespace mlir::triton::HCU
