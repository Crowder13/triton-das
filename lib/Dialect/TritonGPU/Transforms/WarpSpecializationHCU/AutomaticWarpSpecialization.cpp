#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "third_party/nvidia/include/Dialect/NVWS/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Partition.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "triton/Dialect/TritonGPU/Transforms/AbarrierIdManager.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "WarpSpecialization/PartitionAttrs.h"

using namespace mlir;
using namespace triton;
using namespace triton::gpu;
namespace ttng = triton::nvidia_gpu;

namespace {
// Annotate unannotated ops inside warp-specialized loops with the root
// partition (index 0). Upstream WS passes annotate every op, but legacy HCU
// passes (and the ops they create) may leave ops unannotated, relying on the
// old convention that unannotated ops implicitly belong to the root partition.
// After upstream faeb1eb54, `getPartitionIds` assumes the `ttg.partition`
// attribute is present, so a missing annotation is undefined behavior. This
// pass materializes the root annotation before any HCU pass calls
// `WarpSchedule::deserialize`, restoring the legacy "unannotated == root"
// semantics without special-casing the shared `Partition.cpp` infrastructure.
//
// HCU warp specialization is encoded as a `ttg.warp_specialize.tag` attribute
// on an `scf.for` (not as a `ttg.warp_specialize` op), so we walk every such
// loop and annotate ops within its body.
struct AnnotateRootPartitionPass
    : PassWrapper<AnnotateRootPartitionPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AnnotateRootPartitionPass)

  void runOnOperation() override {
    ModuleOp module = getOperation();
    SetVector<int> rootId;
    rootId.insert(0);
    module.walk([&](scf::ForOp loop) {
      // A loop is warp-specialized if it carries either the legacy
      // `ttg.warp_specialize.tag` attribute or the `tt.warp_specialize` unit
      // attribute (the latter is what `tl.range(warp_specialize=True)` lowers
      // to). Annotate every op nested under such a loop that lacks a partition
      // with the root partition (index 0), so that downstream HCU passes which
      // assume `ttg.partition` is present (and the dialect verifier which
      // requires all children of a `tt.warp_specialize` loop / partitioned op to
      // carry it) don't trip on ops inside e.g. `tt.reduce` bodies.
      if (!loop->hasAttr(kWarpSpecializeTagAttrName) &&
          !loop->hasAttr("tt.warp_specialize"))
        return;
      loop.getBody()->walk([&](Operation *op) {
        if (!hasPartition(op))
          setPartition(op, rootId);
      });
    });
  }
};
} // namespace

//===----------------------------------------------------------------------===//
// Pass Definition
//===----------------------------------------------------------------------===//

namespace mlir::triton::gpu {
#define GEN_PASS_DEF_TRITONGPUAUTOMATICWARPSPECIALIZATIONHCU
#include "triton/Dialect/TritonGPU/Transforms/Passes.h.inc"
} // namespace mlir::triton::gpu

namespace {
struct AutomaticWarpSpecialization
    : triton::gpu::impl::TritonGPUAutomaticWarpSpecializationHCUBase<
          AutomaticWarpSpecialization> {
  using TritonGPUAutomaticWarpSpecializationHCUBase::
      TritonGPUAutomaticWarpSpecializationHCUBase;

  void runOnOperation() override;
};
} // namespace

void AutomaticWarpSpecialization::runOnOperation() {
  // Reset abarrier ID manager state at the beginning of this pass so that
  // abarrier allocations do not leak across different invocations.
  triton::resetAbarrierIds();

  OpPassManager pm;
  pm.addPass(createTritonGPUConvertLayoutThroughShared());
  pm.addPass(std::make_unique<AnnotateRootPartitionPass>());
  pm.addPass(createTritonGPUPartitionSchedulingHCU());
  pm.addPass(std::make_unique<AnnotateRootPartitionPass>());
  pm.addPass(createTritonGPULoadMMASpecializationHCU(
      {numStages, wdraEnabled, waspNumLoadWarps, waspNumMmaWarps}));
  pm.addPass(std::make_unique<AnnotateRootPartitionPass>());
  pm.addPass(createTritonGPURewritePartitionDependenciesHCU());
  // `int-range-optimizations` and SCCP are good at cleaning up loop arithmetic.
  // FIXME: Re-enable integer range analysis once it is fixed.
  // pm.addPass(arith::createIntRangeOptimizationsPass());
  pm.addPass(createSCCPPass());
  pm.addPass(createCSEPass());
  pm.addPass(createNVWSAssignStagePhase());
  pm.addPass(createNVWSLowerAref());
  if (wdraEnabled && waspNumMmaWarps > 4) {
    pm.addPass(createTritonGPUDataPartition());
    pm.addPass(createTritonGPUSplitMmaPartitions());
  }
  pm.addPass(std::make_unique<AnnotateRootPartitionPass>());
  pm.addPass(createTritonGPUPartitionLoopsHCU());
  pm.addPass(createNVWSLowerWarpGroup());
  if (failed(runPipeline(pm, getOperation())))
    return signalPassFailure();

  // Cleanup code generated by warp specialization.
  RewritePatternSet patterns(&getContext());
  populateForOpDeadArgumentElimination(patterns);
  scf::ForOp::getCanonicalizationPatterns(patterns, &getContext());
  scf::IfOp::getCanonicalizationPatterns(patterns, &getContext());
  WarpSpecializeOp::getCanonicalizationPatterns(patterns, &getContext());
  if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
    return signalPassFailure();

  pm.clear();
  TritonGPUOptimizePartitionWarpsHCUOptions opts;
  opts.wdraEnabled = wdraEnabled;
  opts.waspNumLoadWarps = waspNumLoadWarps;
  opts.waspNumMmaWarps = waspNumMmaWarps;
  pm.addPass(createTritonGPUOptimizePartitionWarpsHCU(opts));
  pm.addPass(createTritonGPUScheduleLoops());
  if (failed(runPipeline(pm, getOperation())))
    return signalPassFailure();
}
