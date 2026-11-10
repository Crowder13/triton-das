#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Conversion/TritonToTritonGPU/Passes.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "TritonHCU/WaspSplitPlan.h"
#include "third_party/amd/include/Dialect/TritonAMDGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "llvm/ADT/ScopeExit.h"
#include <climits>
#include <memory>

using namespace mlir;
using namespace triton;
using namespace triton::gpu;
namespace ttng = triton::nvidia_gpu;
namespace tta = triton::amdgpu;

//===----------------------------------------------------------------------===//
// relayoutWarps
//===----------------------------------------------------------------------===//

using RunPipelineFn = function_ref<LogicalResult(OpPassManager &, ModuleOp)>;

// Take the body of a partition into a new `tt.func`. We can use this to run a
// full compiler pipeline on the partition.
static OwningOpRef<ModuleOp> takeIntoFunction(ModuleAxisInfoAnalysis &axisInfo,
                                              Region *partition, int numWarps) {
  // Forward the module attributes (target, number of threads per warp, etc.)
  // onto the container module.
  ModuleOp mod = axisInfo.getModuleOp();
  OwningOpRef<ModuleOp> container = ModuleOp::create(mod.getLoc());
  Block *containerBlock = container->getBody();

  auto b = OpBuilder::atBlockBegin(containerBlock);
  FunctionType funcType = b.getFunctionType(partition->getArgumentTypes(), {});
  auto containerFunc = FuncOp::create(b, mod.getLoc(), "container", funcType);
  containerFunc.getBody().takeBody(*partition);
  container.get()->setAttrs(mod->getAttrs());
  container.get()->setAttr(AttrNumWarpsName, b.getI32IntegerAttr(numWarps));

  // Replace `ttg.warp_return` with `tt.return` to make the IR valid.
  containerFunc.walk([&](WarpReturnOp op) {
    b.setInsertionPoint(op);
    ReturnOp::create(b, op.getLoc());
    op.erase();
  });

  // This should make valid IR.
  if (failed(mlir::verify(*container)))
    llvm::report_fatal_error("expected partition region to make valid IR");

  // Attach axis info properties.
  auto wsOp = partition->getParentOfType<WarpSpecializeOp>();
  auto *funcInfo =
      axisInfo.getFuncData(wsOp->getParentOfType<FunctionOpInterface>());
  assert(funcInfo && "expected to find function axis info");
  for (auto [i, capture] :
       llvm::enumerate(wsOp.getPartitionOp().getExplicitCaptures())) {
    AxisInfo info = funcInfo->lookup(capture);
    containerFunc.setArgAttr(i, "tt.contiguity",
                             b.getI64IntegerAttr(info.getContiguity(0)));
    containerFunc.setArgAttr(i, "tt.divisibility",
                             b.getI64IntegerAttr(info.getDivisibility(0)));
    containerFunc.setArgAttr(i, "tt.constancy",
                             b.getI64IntegerAttr(info.getConstancy(0)));
  }

  return container;
}

// Take the partition body out of the container module and function.
static void extractPartitionBody(OwningOpRef<ModuleOp> container,
                                 Region *partition) {
  auto containerFunc = cast<FuncOp>(container->lookupSymbol("container"));

  // Rewrite the returns.
  containerFunc.walk([](ReturnOp op) {
    OpBuilder b(op);
    WarpReturnOp::create(b, op.getLoc());
    op.erase();
  });

  partition->takeBody(containerFunc.getBody());
}

static SmallVector<unsigned> resizeWarpsPerCTA(ArrayRef<unsigned> oldWarps,
                                               unsigned newNumWarps,
                                               unsigned growAxis) {
  SmallVector<unsigned> warps(oldWarps);
  unsigned numWarps = product(warps);
  while (numWarps > newNumWarps) {
    *llvm::max_element(warps) /= 2;
    numWarps /= 2;
  }
  while (numWarps < newNumWarps) {
    warps[growAxis] *= 2;
    numWarps *= 2;
  }
  return warps;
}

// Reset the layouts of operations in a region and re-run layout assignment.
static LogicalResult relayoutWarps(ModuleAxisInfoAnalysis &axisInfo,
                                   Region *partition, int prevNumWarps,
                                   int newNumWarps, RunPipelineFn runPipeline) {
  bool hasMlsOperand = false;
  partition->walk([&](LocalLoadOp load) {
    hasMlsOperand |=
        isa<HCUMlsSharedEncodingAttr>(load.getSrc().getType().getEncoding());
  });
  if (hasMlsOperand) {
    AttrTypeReplacer replacer;
    replacer.addReplacement([&](AMDMfmaEncodingAttr encoding) -> Attribute {
      return AMDMfmaEncodingAttr::get(
          encoding.getContext(), encoding.getVersion(),
          resizeWarpsPerCTA(encoding.getWarpsPerCTA(), newNumWarps,
                            /*growAxis=*/0),
          encoding.getInstrShape(), encoding.getIsTransposed(),
          encoding.getCGALayout(), encoding.getTilesPerWarp(),
          encoding.getElementBitWidth(), encoding.getMmacLayout());
    });
    replacer.addReplacement([&](BlockedEncodingAttr encoding) -> Attribute {
      return BlockedEncodingAttr::get(
          encoding.getContext(), encoding.getSizePerThread(),
          encoding.getThreadsPerWarp(),
          resizeWarpsPerCTA(encoding.getWarpsPerCTA(), newNumWarps,
                            /*growAxis=*/0),
          encoding.getOrder(), encoding.getCGALayout());
    });
    for (Operation &op : partition->front())
      replacer.recursivelyReplaceElementsIn(&op, /*replaceAttrs=*/true,
                                            /*replaceLocs=*/false,
                                            /*replaceTypes=*/true);
    partition->walk([](arith::ConstantOp op) {
      if (auto value = dyn_cast<DenseElementsAttr>(op.getValue()))
        op.setValueAttr(value.reshape(cast<ShapedType>(op.getType())));
    });
    return success();
  }

  OwningOpRef<ModuleOp> container =
      takeIntoFunction(axisInfo, partition, prevNumWarps);

  // Start by removing all tensor encodings.
  mlir::AttrTypeReplacer replacer;
  replacer.addReplacement(
      [](RankedTensorType ty) { return ty.cloneWithEncoding({}); });
  // But don't remove them from the tensors inside descriptors.
  replacer.addReplacement([](TensorDescType ty) -> std::pair<Type, WalkResult> {
    return {ty, WalkResult::skip()};
  });
  replacer.recursivelyReplaceElementsIn(*container, /*replaceAttrs=*/false,
                                        /*replaceLocs=*/false,
                                        /*replaceTypes=*/true);

  ModuleOp mod = axisInfo.getModuleOp();
  auto target = mod->getAttrOfType<StringAttr>(AttrTargetName);
  if (!target)
    return mlir::emitError(mod.getLoc(), "module missing target specification");
  int threadsPerWarp = TritonGPUDialect::getThreadsPerWarp(mod);
  int numCTAs = TritonGPUDialect::getNumCTAs(mod);

  // Enable `convert-triton-to-tritongpu` to rematerialize source layouts for
  // TTG dialect operations. They will get cleared later.
  OpPassManager pm;
  pm.addPass(
      createConvertTritonToTritonGPU({target.str(), newNumWarps, threadsPerWarp,
                                      numCTAs, /*enableSourceRemat=*/true}));
  pm.addPass(createRelayoutTritonGPU());
  if (failed(runPipeline(pm, *container)))
    return failure();
  // Clear source rematerializations by propagating the source layout.
  container->walk([](UnrealizedConversionCastOp op) {
    op.getResult(0).replaceAllUsesWith(op.getOperand(0));
    op.erase();
  });

  pm.clear();
  pm.addPass(createTritonGPUCoalesce());
  pm.addPass(createTritonGPURemoveLayoutConversions());
  pm.addPass(createTritonGPUOptimizeThreadLocality());
  //pm.addPass(createTritonGPUAccelerateMatmul());
  pm.addPass(createTritonGPURemoveLayoutConversions());
  if (failed(runPipeline(pm, *container)))
    return failure();

  extractPartitionBody(std::move(container), partition);
  return success();
}

//===----------------------------------------------------------------------===//
// optimizePartitionWarps
//===----------------------------------------------------------------------===//

// Get the number of i32 registers required to store a tensor.
static unsigned getTensorNumI32Regs(RankedTensorType ty) {
  unsigned numElems = getTotalElemsPerThread(ty) *
                      product(getThreadsPerWarp(ty)) *
                      product(getWarpsPerCTA(ty));
  unsigned elSize =
      isa<PointerType>(ty.getElementType()) ? 64 : ty.getElementTypeBitWidth();
  return numElems * elSize / 32;
}

static bool regionIsLoadPartition(Region *region) {
  bool hasProducer = false;
  bool hasDot = false;
  region->walk([&](Operation *op) {
    if (isa<LoadOp, LocalStoreOp, tta::MatrixLoadToLocalOp>(op))
      hasProducer = true;
    if (isa<triton::DotOpInterface>(op))
      hasDot = true;
  });
  return hasProducer && !hasDot;
}

static int regionMinTaskId(Region *region) {
  int minId = INT_MAX;
  region->walk([&](Operation *op) {
    if (auto attr = op->getAttrOfType<DenseI32ArrayAttr>("async_task_id"))
      for (int32_t taskId : attr.asArrayRef())
        minId = std::min(minId, static_cast<int>(taskId));
  });
  return minId == INT_MAX ? 0 : minId;
}

static void reorderPartitionsLoadFirst(WarpSpecializeOp wsOp) {
  auto regions = llvm::to_vector(wsOp.getPartitionRegions());
  SmallVector<unsigned> order;
  for (unsigned index = 0; index < regions.size(); ++index)
    order.push_back(index);
  llvm::stable_sort(order, [&](unsigned lhs, unsigned rhs) {
    bool lhsLoad = regionIsLoadPartition(regions[lhs]);
    bool rhsLoad = regionIsLoadPartition(regions[rhs]);
    if (lhsLoad != rhsLoad)
      return lhsLoad;
    return regionMinTaskId(regions[lhs]) < regionMinTaskId(regions[rhs]);
  });
  SmallVector<std::unique_ptr<Region>> bodies;
  for (Region *region : regions) {
    bodies.push_back(std::make_unique<Region>());
    bodies.back()->takeBody(*region);
  }
  SmallVector<int32_t> oldWarps(wsOp.getPartitionNumWarps());
  SmallVector<int32_t> newWarps;
  for (auto [index, source] : llvm::enumerate(order)) {
    regions[index]->takeBody(*bodies[source]);
    newWarps.push_back(oldWarps[source]);
  }
  wsOp.setPartitionNumWarps(newWarps);
}

static unsigned estimateProducerRegs(Region *partition, unsigned fallback) {
  bool hasGlobalLoad = false;
  bool hasBufferLoadLds = false;
  bool hasRegisterLoad = false;
  unsigned loadRegs = 0;
  unsigned maxTensorRegs = 0;
  partition->walk([&](Operation *op) {
    if (isa<tta::MatrixLoadToLocalOp>(op))
      hasGlobalLoad = true;
    if (auto load = dyn_cast<tta::BufferLoadToLocalOp>(op)) {
      hasGlobalLoad = true;
      hasBufferLoadLds = true;
      unsigned elements = getTotalElemsPerThread(load.getOffsets().getType());
      unsigned bits = load.getDest().getType().getElementTypeBitWidth();
      loadRegs += llvm::divideCeil(elements * bits, 32u);
    }
    for (Type type :
         llvm::concat<Type>(op->getOperandTypes(), op->getResultTypes())) {
      auto tensor = dyn_cast<RankedTensorType>(type);
      if (!tensor || isa<PointerType>(tensor.getElementType()))
        continue;
      unsigned words = llvm::divideCeil(
          getTotalElemsPerThread(tensor) * tensor.getElementTypeBitWidth(), 32u);
      maxTensorRegs = std::max(maxTensorRegs, words);
    }
    if (isa<LoadOp, tta::BufferLoadOp>(op)) {
      if (auto tensor = dyn_cast<RankedTensorType>(op->getResult(0).getType())) {
        hasGlobalLoad = true;
        hasRegisterLoad = true;
        unsigned elements = getTotalElemsPerThread(tensor);
        unsigned bits = isa<PointerType>(tensor.getElementType())
                            ? 64
                            : tensor.getElementTypeBitWidth();
        loadRegs += llvm::divideCeil(elements * bits, 32u) + elements;
      }
    }
  });
  unsigned copies = hasBufferLoadLds && !hasRegisterLoad ? 1u : 2u;
  return hasGlobalLoad
             ? llvm::alignTo(24u + std::max(loadRegs, copies * maxTensorRegs), 4u)
             : fallback;
}

static LogicalResult optimizePartitionNumWarps(ModuleAxisInfoAnalysis &axisInfo,
                                               WarpSpecializeOp wsOp,
                                               RunPipelineFn runPipeline,
                                               ArrayRef<int32_t>
                                                   requestedPartitionWarps,
                                               bool wdraEnabled) {
  ModuleOp mod = axisInfo.getModuleOp();
  auto topology = triton::HCU::getWaspTopologyFromModule(mod);
  if (!topology ||
      wsOp.getPartitionNumWarps().size() != topology->numPartitions())
    return wsOp.emitError()
           << "WASP partition count does not match topology: got "
           << wsOp.getPartitionNumWarps().size() << ", expected "
           << (topology ? topology->numPartitions() : 0);
  if (wdraEnabled && llvm::any_of(requestedPartitionWarps,
                                 [](int count) { return count != 4; }))
    return wsOp.emitError("HCU WDRA requires 4 waves per partition");
  if (mod->hasAttr("hcu.wasp_explicit_partitions")) {
    if (wsOp.getPartitionNumWarps() != requestedPartitionWarps)
      return wsOp.emitError(
          "WASP partition waves do not match wasp_partition_warps");
  } else {
    reorderPartitionsLoadFirst(wsOp);
  }
  // Extremely rough estimate of the number of registers needed per partition.
  // For each partition, get the number of i32 registers used by the largest
  // tensor value.
  //
  // Because the partition region is isolated from above, we could in theory
  // compile it to PTX and read the number of registers that got allocated.
  SmallVector<unsigned> maxTensorRegs;
  for (Region *partition : wsOp.getPartitionRegions()) {
    unsigned &tensorRegs = maxTensorRegs.emplace_back(0);
    partition->walk([&](Operation *op) {
      for (Type type :
           llvm::concat<Type>(op->getOperandTypes(), op->getResultTypes())) {
        if (auto tensor = dyn_cast<RankedTensorType>(type))
          tensorRegs = std::max(tensorRegs, getTensorNumI32Regs(tensor));
      }
    });
    // Assume that the largest tensor accounts for half of the registers used
    // by a warpgroup.
    tensorRegs *= 2;
  }

  // Reduce the number of warps used by partitions. For partitions with no
  // tensor computations, always reduce them to 1 warp.
  //
  // We can't use `nvvm.setmaxnreg` because this requires a known value for
  // `maxnreg` on the kernel, which is currently controlled by the frontend.
  // Thus, assume PTXAS will evenly distribute the total pool of registers
  // across all warps.
  //
  // If the compiler could control that, then we could allow non-uniform
  // register distributions, mostly beneficial for single-warp warpgroups that
  // just do some artihmetic.
  constexpr unsigned nTotalRegs = 1 << 17; // for ShB
  const unsigned threadsPerWarp =
      TritonGPUDialect::getThreadsPerWarp(axisInfo.getModuleOp());
  const unsigned defaultNumWarps = lookupNumWarps(wsOp);

  SmallVector<int32_t> partitionNumWarps =
      llvm::to_vector(wsOp.getPartitionNumWarps());
  if (partitionNumWarps.size() != requestedPartitionWarps.size())
    return wsOp.emitError("WASP topology has ")
           << requestedPartitionWarps.size() << " entries but warp "
           << "specialization created " << partitionNumWarps.size()
           << " partitions";
  llvm::copy(requestedPartitionWarps, partitionNumWarps.begin());
  /*
  // Determine if a partition has a lower limit on the number of warps.
  SmallVector<int32_t> minWarpsForPartition(partitionNumWarps.size(), 1);
  for (auto [minWarps, region] :
       llvm::zip(minWarpsForPartition, wsOp.getPartitionRegions())) {
    region->walk([minWarps = &minWarps](Operation *op) {
      // Some instructions have critical throughput if have low register usage.
      // Make sure there are enough warps for these ops to execute quickly.
      if (isa<ttng::AsyncTMAGatherOp, ttng::AsyncTMAScatterOp,
              ttng::AsyncTMACopyGlobalToLocalOp>(op))
        *minWarps = 2;
      // TMEM ops require at least 4 warps to be able to read all lanes.
      else if (isa<ttng::TMEMLoadOp, ttng::TMEMStoreOp, ttng::TMEMAllocOp>(op))
        *minWarps = 4;
    });
  }

  bool changed;
  do {
    changed = false;

    // Assuming even distribution of registers, given the total number of warps
    // currently allocated, we can guess the number of registers PTXAS will
    // distribute to each warp.
    //
    // For example, given 18 warps and a tensor<128x256xf32> contained in an
    // 8-warp partition, we have (nTotalRegs/32/18) = ~113 regs per thread, and
    // the tensor requires 128 regs per thread in its partition. In this case,
    // nothing can be done.
    //
    // However, given a tensor<128x128xf32>, this requires only 64 regs per
    // thread in 8 warps. If we reduce the size of the warp to 4, the overall
    // regs per thread increases to (nTotalRegs/32/14) = ~146 regs per thread,
    // while the tensor now requires 128 regs per thread. This works.
    //
    // The next iteration sees ~170 regs per thread, but the tensor will require
    // 256, which is too many. So the algorithm stops at 4 warps. Evidently, if
    // there are other partitions that can be reduced, we have to iterate this
    // algorithm.
    int32_t curTotalNumWarps = std::accumulate(
        partitionNumWarps.begin(), partitionNumWarps.end(), defaultNumWarps);

    for (auto [minWarps, numWarps, tensorRegs] :
         llvm::zip(minWarpsForPartition, partitionNumWarps, maxTensorRegs)) {
      if (numWarps <= minWarps)
        continue;
      // Check if reducing the number of warps will still fit the tensor. If it
      // didn't fit to begin with, it won't fit after shrinking.
      unsigned reqRegsPerThread = tensorRegs / threadsPerWarp / (numWarps / 2);
      unsigned nextTotalNumWarps = curTotalNumWarps - (numWarps / 2);
      unsigned nextRegsPerThread =
          nTotalRegs / threadsPerWarp / nextTotalNumWarps;
      if (reqRegsPerThread <= nextRegsPerThread) {
        numWarps /= 2;
        changed = true;
        break;
      }
    }
  } while (changed);
  */

  SmallVector<int32_t> estRegUsage(partitionNumWarps.size());
  for (auto [partition, newNumWarps, prevNumWarps, tensorRegs, estRegs] :
       llvm::zip(wsOp.getPartitionRegions(), partitionNumWarps,
                 wsOp.getPartitionNumWarps(), maxTensorRegs, estRegUsage)) {
    estRegs = llvm::alignTo(
        llvm::divideCeil(tensorRegs, threadsPerWarp * newNumWarps) + 24u, 4u);

    if (newNumWarps != prevNumWarps) {
      partition->walk([&](tta::MatrixLoadToLocalOp load) {
        auto encoding = load->getAttrOfType<tta::MlsEncodingAttr>(
            tta::MlsEncodingAttr::getMnemonic());
        auto warpsPerCTA = resizeWarpsPerCTA(
            encoding.getWarpsPerCTA(), newNumWarps, encoding.getOrder()[0]);
        load->setAttr(
            tta::MlsEncodingAttr::getMnemonic(),
            tta::MlsEncodingAttr::get(
                encoding.getContext(), encoding.getOpIdx(),
                encoding.getMlsTile(), encoding.getElemBitWidth(),
                encoding.getElemBitTyKind(), encoding.getAlt2Kind(),
                encoding.getVersion(), encoding.getOrder(), warpsPerCTA));
      });
    }

    // Layouts need to be reassigned if the number of warps changed and there
    // are tensor computations.
    if (newNumWarps == prevNumWarps || !tensorRegs)
      continue;
    // We need to reassign layouts.
    if (failed(relayoutWarps(axisInfo, partition, prevNumWarps, newNumWarps,
                             runPipeline)))
      return failure();
  }
  if (wdraEnabled && !mod->hasAttr("hcu.wasp_partition_regs")) {
    auto arch = getAMDArch(mod);
    if (!arch || *arch != "gfx946")
      return wsOp.emitError("HCU WDRA requires gfx946");
    unsigned producers = topology->numLoadGroups();
    auto partitions = wsOp.getPartitionRegions();
    for (unsigned index = 0; index < producers; ++index)
      estRegUsage[index] =
          estimateProducerRegs(partitions[index], estRegUsage[index]);
    unsigned alignment = 4 * estRegUsage.size();
    int remaining = llvm::alignDown(512u, alignment);
    for (unsigned index = 0; index < producers; ++index)
      remaining -= estRegUsage[index];
    for (unsigned index = producers; index < estRegUsage.size(); ++index) {
      int partitionsLeft = estRegUsage.size() - index;
      estRegUsage[index] =
          std::clamp(remaining / partitionsLeft / 4 * 4, 4, 256);
      remaining -= estRegUsage[index];
    }
    int sum = std::accumulate(estRegUsage.begin(), estRegUsage.end(), 0);
    int padding = (alignment - sum % alignment) % alignment;
    for (int index = estRegUsage.size() - 1; index >= 0 && padding; --index) {
      int extra = std::min(padding, std::max(0, 256 - estRegUsage[index]));
      estRegUsage[index] += extra;
      padding -= extra;
    }
    mod->setAttr("hcu.wasp_partition_regs",
                 DenseI32ArrayAttr::get(wsOp.getContext(), estRegUsage));
  }
  SmallVector<int32_t> requestedRegisters = estRegUsage;
  if (auto attr =
          mod->getAttrOfType<DenseI32ArrayAttr>("hcu.wasp_partition_regs")) {
    requestedRegisters.assign(attr.asArrayRef().begin(), attr.asArrayRef().end());
    if (requestedRegisters.size() != partitionNumWarps.size())
      return wsOp.emitError(
          "WASP register quota count does not match partition count");
  }
  wsOp.setRequestedRegisters(requestedRegisters);
  wsOp.setPartitionNumWarps(partitionNumWarps);
  return success();
}

//===----------------------------------------------------------------------===//
// Pass Definition
//===----------------------------------------------------------------------===//

namespace mlir::triton::gpu {
#define GEN_PASS_DEF_TRITONGPUOPTIMIZEPARTITIONWARPSHCU
#include "triton/Dialect/TritonGPU/Transforms/Passes.h.inc"
} // namespace mlir::triton::gpu

namespace {
struct OptimizePartitionWarps
    : triton::gpu::impl::TritonGPUOptimizePartitionWarpsHCUBase<
          OptimizePartitionWarps> {
  using TritonGPUOptimizePartitionWarpsHCUBase::
      TritonGPUOptimizePartitionWarpsHCUBase;

  void runOnOperation() override;
};
} // namespace

void OptimizePartitionWarps::runOnOperation() {
  auto topology = triton::HCU::getWaspTopologyFromModule(getOperation());
  if (!topology) {
    getOperation().emitError("missing or invalid hcu.wasp_partition_warps");
    return signalPassFailure();
  }
  ArrayRef<int32_t> requestedPartitionWarps = topology->getPartitionWarps();
  ModuleAxisInfoAnalysis axisInfo(getOperation());
  auto runPipelineFn = [&](OpPassManager &pm, ModuleOp container) {
    // The module must be directly nested under the current op for `runPipeline`
    // to work.
    getOperation().push_back(container);
    llvm::scope_exit remove([&] { container->remove(); });
    return runPipeline(pm, container);
  };
  WalkResult result = getOperation().walk([&](WarpSpecializeOp wsOp) {
    if (failed(optimizePartitionNumWarps(axisInfo, wsOp, runPipelineFn,
                                         requestedPartitionWarps,
                                         wdraEnabled)))
      return WalkResult::interrupt();
    return WalkResult::skip();
  });
  if (result.wasInterrupted())
    return signalPassFailure();

  ModuleOp mod = getOperation();
  int maxNumWarps = 0;
  mod.walk([&](WarpSpecializeOp op) {
    maxNumWarps = std::max<int>(maxNumWarps, op.getTotalPartitionWarps());
  });

  OpBuilder b(mod);
  auto totalNumWarps = maxNumWarps;
  mod->setAttr("ttg.total-num-warps", b.getI32IntegerAttr(totalNumWarps));

  mod.walk([&](WarpSpecializeOp op) {
    ArrayRef<int32_t> arr = op.getPartitionNumWarps();

    // Allocate the start IDs such that the largest warpgroups have lower
    // starting warp IDs.
    // FIXME: Handle aligning warp group IDs to 4 for TMEM.
    SmallVector<std::pair<unsigned, int32_t>> idxAndSize;
    for (auto [i, size] : llvm::enumerate(arr))
      idxAndSize.emplace_back(i, size);
    //llvm::sort(idxAndSize,
    //            [&](auto lhs, auto rhs) { return lhs.second > rhs.second; });

    SmallVector<int32_t> startIds(arr.size());
    int startId = 0;
    for (auto [i, size] : idxAndSize) {
      startIds[i] = startId;
      startId += size;
    }
    op.setWarpGroupStartIds(startIds);
  });

}
