#include "third_party/amd/lib/TritonAMDGPUToLLVM/TargetInfo.h"
#include <climits>
#include <cstdlib>
#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/Conversion/GPUToROCDL/GPUToROCDLPass.h"
#include "mlir/Dialect/AMDGPU/Utils/Chipset.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/IR/InlineAsm.h"
#include "triton/Conversion/TritonGPUToLLVM/Passes.h"
#include "triton/Conversion/TritonGPUToLLVM/TypeConverter.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "TritonHCU/Passes.h"
#include "TritonHCU/TargetUtils.h"
#include "TritonHCU/WaspSplitPlan.h"
#include "third_party/amd/include/Dialect/TritonAMDGPU/IR/Dialect.h"

namespace mlir::triton {
#define GEN_PASS_DEF_HCUCONVERTWARPSPECIALIZETOLLVM
#include "TritonHCU/Passes.h.inc"
} // namespace mlir::triton

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;

//===----------------------------------------------------------------------===//
// convertOpTypes
//===----------------------------------------------------------------------===//

static void convertOpTypes(Operation *op, const TypeConverter &typeConverter) {
  ImplicitLocOpBuilder b(op->getLoc(), op);
  SmallVector<Value> operands = llvm::to_vector(op->getOperands());
  for (Value &operand : operands) {
    Type type = typeConverter.convertType(operand.getType());
    if (type != operand.getType()) {
      operand =
          b.create<UnrealizedConversionCastOp>(type, operand).getResult(0);
    }
  }
  op->setOperands(operands);

  for (Region &region : op->getRegions()) {
    b.setInsertionPointToStart(&region.front());
    for (BlockArgument arg : llvm::to_vector(region.getArguments())) {
      Type type = typeConverter.convertType(arg.getType());
      BlockArgument newArg = region.addArgument(type, arg.getLoc());
      auto cast = b.create<UnrealizedConversionCastOp>(arg.getType(), newArg);
      arg.replaceAllUsesWith(cast.getResult(0));
      region.eraseArgument(0);
    }
  }

  SmallVector<Type> resultTypes;
  (void)typeConverter.convertTypes(op->getResultTypes(), resultTypes);
  if (TypeRange(resultTypes) == op->getResultTypes())
    return;
  OperationState state(op->getLoc(), op->getName(), op->getOperands(),
                       resultTypes, op->getAttrs());
  for (Region &region : op->getRegions())
    state.addRegion()->takeBody(region);
  b.setInsertionPoint(op);
  Operation *newOp = b.create(state);

  SmallVector<Value> results;
  for (auto [i, result, type] :
       llvm::enumerate(newOp->getResults(), op->getResultTypes())) {
    auto cast = b.create<UnrealizedConversionCastOp>(type, result);
    op->getResult(i).replaceAllUsesWith(cast.getResult(0));
  }
  op->erase();
}

//===----------------------------------------------------------------------===//
// Utilities
//===----------------------------------------------------------------------===//

// Reserve one barrier for the default warp group, one for the start barrier,
// and one for the end barrier.
enum BarrierIndex {
  kSwitchLoopBarrierIdx,
  // Shared by both MMA consumers (tritonhcu-consumer-pingpong). Replaces the
  // unused partition-start slot so reserved IDs stay 0..5.
  kConsumerPingpongBarrierIdx,
  kAbarrierInvBarrierIdx,
  kPartitionEndBarrierIdx,
  kDefaultWarpGroupBarrierIdx,
  kReturnBarrierIdx,
  kNumReservedBarriers,
  kNumBarriers = 16
};

static void createBarrier(TritonLLVMIRRewriter &b, unsigned barIdx,
                          std::optional<unsigned> numWarps,
                          bool disableEbarrier) {
  assert(barIdx < 16 && "not enough barriers");
  // Counted rendezvous must be handled before reaching native CTA lowering.
  if (disableEbarrier) {
    assert((!numWarps || *numWarps == 0) &&
           "counted synchronization cannot use a whole-CTA s_barrier");
    b.create<ROCDL::SBarrierOp>();
    return;
  }
  if (numWarps.has_value()) {
    b.create<ROCDL::HCUEbarrierSyncOp>(barIdx, numWarps.value());
  } else {
    b.create<ROCDL::HCUEbarrierSyncOp>(barIdx, 0);
  }
}

static bool isWarpGroupBarrierOp(Operation *op) {
  return isa<ROCDL::BarrierOp, ROCDL::SBarrierOp>(op);
}

static void rewriteBarrierOp(Operation *op, unsigned barIdx,
                             std::optional<unsigned> numWarps,
                             bool disableEbarrier) {
  TritonLLVMIRRewriter b(op->getLoc(), op);
  createBarrier(b, barIdx, numWarps, disableEbarrier);
  op->erase();
}

//===----------------------------------------------------------------------===//
// elideTrivialCaptures
//===----------------------------------------------------------------------===//

static LogicalResult findTrivialSubcomputation(LLVM::LLVMFuncOp func,
                                               Value capture,
                                               SetVector<Operation *> &ops) {
  SetVector<Value> worklist;
  worklist.insert(capture);
  for (unsigned i = 0; i != worklist.size(); ++i) {
    Value capture = worklist[i];
    // Check for a kernel argument.
    if (auto arg = dyn_cast<BlockArgument>(capture)) {
      if (arg.getOwner() == &func.getBody().front())
        continue;
      // Otherwise, this is some other block argument that cannot be elided.
      return failure();
    }

    Operation *op = capture.getDefiningOp();
    // Check if the defining op can be rematerialized. At the LLVM level,
    // checking for pure is probably a good enough heuristic.
    if (isPure(op)) {
      ops.insert(op);
      worklist.insert(op->operand_begin(), op->operand_end());
      continue;
    }
    // The op cannot be rematerialized.
    return failure();
  }

  // Cap the number of ops that can be rematerialized.
  // FIXME: This is arbitrary. Maybe use as a autotune parameter.
  //return success(ops.size() <= 16);
  return success();
}

static void elideTrivialCaptures(LLVM::LLVMFuncOp func,
                                 ArrayRef<WarpSpecializeOp> wsOps) {
  // The goal is to completely eliminate captures by hoisting or rematerializing
  // computations. We could minimize captures by rematerializing
  // subcomputations, but that is much more complicated. Prefer rematerializing
  // because that reduces liveranges. If subgraphs are duplicated more than
  // once, we will rely on CSE to clean them up.
  SetVector<Operation *> subgraph;
  for (WarpSpecializeOp wsOp : wsOps) {
    llvm::BitVector toErase(wsOp.getNumOperands());
    for (auto [i, capture] : llvm::enumerate(wsOp.getExplicitCaptures())) {
      subgraph.clear();
      if (failed(findTrivialSubcomputation(func, capture, subgraph))) {
        auto partitions = wsOp.getPartitionRegions();
        if (llvm::any_of(llvm::drop_begin(partitions), [&](Region *region) {
              return !region->getArgument(i).use_empty();
            }))
          continue;
        // Only partition 0 reaches the preamble and branches directly into its
        // region. Keep its non-rematerializable captures in registers instead
        // of passing them back to the same waves through shared memory.
        partitions.front()->getArgument(i).replaceAllUsesWith(capture);
        toErase.set(i);
        continue;
      }
      toErase.set(i);
      subgraph = topologicalSort(subgraph);

      for (Region *region : wsOp.getPartitionRegions()) {
        OpBuilder b(region);
        IRMapping mapping;
        for (Operation *op : subgraph) {
          b.clone(*op, mapping);
        }
        Value remat = capture;
        if (!subgraph.empty()) {
          unsigned resultIdx = cast<OpResult>(capture).getResultNumber();
          remat = mapping.lookup(subgraph.back())->getResult(resultIdx);
        }
        region->getArgument(i).replaceAllUsesWith(remat);
      }
    }

    wsOp->eraseOperands(toErase);
    for (Region *region : wsOp.getPartitionRegions()) {
      region->front().eraseArguments(toErase);
    }
  }
}

//===----------------------------------------------------------------------===//
// lowerWarpSpecialize
//===----------------------------------------------------------------------===//

struct PartitionBarrierGroup {
  unsigned ebarrierId;
  unsigned numWarps;
  SmallVector<Operation *> barriers;
};

// EB and AB use the same rendezvous groups for explicit partitions.
// Reuse one group per partition index across multiple WarpSpecializeOps (which
// share identical partitionNumWarps). In both modes, only rewrite
// compiler-inserted partition barriers (`hcu.partition_barrier` from membar or
// LLVM lowering, plus `hcu.consumer_pingpong`), leaving user-authored barriers
// (`hcu.s_barrier`, `gl.thread_barrier`, `tl.debug_barrier`) untouched.
static SmallVector<PartitionBarrierGroup>
collectPartitionBarriers(ArrayRef<WarpSpecializeOp> wsOps,
                         unsigned mmaNumWarps) {
  WarpSpecializeOp firstWs = wsOps.front();
  auto firstWarps = firstWs.getPartitionNumWarps();
  SmallVector<PartitionBarrierGroup> perPartition;
  perPartition.reserve(firstWarps.size());
  for (auto [idx, numWarps] : llvm::enumerate(firstWarps)) {
    perPartition.push_back(PartitionBarrierGroup{
        static_cast<unsigned>(idx) + kNumReservedBarriers,
        static_cast<unsigned>(numWarps),
        {}});
  }
  PartitionBarrierGroup pingpong{kConsumerPingpongBarrierIdx, mmaNumWarps, {}};
  for (WarpSpecializeOp ws : wsOps) {
    for (auto [idx, partition] : llvm::enumerate(ws.getPartitionRegions())) {
      partition->walk([&](Operation *op) {
        if (!isWarpGroupBarrierOp(op))
          return;
        if (op->hasAttr(triton::HCU::kConsumerPingpongBarrierAttrName)) {
          pingpong.barriers.push_back(op);
          return;
        }
        if (!op->hasAttr(triton::HCU::kPartitionBarrierAttrName))
          return;
        perPartition[idx].barriers.push_back(op);
      });
    }
  }
  SmallVector<PartitionBarrierGroup> groups;
  for (auto &group : perPartition)
    if (!group.barriers.empty())
      groups.push_back(std::move(group));
  if (!pingpong.barriers.empty())
    groups.push_back(std::move(pingpong));
  return groups;
}

static LogicalResult rewriteWarpGroupBarriers(
    LLVM::LLVMFuncOp func, ArrayRef<PartitionBarrierGroup> partitionBarriers,
    unsigned defaultNumWarps, bool disableEbarrier) {
  if (disableEbarrier)
    return success();
  func.walk<mlir::WalkOrder::PreOrder>([&](Operation *op) {
    // Walk into default regions but not partition regions.
    if (isa<WarpSpecializePartitionsOp>(op))
      return WalkResult::skip();

    if (isWarpGroupBarrierOp(op)) {
      rewriteBarrierOp(op, kDefaultWarpGroupBarrierIdx, defaultNumWarps,
                       disableEbarrier);
      return WalkResult::skip();
    }

    return WalkResult::advance();
  });

  for (const auto &group : partitionBarriers) {
    if (group.ebarrierId >= kNumBarriers) {
      return func.emitError("cannot support more than ")
             << (kNumBarriers - kNumReservedBarriers)
             << " warp group partitions";
    }
    for (Operation *barrier : group.barriers)
      rewriteBarrierOp(barrier, group.ebarrierId, group.numWarps,
                       disableEbarrier);
  }
  return success();
}

// The Abarrier spec requires initialization before use and a constant
// initialization ID. Collect occupied IDs from ROCDL, LLVM intrinsics, and
// inline assembly initializers, including those inside WASP partitions.
static FailureOr<llvm::BitVector>
collectUserAbarriers(LLVM::LLVMFuncOp func) {
  llvm::BitVector used(16);
  auto reserve = [&](Operation *op, Value id) {
    APInt constant;
    if (!id || !matchPattern(id, m_ConstantInt(&constant)) ||
        constant.isNegative() || constant.getActiveBits() > 4) {
      op->emitError("Abarrier initialization requires a constant ID in [0, 16)");
      return WalkResult::interrupt();
    }
    used.set(constant.getZExtValue());
    return WalkResult::advance();
  };

  WalkResult result = func.walk([&](Operation *op) -> WalkResult {
    if (auto init = dyn_cast<ROCDL::HCUAbarrierInitOp>(op))
      return reserve(op, init.getBarId());
    if (auto intrinsic = dyn_cast<LLVM::CallIntrinsicOp>(op))
      if (intrinsic.getIntrin() == "llvm.hcu.s.abarrier.init")
        return reserve(op, op->getNumOperands() > 0 ? op->getOperand(0) : Value());

    auto assembly = dyn_cast<LLVM::InlineAsmOp>(op);
    if (!assembly || !assembly.getAsmString().contains("s_abarrier_init"))
      return WalkResult::advance();

    auto constraints =
        llvm::InlineAsm::ParseConstraints(assembly.getConstraints());
    SmallVector<StringRef> lines;
    assembly.getAsmString().split(lines, '\n');
    for (StringRef line : lines) {
      line = line.split(';').first.split("//").first.trim();
      size_t init = line.find("s_abarrier_init");
      if (init == StringRef::npos)
        continue;
      auto isSpace = [](char c) { return c == ' ' || c == '\t'; };
      if (init > 0 && !isSpace(line[init - 1]))
        continue;
      StringRef rest = line.drop_front(init + 15);
      if (!rest.empty() && !isSpace(rest.front()))
        continue;
      StringRef idText = rest.trim().split(',').first.trim();
      unsigned id;
      if (!idText.getAsInteger(0, id) && id < 16) {
        used.set(id);
        continue;
      }

      // $N / ${N} numbers the constraints. Only constraints with arguments
      // contribute operands to the LLVM inline asm op.
      Value input;
      if (idText.consume_front("$")) {
        if (idText.starts_with("{") && idText.ends_with("}"))
          idText = idText.drop_front().drop_back();
        if (!idText.getAsInteger(10, id) && id < constraints.size() &&
            constraints[id].Type == llvm::InlineAsm::isInput) {
          unsigned index = llvm::count_if(
              ArrayRef(constraints).take_front(id),
              [](const auto &constraint) { return constraint.hasArg(); });
          if (index < op->getNumOperands())
            input = op->getOperand(index);
        }
      }
      if (reserve(op, input).wasInterrupted())
        return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (result.wasInterrupted())
    return failure();
  return used;
}

// Every participant arrives once and waits on the phase returned by *that*
// arrival. This remains correct across loops and different CFG paths without
// a per-static-site phase counter. Existing memory completion waits stay in place.
// Wave priority remains under kernel control throughout the rendezvous.
static void rewriteWithAbarrier(Operation *op, unsigned id) {
  TritonLLVMIRRewriter b(op->getLoc(), op);
  Value barrier = b.i32_val(id);
  Value phase = b.create<ROCDL::HCUAbarrierArriveOp>(barrier, 1).getResult();
  // Let the backend expand the wait after code sinking. An early polling
  // loop can sink MMACs past the wait and extend operand live ranges.
  b.create<ROCDL::HCUAbarrierTryWaitOp>(barrier, phase);
  op->erase();
}

// Allocate, initialize and invalidate the ABs added by partition lowering.
static LogicalResult initDeinitAbarriers(
    LLVM::LLVMFuncOp func, Block *entry, Value wid, unsigned firstPartStart,
    ArrayRef<LLVM::ReturnOp> partition0Returns,
    ArrayRef<PartitionBarrierGroup> groups) {
  auto used = collectUserAbarriers(func);
  if (failed(used))
    return failure();
  // Fall back cleanly if not all groups fit: never mix CTA and
  // partition-local synchronization for the same kernel.
  if (groups.size() > used->size() - used->count()) {
    for (const auto &group : groups)
      for (Operation *barrier : group.barriers)
        barrier->removeAttr(triton::HCU::kPartitionBarrierAttrName);
    return success();
  }

  SmallVector<unsigned> abarrierIds;
  for (size_t i = 0; i < groups.size(); ++i) {
    int id = used->find_first_unset();
    used->set(id);
    abarrierIds.push_back(id);
  }
  for (auto [group, id] : llvm::zip(groups, abarrierIds))
    for (Operation *barrier : group.barriers)
      rewriteWithAbarrier(barrier, id);

  TritonLLVMIRRewriter b(wid.getLoc(), wid.getContext());
  // Initialize on the same elected wave as the user preamble. Keep any leading
  // HCUSetVgprSizeOp in `entry` so partition 0 retains a unique WDRA dispatch
  // target containing its register-setting op. The existing partition-entry CTA
  // barrier publishes these initializations.
  auto splitIt = entry->begin();
  for (Operation &op : *entry) {
    if (isa<ROCDL::HCUSetVgprSizeOp>(op)) {
      splitIt = std::next(op.getIterator());
      break;
    }
  }
  Block *after = entry->splitBlock(splitIt);
  Block *initialize = b.createBlock(after);
  b.setInsertionPointToEnd(entry);
  b.create<LLVM::CondBrOp>(b.icmp_eq(wid, b.i32_val(firstPartStart)),
                          initialize, after);
  b.setInsertionPointToEnd(initialize);
  for (auto [group, id] : llvm::zip(groups, abarrierIds))
    b.create<ROCDL::HCUAbarrierInitOp>(id, group.numWarps);
  b.create<LLVM::BrOp>(after);

  // Every return already has the kReturnBarrierIdx CTA join before it.
  // Only partition 0 contains the elected wave `firstPartStart`; keep other
  // partitions' epilogues and returns independent to preserve WDRA branch
  // isolation and avoid extending `wid` live ranges into MMA partitions.
  if (!partition0Returns.empty()) {
    auto insertPt =
        std::next(partition0Returns.back()->getBlock()->getIterator());
    Block *finish = b.createBlock(&func.getBody(), insertPt);
    Block *invalidate =
        b.createBlock(&func.getBody(), std::next(finish->getIterator()));
    Block *done =
        b.createBlock(&func.getBody(), std::next(invalidate->getIterator()));
    for (LLVM::ReturnOp ret : partition0Returns) {
      b.setInsertionPoint(ret);
      b.create<LLVM::BrOp>(finish);
      ret.erase();
    }
    b.setInsertionPointToEnd(finish);
    b.create<LLVM::CondBrOp>(b.icmp_eq(wid, b.i32_val(firstPartStart)),
                            invalidate, done);
    b.setInsertionPointToEnd(invalidate);
    for (unsigned id : abarrierIds)
      b.create<ROCDL::HCUAbarrierInvOp>(id);
    b.create<LLVM::BrOp>(done);
    b.setInsertionPointToEnd(done);
    b.create<LLVM::ReturnOp>(ValueRange{});
  }

  return success();
}

static void rewritePartitionRegions(WarpSpecializeOp ws, SmallVector<Block *> &sinkBlocks,
                                    const AMD::TargetInfo &targetInfo,
                                    const triton::HCU::WaspTopology &topo,
                                    bool disableEbarrier) {
  TritonLLVMIRRewriter b(ws.getLoc(), ws.getContext());

  // Generic Gluon partitions may not use abarriers. Only join the teardown
  // barrier when a Consumer actually invalidates one; otherwise Loads hang.
  bool hasAbarrierInv = false;
  for (auto [idx, partition] : llvm::enumerate(ws.getPartitionRegions()))
    if (topo.isMmaPartition(idx))
      partition->walk([&](ROCDL::HCUAbarrierInvOp) { hasAbarrierInv = true; });

  for (auto [idx, partition] : llvm::enumerate(ws.getPartitionRegions())) {
    Block *sinkBlock = sinkBlocks[idx];
    // Load the explicit captures from shared memory and replace the block args
    // if there are any.
    b.setInsertionPointToStart(&partition->front());
    createBarrier(b, kSwitchLoopBarrierIdx, /*numWarps=*/std::nullopt,
                  disableEbarrier);

    if (partition->getNumArguments()) {
      auto captureType = LLVM::LLVMStructType::getLiteral(
          b.getContext(), llvm::to_vector(partition->getArgumentTypes()),
          /*isPacked=*/true);
      Value capturePtr =
          LLVM::getSharedMemoryBase(b.getLoc(), b, targetInfo, ws);
      LLVM::LLVMPointerType ptrTy = ptr_ty(b.getContext(), 3);
      for (auto [i, arg] :
           llvm::zip(llvm::seq<int32_t>(partition->getNumArguments()),
                     partition->getArguments())) {
        Value ptr =
            b.gep(ptrTy, captureType, capturePtr, ArrayRef<LLVM::GEPArg>{0, i});
        // Each thread in the warp group needs a copy of the value.
        Value value = b.load(arg.getType(), ptr, /*align=*/1);
        arg.replaceAllUsesWith(value);
      }
      partition->front().eraseArguments([](auto) { return true; });
    }

    // The shared memory is only live for the entry into the region, so put
    // another barrier here. ID 1 is reserved for consumer pingpong instead.

    // For MMA partitions, insert an ebarrier with id kAbarrierInvBarrierIdx
    // before the earliest HCUAbarrierInvOp.
    if (topo.isMmaPartition(idx)) {
      ROCDL::HCUAbarrierInvOp earliestInvOp = nullptr;
      partition->walk<mlir::WalkOrder::PreOrder>(
          [&](ROCDL::HCUAbarrierInvOp op) {
            earliestInvOp = op;
            return WalkResult::interrupt();
          });
      if (earliestInvOp) {
        TritonLLVMIRRewriter invBuilder(earliestInvOp.getLoc(), earliestInvOp);
        createBarrier(invBuilder, kAbarrierInvBarrierIdx,
                      /*numWarps=*/std::nullopt, disableEbarrier);
      }
    }

    // Rewrite all warp returns.
    Block *sink = sinkBlock;
    bool isLoadPartition = topo.isLoadPartition(idx);
    partition->walk([&, sink, isLoadPartition](WarpReturnOp op) {
      TritonLLVMIRRewriter b(op.getLoc(), op);
      if (sink != nullptr) {
        if (isLoadPartition && hasAbarrierInv)
          createBarrier(b, kAbarrierInvBarrierIdx,
                        /*numWarps=*/std::nullopt, disableEbarrier);
        createBarrier(b, kReturnBarrierIdx, /*numWarps=*/std::nullopt,
                      disableEbarrier);
        b.replaceOpWithNewOp<LLVM::ReturnOp>(op, ValueRange{});
      } else {
        if (isLoadPartition && hasAbarrierInv)
          createBarrier(b, kAbarrierInvBarrierIdx,
                        /*numWarps=*/std::nullopt, disableEbarrier);
        createBarrier(b, kReturnBarrierIdx, /*numWarps=*/std::nullopt,
                      disableEbarrier);
        b.replaceOpWithNewOp<LLVM::ReturnOp>(op, ValueRange{});
      }
      });
    }
  }

  // LLVM's LICM will be tempted to hoist code out of the switch loop generated by
  // the `ttg.warp_specialize` lowering. However, neither NVPTX or `ptxas` will
  // rematerialize this code back in to the partition regions, resulting in long
  // liveranges for an arbitrary number of registers.
  //
  // Due to reduced warp group registers, these live values can induce spilling
  // in the partition regions. Prevent this by disabling LICM on the switch loop.
  static void disableLICM(LLVM::BrOp latchBr) {
    Builder b(latchBr.getContext());
    MLIRContext *ctx = b.getContext();
    auto licmMD = LLVM::LoopLICMAttr::get(ctx, b.getBoolAttr(true), {});
    auto loopMD =
        LLVM::LoopAnnotationAttr::get(b.getContext(), {}, {}, {}, {}, {}, licmMD,
                                      {}, {}, {}, {}, {}, {}, {}, {}, {});
    latchBr.setLoopAnnotationAttr(loopMD);
  }

static LogicalResult lowerWarpSpecialize(LLVM::LLVMFuncOp func,
                                         const AMD::TargetInfo &targetInfo,
                                         bool wdraEnabled,
                                         bool disableEbarrier) {
  SmallVector<WarpSpecializeOp> wsOps;
  func.walk([&](WarpSpecializeOp op) { wsOps.push_back(op); });
  // Nothing to do. This kernel is not warp specialized.
  if (wsOps.empty())
    return success();

  // Consume the realized partition layout, independent of Module requests.
  auto topology = triton::HCU::WaspTopology::get(
      wsOps.front().getPartitionNumWarpsAttr());
  if (!topology)
    return func.emitError("invalid HCU WASP partitionNumWarps");
  const triton::HCU::WaspTopology &topo = *topology;
  for (WarpSpecializeOp op : wsOps) {
    // One dispatch header is shared by all specializations in this function.
    if (op.getPartitionNumWarps() != topo.getPartitionWarps())
      return op.emitError("HCU WASP requires identical partitionNumWarps "
                          "across specializations in a function");
    if (op.getNumResults() ||
        !llvm::hasSingleElement(op.getDefaultRegion().front()) ||
        !isa<WarpYieldOp>(op.getDefaultRegion().front().front()))
      return func.emitError("HCU WASP requires an empty default region; "
                            "put all work in explicit partitions");
  }
  if (wdraEnabled && llvm::any_of(topo.getPartitionWarps(),
                                 [](int n) { return n != 4; }))
    return func.emitError("HCU WDRA requires 4 waves per partition");

  SmallVector<ROCDL::HCUAbarrierInitOp> preambleInits;
  func.walk([&](ROCDL::HCUAbarrierInitOp init) {
    if (!init->getParentOfType<WarpSpecializeOp>())
      preambleInits.push_back(init);
  });
  SmallVector<Operation *> preambleOps(preambleInits.begin(), preambleInits.end());
  if (disableEbarrier && !preambleInits.empty()) {
    auto ws = wsOps.front();
    if (wsOps.size() != 1 || ws->getBlock() != &func.getBody().front() ||
        llvm::any_of(preambleInits, [&](auto init) {
          return init->getBlock() != ws->getBlock() ||
                 !init->isBeforeInBlock(ws.getOperation());
        }))
      return func.emitError("TRITON_DISABLE_EBARRIER=1 requires a straight-line "
                            "initialization preamble before one warp specialization");

    // Only initial credits may be delegated: no tracked memory operations,
    // observable arrive results, or barrier uses before the CTA entry join.
    preambleOps.clear();
    DenseMap<int64_t, ROCDL::HCUAbarrierInitOp> initializers;
    unsigned producerWarps = ws.getPartitionNumWarps()[0];
    for (Operation &op : *ws->getBlock()) {
      if (&op == ws.getOperation())
        break;
      if (isa<ROCDL::HCUAbarrierInitOp, ROCDL::HCUAbarrierArriveOp>(op)) {
        APInt id;
        if (!matchPattern(op.getOperand(0), m_ConstantInt(&id)) ||
            id.isNegative() || id.getZExtValue() >= 16)
          return op.emitError("TRITON_DISABLE_EBARRIER=1 requires constant "
                              "initialization barrier IDs in [0, 16)");
        int64_t slot = id.getZExtValue();
        if (auto init = dyn_cast<ROCDL::HCUAbarrierInitOp>(op)) {
          if (!initializers.try_emplace(slot, init).second || init.getCnt() <= 0)
            return op.emitError("initialization requires distinct barrier IDs "
                                "and positive arrival counts");
        } else {
          auto arrive = cast<ROCDL::HCUAbarrierArriveOp>(op);
          auto initializer = initializers.find(slot);
          int64_t count = arrive.getCntAttr().getInt();
          int64_t total = (count ? count : 1) * producerWarps;
          // Standard EMPTY pre-arrival completes exactly one initial phase.
          // Let the initializing wave contribute the existing init count.
          if (initializer == initializers.end() || !initializer->second ||
              count < 0 || !arrive.getResult().use_empty() ||
              total != initializer->second.getCnt())
            return op.emitError("TRITON_DISABLE_EBARRIER=1 requires one complete "
                                "initial arrival with unused arrive results");
          arrive->setAttr("cnt", initializer->second.getCntAttr());
          initializer->second = {};
        }
        preambleOps.push_back(&op);
        continue;
      }
      if (!isPure(&op) && !isa<LLVM::AssumeOp>(op))
        return op.emitError("TRITON_DISABLE_EBARRIER=1 cannot delegate "
                            "initialization across memory operations or other "
                            "side effects before the CTA entry join");
    }
  }

  // wdra requires all warpgroups to synchronize at the end of the kernel.
  func.walk([&](LLVM::ReturnOp op) {
    TritonLLVMIRRewriter b(op.getLoc(), op);
    createBarrier(b, kReturnBarrierIdx, /*numWarps=*/std::nullopt,
                  disableEbarrier);
  });

  // Before lowering away `ttg.warp_specialize`, lower warp group barriers.
  auto module = cast<ModuleOp>(func->getParentOp());
  unsigned threadsPerWarp = TritonGPUDialect::getThreadsPerWarp(module);

  // Default-region / preamble barriers are executed only by partition0 warps
  // (Load-first: the Load group). Sizing them with MMA warps deadlocks WASP
  // when load_warps != mma_warps.
  unsigned defaultNumWarps = topo.getPartitionWarps(0);

  SmallVector<int32_t> partitionRegs;
  if (wdraEnabled) {
    auto regs = module->getAttrOfType<DenseI32ArrayAttr>("hcu.wasp_partition_regs");
    if (!regs)
      return func.emitError("WDRA requires hcu.wasp_partition_regs");
    partitionRegs.assign(regs.asArrayRef().begin(), regs.asArrayRef().end());
    if (partitionRegs.size() != wsOps.front().getPartitionNumWarps().size())
      return func.emitError("WASP partition register count does not match topology");
    // Validate WDRA quotas for the direct pass entry as well as Python callers.
    constexpr unsigned granularity = 4, minRegs = 4, maxRegs = 256;
    auto arch = getAMDArch(module);
    if (!arch)
      return func.emitError("WDRA requires a hip target in ttg.target");
    unsigned vgprSize = triton::HCU::getVgprSize(*arch);
    unsigned sum = 0;
    for (int n : partitionRegs) {
      if (n < minRegs || n > maxRegs ||
          n % granularity)
        return func.emitError("invalid WASP partition VGPR quota");
      sum += n;
    }
    if (sum > vgprSize ||
        sum % (granularity * partitionRegs.size()))
      return func.emitError("WASP quotas exceed SIMD capacity or violate alignment");
  }

  auto partitionBarriers =
      collectPartitionBarriers(wsOps, topo.getTotalConsumerWarps());
  if (failed(rewriteWarpGroupBarriers(func, partitionBarriers, defaultNumWarps,
                                      disableEbarrier)))
    return failure();

  // Attempt to elide captures of trivial computations by hoisting them into the
  // header or rematerializing them into each partition.
  elideTrivialCaptures(func, wsOps);

  MLIRContext *ctx = func.getContext();
  TritonLLVMIRRewriter b(func.getLoc(), ctx);
  Builder rewriter(ctx);
  LLVM::LLVMPointerType ptrTy = ptr_ty(b.getContext(), 3);

  // Generate the function header.
  Block *entry = &func.getBody().front();
  SmallVector<Location> argLocs = llvm::to_vector(llvm::map_range(
      func.getArguments(), [](BlockArgument arg) { return arg.getLoc(); }));
  Block *header = b.createBlock(entry, func.getArgumentTypes(), argLocs);

  // The default partition is executed by partition0 — Load-first layout, so
  // allocate load VGPRs for the first partition when WDRA is enabled.
  b.setInsertionPointToStart(entry);
  if (wdraEnabled)
    b.create<ROCDL::HCUSetVgprSizeOp>(partitionRegs[0]);

  // Forward arguments from the header into the old entry block.
  for (auto [arg, oldArg] :
       llvm::zip(header->getArguments(), entry->getArguments()))
    oldArg.replaceAllUsesWith(arg);
  entry->eraseArguments([](auto) { return true; });

  // This is the default destination for the switch op.
  // Does nothing except arriving all the barriers and then return.
  Region::BlockListType &funcBlocks = func.getBody().getBlocks();
  Block *defaultBlock = new Block;
  auto firstWsOp = wsOps.front();
  Block *firstWsOpBlock = firstWsOp.getOperation()->getBlock();
  funcBlocks.insert(firstWsOpBlock->getIterator(), defaultBlock);
  b.setInsertionPointToStart(defaultBlock);
  createBarrier(b, kSwitchLoopBarrierIdx, /*numWarps=*/std::nullopt,
                disableEbarrier);
  createBarrier(b, kPartitionEndBarrierIdx, /*numWarps=*/std::nullopt,
                disableEbarrier);
  createBarrier(b, kReturnBarrierIdx, /*numWarps=*/std::nullopt,
                disableEbarrier);
  b.create<LLVM::ReturnOp>(ValueRange());

  // Create the switch op in the first block.
  b.setInsertionPointToStart(header);
  // Declare per-branch VGPR sizes once at kernel entry for WDRA. The backend
  // HCUInsertWDRAInit pass consumes this: on HW it emits the s_trap 0xff wdra
  // prologue with s_set_vgpr_size per branch; on the model (PMD) it lowers to a
  // comment and VGPR allocation is resolved from HSACO metadata.
  //
  // Ordered by ascending wave id (see ROCDL_HCUWdraInitOp):
  //   TwoPTwoC Load-first: [Load0, Load1, MMA0, MMA1]
  if (wdraEnabled) {
    SmallVector<int32_t> initRegs(partitionRegs);
    initRegs.resize(4, 0);
    b.create<ROCDL::HCUWdraInitOp>(initRegs[0], initRegs[1],
                                 initRegs[2], initRegs[3]);
  }
  Value wid = b.create<ROCDL::HCUGetWaveIdOp>();

  // The same elected wave performs init and the full initial arrival in
  // program order. Native mode publishes both at the existing CTA entry join;
  // legacy mode keeps its producer joins and per-wave credit contributions.
  for (Operation *op : preambleOps) {
    Block *before = op->getBlock();
    Block *after = before->splitBlock(op->getIterator());
    Block *initialize = b.createBlock(after);
    b.setInsertionPointToEnd(before);
    Value elected = b.icmp_eq(
        wid, b.i32_val((*firstWsOp.getWarpGroupStartIds())[0]));
    b.create<LLVM::CondBrOp>(elected, initialize, after);
    op->moveBefore(initialize, initialize->end());
    b.setInsertionPointToEnd(initialize);
    b.create<LLVM::BrOp>(after);
    b.setInsertionPointToStart(after);
    if (!disableEbarrier)
      createBarrier(b, kDefaultWarpGroupBarrierIdx, defaultNumWarps,
                    disableEbarrier);
  }

  b.setInsertionPointToEnd(header);

  // First partition (Load) warps land on the entry block.
  unsigned firstPartWarps = firstWsOp.getPartitionNumWarps()[0];
  unsigned firstPartStart = (*firstWsOp.getWarpGroupStartIds())[0];
  SmallVector<Block *> mmaPartitionVgprSettingBlocks;
  SmallVector<Block *> loadPartitionVgprSettingBlocks;
  SmallVector<Block *> switchBlocks(firstPartWarps, entry);

  auto caseValues = llvm::to_vector(llvm::map_range(
      llvm::seq<int8_t>(firstPartWarps),
      [firstPartStart](int8_t i) { return APInt(8, firstPartStart + i); }));

  // Set the rest target blocks for the switch op.
  {
    TritonLLVMIRRewriter b(firstWsOp.getLoc(), firstWsOp);
    // Counter to generate unique block identifiers to prevent block merging
    unsigned blockCounter = 0;
    for (auto [idx, tuple] : llvm::enumerate(llvm::zip(
      *firstWsOp.getWarpGroupStartIds(), firstWsOp.getPartitionNumWarps(), firstWsOp.getPartitionRegions()))) {
      auto [startId, numWarps, partition] = tuple;
      // idx 0: first Load partition, already reached via entry block; skip.
      if (idx == 0)
        continue;
      Block *vgprSettingBlock = nullptr;
      if (wdraEnabled) {
        vgprSettingBlock = b.createBlock(entry);
        b.setInsertionPointToStart(vgprSettingBlock);
        int numRegs = partitionRegs[idx];
        auto vgprOp = b.create<ROCDL::HCUSetVgprSizeOp>(numRegs);
        vgprOp->setAttr("block_id", b.getI32IntegerAttr(blockCounter));
        auto brOp = b.create<LLVM::BrOp>(&partition->front());
        brOp->setAttr("block_id", b.getI32IntegerAttr(blockCounter));
        blockCounter++;
        if (topo.isLoadPartition(idx))
          loadPartitionVgprSettingBlocks.push_back(vgprSettingBlock);
        else
          mmaPartitionVgprSettingBlocks.push_back(vgprSettingBlock);
      }
      for (auto i : llvm::seq(numWarps)) {
        Block *targetBlock = wdraEnabled ? vgprSettingBlock : &partition->front();
        caseValues.push_back(APInt(8, startId + i));
        switchBlocks.push_back(targetBlock);
      }
    }
  }

  b.create<LLVM::SwitchOp>(wid, defaultBlock, ValueRange(), caseValues, switchBlocks,
                           SmallVector<ValueRange>(switchBlocks.size()));

  for (auto [idx, ws] : llvm::enumerate(wsOps)) {
    bool isFirst = (idx == 0);
    bool isLast = (idx == wsOps.size() - 1);

    Block *before = ws->getBlock();
    Block *after = b.splitBlock(before, ws->getIterator());
    TritonLLVMIRRewriter b(ws.getLoc(), OpBuilder::atBlockEnd(before));

    // Store the captures if there are any.
    if (ws.getNumOperands()) {
      auto captureType = LLVM::LLVMStructType::getLiteral(
          b.getContext(), llvm::to_vector(ws.getOperandTypes()),
          /*isPacked=*/true);
      Value capturePtr =
          LLVM::getSharedMemoryBase(b.getLoc(), b, targetInfo, ws);
      for (auto [i, arg] : llvm::zip(llvm::seq<int32_t>(ws.getNumOperands()),
                                     ws.getOperands())) {
        Value ptr =
            b.gep(ptrTy, captureType, capturePtr, ArrayRef<LLVM::GEPArg>{0, i});
        b.store(arg, ptr, /*align=*/1);
      }
    }

    b.create<LLVM::BrOp>(&ws.getPartitionRegions()[0]->front());

    ws.getDefaultRegion().walk([&, ws = ws](WarpYieldOp op) mutable {
      TritonLLVMIRRewriter b(op.getLoc(), op);
      createBarrier(b, kPartitionEndBarrierIdx, /*numWarps=*/std::nullopt,
                    disableEbarrier);
      b.replaceOpWithNewOp<LLVM::BrOp>(op, op.getOperands(), after);
    });
    after->getParent()->getBlocks().splice(after->getIterator(),
                                           ws.getDefaultRegion().getBlocks());

    // Replace the results.
    auto outputs = after->addArguments(
        ws.getResultTypes(),
        SmallVector<Location>(ws.getNumResults(), ws.getLoc()));
    ws.replaceAllUsesWith(outputs);

    // Rewrite the partition regions
    SmallVector<Block *> sinkBlocks(ws.getPartitionRegions().size(), nullptr);
    rewritePartitionRegions(ws, sinkBlocks, targetInfo, topo, disableEbarrier);
  }

  // Reorder basic blocks so that blocks belonging to different branches
  // (partitions) stay grouped together without interleaving, and tag MMA
  // partitions with distinct attributes on their epilogue blocks so that later
  // optimization passes do not merge them.
  //
  // Layout follows Load-first partition index / wave-id order:
  //   WASP / unsplit: Load, MMA
  //   OnePTwoC: Load, MMA_main, MMA_tail
  //   TwoPTwoC: Load_main, Load_tail, MMA_main, MMA_tail
  auto partitionNumWarps = firstWsOp.getPartitionNumWarps();
  unsigned numPartitions = partitionNumWarps.size();

  auto tagMmaPartitionBlocks = [&](Region *region, unsigned partitionId) {
    // Insert a tiny partition-specific inline asm marker in the epilogue blocks
    // (right before returns). This makes the epilogues of different MMA
    // partitions structurally different so that the backend won't merge them,
    // while having no semantic effect.
    for (Block &b : region->getBlocks()) {
      for (Operation &op : b) {
        if (auto ret = dyn_cast<LLVM::ReturnOp>(&op)) {
          OpBuilder markerBuilder(ret);
          auto *ctx = markerBuilder.getContext();
          std::string asmStr = "; mma_epilogue_partition_" + std::to_string(partitionId);
          auto asmDialect = LLVM::AsmDialectAttr::get(ctx, LLVM::AsmDialect::AD_ATT);
          markerBuilder.create<LLVM::InlineAsmOp>(
              ret.getLoc(),
              TypeRange(),          // no results
              ValueRange(),         // no operands
              asmStr,               // asm string
              "",                   // constraints
              /*hasSideEffects=*/true,
              /*isAlignStack=*/false,
              LLVM::TailCallKind::None,
              asmDialect,
              ArrayAttr::get(ctx, {}));
          // Only need one marker per epilogue block.
          break;
        }
      }
    }
  };

  unsigned mmaVgprIdx = 0;
  unsigned loadVgprIdx = 0;
  SmallVector<LLVM::ReturnOp> partition0Returns;
  for (unsigned p = 0; p < numPartitions; ++p) {
    bool isLoad = topo.isLoadPartition(p);
    if (wdraEnabled && p != 0) {
      Block *vgprBlock = nullptr;
      if (isLoad) {
        assert(loadVgprIdx < loadPartitionVgprSettingBlocks.size());
        vgprBlock = loadPartitionVgprSettingBlocks[loadVgprIdx++];
      } else {
        assert(mmaVgprIdx < mmaPartitionVgprSettingBlocks.size());
        vgprBlock = mmaPartitionVgprSettingBlocks[mmaVgprIdx++];
      }
      vgprBlock->getParent()->getBlocks().remove(vgprBlock);
      funcBlocks.insert(funcBlocks.end(), vgprBlock);
    }

    for (auto ws : wsOps) {
      if (p >= ws.getPartitionRegions().size())
        continue;
      auto region = ws.getPartitionRegions()[p];
      if (!isLoad)
        tagMmaPartitionBlocks(region, /*partitionId=*/p);
      if (p == 0) {
        region->walk([&](LLVM::ReturnOp ret) {
          partition0Returns.push_back(ret);
        });
      }
      funcBlocks.splice(funcBlocks.end(), region->getBlocks());
    }
  }

  for (auto ws : wsOps) {
    ws.erase();
  }

  if (disableEbarrier && !partitionBarriers.empty() &&
      failed(initDeinitAbarriers(func, entry, wid, firstPartStart,
                                 partition0Returns, partitionBarriers)))
    return failure();

  return success();
}

//===----------------------------------------------------------------------===//
// Pass Definition
//===----------------------------------------------------------------------===//

namespace {
struct HCUConvertWarpSpecializeToLLVM
    : public mlir::triton::impl::HCUConvertWarpSpecializeToLLVMBase<
          HCUConvertWarpSpecializeToLLVM> {
  explicit HCUConvertWarpSpecializeToLLVM(StringRef targetArch, bool wdraEnabled,
                                          bool disableEbarrier) {

    this->arch = targetArch.str();
    this->wdraEnabled = wdraEnabled;
    this->disableEbarrier = disableEbarrier;
  }

  void runOnOperation() override {
    ModuleOp mod = getOperation();

    AMD::TargetInfo targetInfo(this->arch.getValue());
    if (targetInfo.getGPUKind() != llvm::AMDGPU::GK_GFX946 &&
        targetInfo.getGPUKind() != llvm::AMDGPU::GK_GFX948) {
      mod.emitError("wasp unsupported target: '") << this->arch.getValue() << "'";
      return signalPassFailure();
    }

    // Convert types and cleanup unrealized conversions.
    mlir::LowerToLLVMOptions option(&getContext());
    option.overrideIndexBitwidth(32);
    TritonGPUToLLVMTypeConverter typeConverter(&getContext(), option, targetInfo);
    mod.walk([&](Operation *op) {
      if (isa<WarpSpecializeOp, WarpSpecializePartitionsOp, WarpYieldOp>(op))
        convertOpTypes(op, typeConverter);
    });
    RewritePatternSet patterns(&getContext());
    UnrealizedConversionCastOp::getCanonicalizationPatterns(patterns, &getContext());
    if (failed(applyPatternsGreedily(mod, std::move(patterns))))
      return signalPassFailure();

    SmallVector<LLVM::LLVMFuncOp> kernels;
    for (auto func : mod.getOps<LLVM::LLVMFuncOp>()) {
      if (func.isPublic())
        kernels.push_back(func);
    }

    for (LLVM::LLVMFuncOp kernel : kernels)
      if (failed(lowerWarpSpecialize(kernel, targetInfo, this->wdraEnabled,
                                     this->disableEbarrier)))
        return signalPassFailure();

    // Convert GPU dialect to ROCDL dialect
    FailureOr<mlir::amdgpu::Chipset> maybeChipset = mlir::amdgpu::Chipset::parse(this->arch.getValue());
    if (failed(maybeChipset)) {
      emitError(UnknownLoc::get(&getContext()),
                "Invalid AMDGPU chipset name: " + this->arch.getValue());
      return signalPassFailure();
    }

    // Create conversion target for GPU to ROCDL conversion
    ConversionTarget gpuTarget(getContext());
    gpuTarget.addLegalDialect<LLVM::LLVMDialect>();
    gpuTarget.addLegalDialect<ROCDL::ROCDLDialect>();
    gpuTarget.addIllegalDialect<mlir::gpu::GPUDialect>();

    // Create patterns for GPU to ROCDL conversion
    RewritePatternSet gpuPatterns(&getContext());
    mlir::populateGpuToROCDLConversionPatterns(
        typeConverter, gpuPatterns, mlir::gpu::amd::HIP, *maybeChipset);

    // Apply GPU to ROCDL conversion
    if (failed(applyPartialConversion(mod, gpuTarget, std::move(gpuPatterns)))) {
      return signalPassFailure();
    }

    // Elide canceling casts: unrealized_conversion_cast (A -> B) followed by
    // arith.index_cast (B -> A) can be removed.
    SmallVector<std::pair<UnrealizedConversionCastOp, arith::IndexCastOp>> cancelingPairs;
    mod.walk([&](UnrealizedConversionCastOp unrealizedCast) {
      if (unrealizedCast.getNumOperands() != 1 || unrealizedCast.getNumResults() != 1)
        return;
      Value original = unrealizedCast.getOperand(0);
      Value mid = unrealizedCast.getResult(0);
      if (!mid.hasOneUse())
        return;
      Operation *user = *mid.getUsers().begin();
      auto indexCast = dyn_cast<arith::IndexCastOp>(user);
      if (!indexCast)
        return;
      // Check types form A->B then B->A
      if (indexCast.getType() != original.getType())
        return;
      if (indexCast.getIn().getType() != mid.getType())
        return;
      cancelingPairs.emplace_back(unrealizedCast, indexCast);
    });
    for (auto [unrealizedCast, indexCast] : cancelingPairs) {
      Value original = unrealizedCast.getOperand(0);
      indexCast.getResult().replaceAllUsesWith(original);
      indexCast.erase();
      unrealizedCast.erase();
    }
  }
};
} // namespace

//===----------------------------------------------------------------------===//
// Factory Function
//===----------------------------------------------------------------------===//
namespace mlir::triton {

std::unique_ptr<OperationPass<ModuleOp>>
createHCUConvertWarpSpecializeToLLVM(StringRef targetArch, bool wdraEnabled,
                                   bool disableEbarrier) {
  return std::make_unique<HCUConvertWarpSpecializeToLLVM>(
      targetArch, wdraEnabled, disableEbarrier);
}

} // namespace mlir::triton
