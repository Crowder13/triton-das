// Modified by Hygon Information Technology Co., Ltd., 2026.
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Pass/Pass.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/OpInterfaces.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Partition.h"
#include "triton/Dialect/TritonGPU/Transforms/PartitionBuilder.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "triton/Dialect/TritonGPU/Transforms/AbarrierIdManager.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonGPU/Transforms/WarpSpecialization.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "TritonHCU/BufferLdsEncoding.h"
#include "TritonHCU/WaspSplitPlan.h"

using namespace mlir;
using namespace triton;
using namespace triton::gpu;
namespace ttng = triton::nvidia_gpu;
namespace tta = triton::amdgpu;
namespace hcu = triton::HCU;

//===----------------------------------------------------------------------===//
// getPartitionScheme
//===----------------------------------------------------------------------===//

namespace {
struct PipelinedLoad {
  PipelinedLoad(Operation *loadOp);

  TypedValue<RankedTensorType> getResult() const {
    return cast<TypedValue<RankedTensorType>>(loadOp->getResult(0));
  }
  unsigned getLoadSizeInBytes() const {
    return type.getNumElements() * type.getElementTypeBitWidth() / 8;
  }
  LogicalResult determineLiveRange(Block &container, DominanceInfo &domInfo,
                                   PostDominanceInfo &postDomInfo,
                                   WarpSchedule &schedule);

  Operation *loadOp;
  bool isMls = false;
  RankedTensorType type;
  SharedEncodingTrait sharedEnc;

  SmallVector<Operation *, 1> allocOps;
  SmallVector<Operation *, 1> liveBeforeOps;
  SmallVector<std::pair<Operation *, bool>, 0> liveUntilOps;
  SmallVector<Operation *, 1> asyncUsers;
};

PipelinedLoad::PipelinedLoad(Operation *loadOp) : loadOp(loadOp) {
  if (auto mls = dyn_cast<tta::MatrixLoadToLocalOp>(loadOp)) {
    isMls = true;
    auto memDesc = cast<MemDescType>(mls.getDest().getType());
    sharedEnc = cast<SharedEncodingTrait>(memDesc.getEncoding());
    if (auto alloc = mls.getDest().getDefiningOp<LocalAllocOp>())
      allocOps.push_back(alloc);
    for (Operation *allocOp : allocOps) {
      for (Operation *user : allocOp->getUsers()) {
        if (auto localLoad = dyn_cast<LocalLoadOp>(user)) {
          type = localLoad.getType();
          return;
        }
      }
    }
    auto ctx = loadOp->getContext();
    auto order = getOrder(memDesc);
    auto ctaLayout = getCGALayout(sharedEnc);
    SmallVector<unsigned> sizePerThread(order.size(), 1);
    SmallVector<unsigned> threadsPerWarp(order.size(), 1);
    SmallVector<unsigned> warpsPerCTA(order.size(), 1);
    if (!threadsPerWarp.empty())
      threadsPerWarp.back() = 1;
    type = RankedTensorType::get(
        memDesc.getShape(), memDesc.getElementType(),
        BlockedEncodingAttr::get(ctx, sizePerThread, threadsPerWarp,
                                 warpsPerCTA, order, ctaLayout));
    return;
  }

  type = cast<RankedTensorType>(loadOp->getResult(0).getType());
  sharedEnc = getSharedEncoding(loadOp);
}

struct PipelinedMMA {
  PipelinedMMA(DotOpInterface mmaOp) : mmaOp(mmaOp) {}

  DotOpInterface mmaOp;
};
} // namespace

static std::pair<SmallVector<PipelinedLoad>, SmallVector<PipelinedMMA>>
getPartitionScheme(scf::ForOp loop, const WarpSchedule &schedule) {
  SmallVector<PipelinedLoad> loads;
  SmallVector<PipelinedMMA> mmas;

  for (Operation &op : loop.getOps()) {
    if (isa<LoadOp>(op)) {
      auto &load = loads.emplace_back(&op);
      for (Operation *user : op.getUsers()) {
        if (schedule.getPartition(user) == schedule.getPartition(&op) &&
            isa<LocalAllocOp>(user))
          load.allocOps.push_back(user);
      }
      continue;
    }
    if (isa<tta::MatrixLoadToLocalOp>(op)) {
      auto &load = loads.emplace_back(&op);
      llvm::erase_if(load.allocOps, [&](Operation *alloc) {
        return schedule.getPartition(alloc) != schedule.getPartition(&op);
      });
    }
  }

  for (auto mmaOp : loop.getOps<DotOpInterface>()) {
    mmas.emplace_back(mmaOp);
  }

  return {std::move(loads), std::move(mmas)};
}

//===----------------------------------------------------------------------===//
// Utilities
//===----------------------------------------------------------------------===//

static std::pair<Value, Value> postIncrementModulo(ImplicitLocOpBuilder &b,
                                                   Value index, Value phase,
                                                   unsigned numStages) {
  auto intCst = [&](int value) -> Value {
    return arith::ConstantIntOp::create(b, b.getLoc(), value, 32).getResult();
  };
  Value nextIndex =
      arith::AddIOp::create(b, b.getLoc(), index, intCst(1)).getResult();
  Value nextPhase =
      arith::XOrIOp::create(b, b.getLoc(), phase, intCst(1)).getResult();

  Value rollover = arith::CmpIOp::create(
                       b, b.getLoc(), arith::CmpIPredicate::eq, nextIndex,
                       intCst(numStages))
                       .getResult();
  nextIndex = arith::SelectOp::create(b, b.getLoc(), rollover, intCst(0),
                                      nextIndex)
                  .getResult();
  nextPhase = arith::SelectOp::create(b, b.getLoc(), rollover, nextPhase, phase)
                  .getResult();

  return {nextIndex, nextPhase};
}

static std::pair<BlockArgument, BlockArgument>
addIndexAndPhase(PartitionBuilder &b, scf::ForOp &loop, unsigned numStages,
                 Value epilogue = {}) {
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPoint(loop);

  // Index and phase both start at 0.
  loop = addIterArgsToLoop(b, loop, {b.intCst(0), b.intCst(0)});
  auto newArgs = loop.getRegionIterArgs().take_back(2);
  BlockArgument index = newArgs[0];
  BlockArgument phase = newArgs[1];

  // Post-increment the index and phase.
  auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
  b.setInsertionPoint(yield);

  auto [nextIndex, nextPhase] = postIncrementModulo(b, index, phase, numStages);
  if (epilogue) {
    nextIndex = arith::SelectOp::create(b, b.getLoc(), epilogue, nextIndex, index);
    nextPhase = arith::SelectOp::create(b, b.getLoc(), epilogue, nextPhase, phase);
  }
  SmallVector<Value, 2> iterYield{nextIndex, nextPhase};
  yield->insertOperands(yield.getNumOperands(), iterYield);

  return {index, phase};
}

static Value getUserPrecondition(ImplicitLocOpBuilder &b, scf::ForOp loop,
                                 Operation *domOp) {
  // If the use is inside a loop besides the actual loop being pipelined, we
  // have to hoist the use up to that loop, otherwise the barriers will be
  // inserted in the loop.
  for (Operation *userLoop;
       loop != (userLoop = domOp->getParentOfType<LoopLikeOpInterface>());)
    domOp = userLoop;
  assert(loop->isProperAncestor(domOp));

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPoint(loop);
  Value trueVal = arith::ConstantOp::create(b, b.getLoc(), b.getBoolAttr(true));

  Value userPred = trueVal;
  Operation *parentOp = domOp;
  b.setInsertionPoint(loop.getBody()->findAncestorOpInBlock(*domOp));
  while (loop != (parentOp = parentOp->getParentOp())) {
    assert(!isa<LoopLikeOpInterface>(parentOp));
    auto ifOp = dyn_cast<scf::IfOp>(parentOp);
    if (!ifOp) {
      llvm::report_fatal_error(
          "FIXME: unsupported parent operation for MMA user");
    }
    Value cond = ifOp.getCondition();
    if (domOp->getParentRegion() == &ifOp.getElseRegion())
      cond = arith::XOrIOp::create(b, b.getLoc(), cond, trueVal);
    userPred = arith::AndIOp::create(b, b.getLoc(), userPred, cond);
  }

  return userPred;
}

static MemDescType getAsMutable(MemDescType type) {
  return MemDescType::get(type.getShape(), type.getElementType(),
                          type.getEncoding(), type.getMemorySpace(),
                          /*mutableMemory=*/true);
}

//===----------------------------------------------------------------------===//
// Load Pipelining
//===----------------------------------------------------------------------===//

// Find the last operation that consumes the in-memory result of a load. This
// only looks at the current loop iteration.
static LogicalResult
findSharedMemorySinkOps(Value value, SmallVectorImpl<Operation *> &sinkOps) {
  for (Operation *user : value.getUsers()) {
    if (isa<LocalLoadOp>(user)) {
      sinkOps.push_back(user);
    } else if (user->hasTrait<OpTrait::MemDescViewTrait>()) {
      if (failed(findSharedMemorySinkOps(user->getResult(0), sinkOps)))
        return failure();
    } else if (isa<tta::MatrixLoadToLocalOp>(user)) {
      continue;
    } else {
      return mlir::emitWarning(user->getLoc(),
                               "failed to warp specialize: cannot handle sink "
                               "of in-memory load operation");
    }
  }
  return success();
}

LogicalResult PipelinedLoad::determineLiveRange(Block &container,
                                                DominanceInfo &domInfo,
                                                PostDominanceInfo &postDomInfo,
                                                WarpSchedule &schedule) {
  // Find the liveBefore and liveUntil operations of the load.
  llvm::MapVector<Partition *, SmallVector<Operation *>> regSinks, shmemSinks;
  if (isMls) {
    for (Operation *allocOp : allocOps) {
      SmallVector<Operation *> sinkOps;
      if (failed(findSharedMemorySinkOps(allocOp->getResult(0), sinkOps)))
        return failure();
      for (Operation *sinkOp : sinkOps)
        shmemSinks[schedule.getPartition(sinkOp)].push_back(sinkOp);
    }
  } else {
    for (Operation *user : loadOp->getUsers()) {
      auto it = llvm::find(allocOps, user);
      if (it == allocOps.end()) {
        regSinks[schedule.getPartition(user)].push_back(user);
        continue;
      }
      SmallVector<Operation *> sinkOps;
      if (failed(findSharedMemorySinkOps((*it)->getResult(0), sinkOps)))
        return failure();
      for (Operation *sinkOp : sinkOps)
        shmemSinks[schedule.getPartition(sinkOp)].push_back(sinkOp);
    }
  }
  SetVector<Partition *> userPartitions;
  userPartitions.insert_range(llvm::make_first_range(regSinks));
  userPartitions.insert_range(llvm::make_first_range(shmemSinks));

  // The result must be live before all the sinks in each partition.
  for (Partition *userPartition : userPartitions) {
    SmallVector<Operation *> regSink = regSinks.lookup(userPartition);
    SmallVector<Operation *> shmemSink = shmemSinks.lookup(userPartition);

    auto sinks = llvm::to_vector(llvm::concat<Operation *>(regSink, shmemSink));
    Operation *liveBeforeOp = findNearestCommonDominator(sinks, domInfo);
    liveBeforeOp = container.findAncestorOpInBlock(*liveBeforeOp);
    liveBeforeOps.push_back(liveBeforeOp);

    SmallVector<Operation *> shmemTerminals;
    Operation *attrAnchor =
        !shmemSink.empty()
            ? shmemSink.front()
            : (!container.empty() ? &container.front() : nullptr);
    const bool delayEmptyArrive =
        attrAnchor ? hcu::getEmptyArriveAfterMmacAttr(attrAnchor,
                                                      /*defaultVal=*/true)
                   : true;
    for (Operation *sinkOp : shmemSink) {
      sinkOp = container.findAncestorOpInBlock(*sinkOp);
      if (delayEmptyArrive) {
        SmallVector<Operation *> consumers;
        if (auto localLoad = dyn_cast<LocalLoadOp>(sinkOp)) {
          for (Operation *user : localLoad.getResult().getUsers()) {
            if (Operation *ancestor = container.findAncestorOpInBlock(*user))
              consumers.push_back(ancestor);
          }
        }
        if (!consumers.empty()) {
          Operation *lastConsumer =
              findNearestCommonPostDominator(consumers, postDomInfo);
          shmemTerminals.push_back(lastConsumer ? lastConsumer : sinkOp);
          continue;
        }
      }
      shmemTerminals.push_back(sinkOp);
    }

    // Normalize the sink op to be one immediately under the loop. Then, the
    // memory must be live until after this operation.
    Operation *lastShmemSink =
        findNearestCommonPostDominator(shmemTerminals, postDomInfo);

    // The memory only needs to be live until before the first register user.
    Operation *liveUntilReg = findNearestCommonDominator(regSink, domInfo);
    if (liveUntilReg)
      liveUntilReg = container.findAncestorOpInBlock(*liveUntilReg);

    // The memory is live until before the first register user or after the last
    // shmem terminal, whichever is later.
    std::pair<Operation *, bool> liveUntilOp = {nullptr, false};
    if (lastShmemSink && liveUntilReg) {
      if (liveUntilReg->isBeforeInBlock(lastShmemSink)) {
        liveUntilOp = {lastShmemSink, true};
      } else {
        liveUntilOp = {liveUntilReg, false};
      }
    } else if (liveUntilReg) {
      liveUntilOp = {liveUntilReg, false};
    } else {
      liveUntilOp = {lastShmemSink, true};
    }
    liveUntilOps.push_back(liveUntilOp);
  }

  return success();
}

static void propagateMutability(Value value) {
  for (Operation *user : value.getUsers()) {
    if (user->hasTrait<OpTrait::MemDescViewTrait>()) {
      user->getResult(0).setType(
          getAsMutable(cast<MemDescType>(user->getResult(0).getType())));
      propagateMutability(user->getResult(0));
    }
  }
}

namespace {
static void maybeSetAsyncTaskId(Operation *op, unsigned pair,
                                unsigned numPairs) {
  if (numPairs <= 1)
    return;
  op->setAttr("async_task_id",
              DenseI32ArrayAttr::get(op->getContext(),
                                     {static_cast<int32_t>(pair)}));
}
} // namespace

namespace {

struct PipelinedLoadGroup {
  Location getLoc();
  void allocateAref(scf::ForOp &loop, int numStages,
                    SmallVector<int> &availableAbarrierIds,
                    const hcu::WaspTopology &topology);
  LogicalResult lowerLoads(WarpSchedule &schedule, DominanceInfo &domInfo,
                           PostDominanceInfo &postDomInfo);

  SmallVector<PipelinedLoad> loads;

  SmallVector<Value> loadBuffers;
  SmallVector<int, 8> emptyBarIds;
  SmallVector<int, 8> readyBarIds;
  unsigned numBarrierPairs = 1;
  unsigned numStagesStored = 0;
  BlockArgument index;
  BlockArgument phase;
};
} // namespace

Location PipelinedLoadGroup::getLoc() {
  SmallVector<Location> locs = llvm::map_to_vector(
      loads, [](PipelinedLoad &load) { return load.loadOp->getLoc(); });
  return FusedLoc::get(locs.front().getContext(), locs);
}

void PipelinedLoadGroup::allocateAref(scf::ForOp &loop, int numStages,
                                      SmallVector<int> &availableAbarrierIds,
                                      const hcu::WaspTopology &topology) {
  assert(loadBuffers.empty() && "already allocated");

  // Create buffers for each the loads.
  for (PipelinedLoad &load : loads) {
    Value buffer = createAlloc(loop, load.type, load.loadOp->getLoc(),
                               load.sharedEnc, numStages);
    if (Attribute config =
            load.loadOp->getAttr(hcu::kBufferLdsProducerConfigAttrName))
      buffer.getDefiningOp()->setAttr(hcu::kBufferLdsProducerConfigAttrName,
                                      config);
    loadBuffers.push_back(buffer);
  }

  // Determine how many distinct consumers of the result there are.
  int maxLiveUntil = 0;
  DenseSet<Operation *> distinctAsyncUsers;
  for (PipelinedLoad &load : loads) {
    distinctAsyncUsers.insert(load.asyncUsers.begin(), load.asyncUsers.end());
    int numLiveUntil =
        llvm::count_if(load.liveUntilOps, [](auto &p) { return !!p.first; });
    maxLiveUntil = std::max(maxLiveUntil, numLiveUntil);
  }
  //int arriveCount = distinctAsyncUsers.size() + maxLiveUntil;

  // Share the same set of barriers all loads in the group.
  PartitionBuilder b(getLoc(), loop);
  numBarrierPairs = std::max(1u, topology.numBarrierPairs());
  numStagesStored = numStages;
  int emptyInitCount =
      topology.producerSliced()
          ? topology.getPartitionWarps(topology.numLoadGroups())
          : topology.getTotalConsumerWarps();
  int readyInitCount = topology.producerSliced()
                           ? topology.getPartitionWarps(0)
                           : topology.getTotalLoadWarps();
  int initializingWarps = topology.getPartitionWarps(0);
  int preArrive = emptyInitCount / initializingWarps;
  for (unsigned pair = 0; pair < numBarrierPairs; ++pair) {
    for (auto i : llvm::seq(numStages)) {
      int barId = availableAbarrierIds[pair * numStages * 2 + i * 2];
      createAbarrier(loop, barId, emptyInitCount);
      emptyBarIds.push_back(barId);
      ROCDL::HCUAbarrierArriveOp::create(b, b.getLoc(), barId, preArrive);

      barId = availableAbarrierIds[pair * numStages * 2 + i * 2 + 1];
      createAbarrier(loop, barId, readyInitCount);
      readyBarIds.push_back(barId);
    }
  }
  
  std::tie(index, phase) = addIndexAndPhase(b, loop, numStages);
}

LogicalResult PipelinedLoadGroup::lowerLoads(WarpSchedule &schedule,
                                             DominanceInfo &domInfo,
                                             PostDominanceInfo &postDomInfo) {
  // Insert before the group of loads.
  auto firstLoad = llvm::min_element(loads, [&](auto &lhs, auto &rhs) {
    return domInfo.properlyDominates(lhs.loadOp, rhs.loadOp);
  });
  // 在所有 load 的 localAllocs 中找到最前面的一个 op。
  Operation *firstAllocOp = nullptr;
  for (auto &load : loads) {
    for (Operation *allocOp : load.allocOps) {
      if (!firstAllocOp ||
          domInfo.properlyDominates(allocOp, firstAllocOp)) {
        firstAllocOp = allocOp;
      }
    }
  }
  Partition &loadPartition = *schedule.getPartition(firstLoad->loadOp);
  PartitionBuilder b(getLoc(), firstLoad->loadOp);

  Operation *tryWaitInsertPt =
      firstAllocOp ? firstAllocOp : firstLoad->loadOp;
  b.setInsertionPoint(tryWaitInsertPt);

  // Producer acquire.
  StageCluster stageCluster = getStageCluster(firstLoad->loadOp);
  auto intCst = [&](int value) { return arith::ConstantIntOp::create(b, b.getLoc(), value, 32); };
  auto selectStageBarId = [&](ArrayRef<int> barIds) {
    Value selected = intCst(barIds.back());
    for (int stage = static_cast<int>(barIds.size()) - 2; stage >= 0;
         --stage) {
      Value isStage = arith::CmpIOp::create(
          b, b.getLoc(), arith::CmpIPredicate::eq, index, intCst(stage));
      selected = arith::SelectOp::create(b, b.getLoc(), isStage,
                                         intCst(barIds[stage]), selected);
    }
    return selected;
  };
  SmallVector<ROCDL::HCUAbarrierTryWaitOp> tryWaitOps;
  for (unsigned pair = 0; pair < numBarrierPairs; ++pair) {
    ArrayRef<int> pairEmpty(emptyBarIds.data() + pair * numStagesStored,
                            numStagesStored);
    if (pair == 0)
      b.setInsertionPoint(tryWaitInsertPt);
    else
      b.setInsertionPointAfter(tryWaitOps.back());
    Value curEmptyBarId = selectStageBarId(pairEmpty);
    auto tryWaitOp = b.createInto<ROCDL::HCUAbarrierTryWaitOp>(
        loadPartition, stageCluster, curEmptyBarId, phase);
    maybeSetAsyncTaskId(tryWaitOp, pair, numBarrierPairs);
    tryWaitOps.push_back(tryWaitOp);
  }
  Operation *lastProducerAcquire = tryWaitOps.back();

  if (llvm::any_of(loads, [](const PipelinedLoad &load) { return load.isMls; })) {
    for (unsigned pair = 0; pair < numBarrierPairs; ++pair) {
      ArrayRef<int> pairReady(readyBarIds.data() + pair * numStagesStored,
                              numStagesStored);
      b.setInsertionPointAfter(tryWaitOps[pair]);
      Value curReadyBarId = selectStageBarId(pairReady);
      auto seqOp = b.createInto<ROCDL::HCUAbarrierSeqOp>(
          loadPartition, stageCluster, curReadyBarId);
      maybeSetAsyncTaskId(seqOp, pair, numBarrierPairs);
    }
  }
  // Set up the consumer wait. We know the live before ops are the same for all
  // loads since that's how they were grouped.
  DenseMap<Partition *, SmallVector<Operation *>> arriveOps;
  for (auto [i, liveBeforeOp] : llvm::enumerate(firstLoad->liveBeforeOps)) {
    Partition &userPartition = *schedule.getPartition(liveBeforeOp);
    StageCluster userStageCluster = getStageCluster(liveBeforeOp);
    for (unsigned pair = 0; pair < numBarrierPairs; ++pair) {
      ArrayRef<int> pairReady(readyBarIds.data() + pair * numStagesStored,
                              numStagesStored);
      ArrayRef<int> pairEmpty(emptyBarIds.data() + pair * numStagesStored,
                              numStagesStored);
      b.setInsertionPoint(liveBeforeOp);
      Value curReadyBarId = selectStageBarId(pairReady);
      auto consumerWait = b.createInto<ROCDL::HCUAbarrierTryWaitOp>(
          userPartition, userStageCluster, curReadyBarId, phase);
      maybeSetAsyncTaskId(consumerWait, pair, numBarrierPairs);

      SmallVector<Operation *> liveUntilOps;
      for (PipelinedLoad &load : loads) {
        auto [liveUntilOp, after] = load.liveUntilOps[i];
        if (liveUntilOp)
          liveUntilOps.push_back(after ? liveUntilOp->getNextNode()
                                       : liveUntilOp);
      }
      if (!liveUntilOps.empty()) {
        Operation *liveUntilOp =
            findNearestCommonPostDominator(liveUntilOps, postDomInfo);
        b.setInsertionPoint(liveUntilOp);
        Value curEmptyBarId = selectStageBarId(pairEmpty);
        auto arriveOp = b.createInto<ROCDL::HCUAbarrierArriveOp>(
            userPartition, userStageCluster, curEmptyBarId, 1);
        maybeSetAsyncTaskId(arriveOp, pair, numBarrierPairs);
        arriveOps[schedule.getPartition(liveUntilOp)].push_back(arriveOp);
      }
    }
  }
  // 将 Load 的结果放到 loadBuffers 中
  SmallVector<Operation *> storeOps;
  for (auto [load, buffer] : llvm::zip(loads, loadBuffers)) {
    b.setInsertionPoint(load.loadOp);
    Value view = createSingleBufferView(b, buffer, index);
    if (Attribute config = buffer.getDefiningOp()->getAttr(
            hcu::kBufferLdsProducerConfigAttrName))
      view.getDefiningOp()->setAttr(hcu::kBufferLdsProducerConfigAttrName,
                                    config);
    if (load.isMls) {
      auto mlsOp = cast<tta::MatrixLoadToLocalOp>(load.loadOp);
      mlsOp.getDestMutable().assign(view);
      for (Operation *allocOp : load.allocOps) {
        replaceUsesAndPropagateType(b, allocOp, view);
        allocOp->erase();
      }
      SmallVector<Operation *> asyncOps;
      for (Operation *user : mlsOp->getUsers()) {
        auto commit = dyn_cast<AsyncCommitGroupOp>(user);
        if (!commit)
          continue;
        for (Operation *waitUser : commit->getUsers()) {
          if (auto wait = dyn_cast<AsyncWaitOp>(waitUser)) {
            wait.getResult().replaceAllUsesWith(commit.getResult());
            asyncOps.push_back(waitUser);
          }
        }
        commit.getResult().replaceAllUsesWith(mlsOp.getToken());
        asyncOps.push_back(commit);
      }
      for (Operation *op : asyncOps)
        op->erase();
      storeOps.push_back(mlsOp);
      continue;
    }
    b.setInsertionPointAfter(
        domInfo.properlyDominates(lastProducerAcquire, load.loadOp)
            ? load.loadOp
            : lastProducerAcquire);
    auto storeOp = b.createInto<LocalStoreOp>(loadPartition, stageCluster, load.getResult(), view);
    storeOps.push_back(storeOp);
    for (Operation *allocOp : load.allocOps) {
      replaceUsesAndPropagateType(b, allocOp, view);
      allocOp->erase();
    }
    // If there are remaining users, they must be in-register.
    llvm::MapVector<Partition *, SmallVector<OpOperand *>> regUses;
    for (OpOperand &use : load.loadOp->getUses()) {
      auto owner = use.getOwner();
      if (llvm::find(storeOps, use.getOwner()) != storeOps.end())
        continue;
      regUses[schedule.getPartition(use.getOwner())].push_back(&use);
    }
    for (auto &[partition, uses] : regUses) {
      auto users = llvm::to_vector(llvm::map_range(
          uses, [](OpOperand *use) { return use->getOwner(); }));
      llvm::append_range(users, arriveOps.lookup(partition));
      Operation *loadBeforeOp = findNearestCommonDominator(users, domInfo);
      b.setInsertionPoint(loadBeforeOp);
      StageCluster userStageCluster = getStageCluster(loadBeforeOp);
      Value loaded = b.createInto<LocalLoadOp>(*partition, userStageCluster,
                                               load.type, view);
      for (OpOperand *use : uses)
        use->set(loaded);
    }
  }
  // 标记 loadGroup 的结束
  auto loadAndStoreOps = llvm::to_vector(llvm::concat<Operation *>(storeOps, 
                                         map_range(loads, [](PipelinedLoad &load) { return load.loadOp; })));
  Operation *lastLoadAndStore = findNearestCommonPostDominator(loadAndStoreOps, postDomInfo);
  for (unsigned pair = 0; pair < numBarrierPairs; ++pair) {
    ArrayRef<int> pairReady(readyBarIds.data() + pair * numStagesStored,
                            numStagesStored);
    b.setInsertionPoint(lastLoadAndStore);
    Value curReadyBarId = selectStageBarId(pairReady);
    b.setInsertionPointAfter(lastLoadAndStore);
    auto readyArrive = b.createInto<ROCDL::HCUAbarrierArriveOp>(
        loadPartition, stageCluster, curReadyBarId, 1);
    maybeSetAsyncTaskId(readyArrive, pair, numBarrierPairs);
  }

  return success();
}

//===----------------------------------------------------------------------===//
// lowerLoops
//===----------------------------------------------------------------------===//

// Each scale shares its matrix operand's ready/empty protocol and stage index.
// Buffers remain separate. Publication covers both writes; release follows
// their last LDS reader through the existing PipelinedLoadGroup logic.
static void groupScaleLoadsWithOperands(triton::DotScaledOp dot,
                                        MutableArrayRef<PipelinedLoad> loads,
                                        WarpSchedule &schedule,
                                        DominanceInfo &domInfo) {
  BackwardSliceOptions options;
  options.omitBlockArguments = true;
  options.inclusive = true;
  options.filter = [&](Operation *op) {
    return op->getBlock() == dot->getBlock();
  };
  for (auto [matrix, scale] : {std::make_pair(dot.getA(), dot.getAScale()),
                               std::make_pair(dot.getB(), dot.getBScale())}) {
    if (!scale)
      continue;
    SetVector<Operation *> slice;
    (void)getBackwardSlice(matrix, &slice, options);
    (void)getBackwardSlice(scale, &slice, options);
    SmallVector<PipelinedLoad *> group;
    for (auto &load : loads) {
      // MLS reaches local_load through its destination allocation, rather
      // than a tensor SSA result. REG producers appear directly in the slice.
      if (slice.contains(load.loadOp) ||
          llvm::any_of(load.allocOps,
                       [&](Operation *alloc) { return slice.contains(alloc); }))
        group.push_back(&load);
    }
    if (group.size() < 2 || group.front()->liveBeforeOps.empty())
      continue;
    auto &first = group.front()->liveBeforeOps;
    if (llvm::any_of(group, [&](PipelinedLoad *load) {
          if (load->liveBeforeOps.size() != first.size())
            return true;
          for (auto [index, before] : llvm::enumerate(load->liveBeforeOps))
            if (schedule.getPartition(before) !=
                schedule.getPartition(first[index]))
              return true;
          return false;
        }))
      continue;
    SmallVector<Operation *, 1> common;
    for (unsigned index = 0; index < first.size(); ++index) {
      SmallVector<Operation *> starts;
      for (auto *load : group)
        starts.push_back(load->liveBeforeOps[index]);
      common.push_back(findNearestCommonDominator(starts, domInfo));
    }
    for (auto *load : group)
      load->liveBeforeOps = common;
  }
}

LogicalResult lowerLoops(scf::ForOp &loop, MutableArrayRef<PipelinedLoad> loads,
                         MutableArrayRef<PipelinedMMA> mmas,
                         WarpSchedule &schedule, int numLoadStages,
                         bool wdraEnabled,
                         const hcu::WaspTopology &topology) {
  Block &body = *loop.getBody();
  DominanceInfo domInfo(loop);
  PostDominanceInfo postDomInfo(loop);

  // Group loads by common first user operations. This ensures, for example,
  // that multiple loads feeding into the same MMA op are placed together.
  llvm::MapVector<ArrayRef<Operation *>, SmallVector<PipelinedLoad>>
      liveBeforeGroups;
  for (PipelinedLoad &load : loads)
    if (failed(load.determineLiveRange(body, domInfo, postDomInfo, schedule)))
      return failure();
  if (mmas.size() == 1)
    if (auto dot = dyn_cast<triton::DotScaledOp>(mmas.front().mmaOp.getOperation()))
      groupScaleLoadsWithOperands(dot, loads, schedule, domInfo);
  for (PipelinedLoad &load : loads)
    liveBeforeGroups[load.liveBeforeOps].push_back(std::move(load));

  SmallVector<PipelinedLoadGroup, 0> loadGroups;
  for (auto &loads : llvm::make_second_range(liveBeforeGroups))
    loadGroups.push_back({std::move(loads)});

  /*
  // Put all loads into a single PipelinedLoadGroup.
  SmallVector<PipelinedLoadGroup, 0> loadGroups;
  PipelinedLoadGroup group;
  for (auto &it : liveBeforeGroups) {
    auto &bucket = it.second;
    group.loads.append(std::make_move_iterator(bucket.begin()),
                       std::make_move_iterator(bucket.end()));
  }
  loadGroups.push_back(std::move(group));
  */

  // Multi-buffer and lower the loads.
  auto numLoadGroups = loadGroups.size();
  auto numBarrierPairs = std::max(1u, topology.numBarrierPairs());
  auto neededAbarrierNum =
      2 * numLoadGroups * numLoadStages * numBarrierPairs;
  llvm::SmallVector<int> availableAbarrierIds =
      getAvailableAbarrierIds(loop, neededAbarrierNum);
  for (PipelinedLoadGroup &group : loadGroups) {
    group.allocateAref(loop, numLoadStages, availableAbarrierIds, topology);
    availableAbarrierIds.erase(availableAbarrierIds.begin(),
                               availableAbarrierIds.begin() + 2 *
                                   numLoadStages * numBarrierPairs);
  }

  for (PipelinedLoadGroup &group : loadGroups) {
    if (failed(group.lowerLoads(schedule, domInfo, postDomInfo)))
      return failure();
  }

  return success();
}

//===----------------------------------------------------------------------===//
// Pass Definition
//===----------------------------------------------------------------------===//

namespace mlir::triton::gpu {
#define GEN_PASS_DEF_TRITONGPULOADMMASPECIALIZATIONHCU
#include "triton/Dialect/TritonGPU/Transforms/Passes.h.inc"
} // namespace mlir::triton::gpu

namespace {
struct LoadMMASpecialization
    : public triton::gpu::impl::TritonGPULoadMMASpecializationHCUBase<
          LoadMMASpecialization> {
  using TritonGPULoadMMASpecializationHCUBase::TritonGPULoadMMASpecializationHCUBase;

  void runOnOperation() override;
};
} // namespace

void LoadMMASpecialization::runOnOperation() {
  auto topology = triton::HCU::getWaspTopologyFromModule(getOperation());
  if (!topology) {
    getOperation().emitError("missing or invalid hcu.wasp_partition_warps");
    return signalPassFailure();
  }
  SmallVector<scf::ForOp> loops;
  getOperation().walk([&](scf::ForOp loop) {
    if (loop->hasAttr(kWarpSpecializeAttrName))
      loops.push_back(loop);
  });
  auto mod = getOperation();
  for (scf::ForOp loop : loops) {
    FailureOr<WarpSchedule> schedule = WarpSchedule::deserialize(loop);
    if (failed(schedule))
      continue;
    auto [loads, mmas] = getPartitionScheme(loop, *schedule);
    if (loads.empty() && mmas.empty())
      continue;
    int loopNumStages = getNumStagesOrDefault(loop, numStages);
    if (failed(lowerLoops(loop, loads, mmas, *schedule, loopNumStages,
                         wdraEnabled, *topology))) {
      loop.emitError("WASP load/MMA specialization failed to lower loop");
      continue;
    }
  }
  mod.walk([&](Operation *op) {
    for (auto [index, operand] : llvm::enumerate(op->getOperands())) {
      if (!operand)
        op->emitOpError() << "WASP lowering left null operand #" << index;
    }
  });
}
