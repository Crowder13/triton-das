#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/RegionUtils.h"
#include "nvidia/include/Dialect/NVWS/IR/Dialect.h"
#include "nvidia/include/Dialect/NVWS/Transforms/Passes.h"
#include "third_party/amd/include/Dialect/TritonAMDGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Partition.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonGPU/Transforms/WarpSpecialization.h"
#include "WarpSpecialization/PartitionAttrs.h"
#include "llvm/ADT/SCCIterator.h"

using namespace mlir;
using namespace triton;
using namespace triton::gpu;

namespace {

using AsyncTaskId = int;
namespace tta = triton::amdgpu;

static bool hasMlsOperation(Operation *op) {
  bool found = false;
  op->walk([&](tta::MatrixLoadToLocalOp) { found = true; });
  return found;
}

static SmallVector<AsyncTaskId> getAsyncTaskIds(Operation *op) {
  SmallVector<AsyncTaskId> asyncTaskIds;
  if (auto attr = op->getAttrOfType<DenseI32ArrayAttr>("async_task_id")) {
    for (AsyncTaskId asyncTaskId : attr.asArrayRef()) {
      if (asyncTaskIds.empty() ||
          asyncTaskIds[asyncTaskIds.size() - 1] != asyncTaskId)
        asyncTaskIds.push_back(asyncTaskId);
    }
  }
  return asyncTaskIds;
}

struct WarpGroupBuilder : public OpBuilder {
  WarpGroupBuilder(Block *block, Block::iterator insertPoint,
                   size_t partitionId)
      : OpBuilder(block, insertPoint), partitionId(partitionId) {}

  IRMapping mapping;
  size_t partitionId;
};

// This is computed per loop and partition
enum class LoopVarCategory {
  // The given loop variable is not used by the given partition. For example,
  // the use-D flag for MMA is only used by the MMA partition, and thus
  // is `Unused` for any other partition.
  Unused,
  // The given loop variable is used by the given partition. For example, a loop
  // index might be used to compute a relevant stage or phase value for the
  // given partition.
  Used,
  // The results of warp_group op are defined to be those of the first
  // partition. If the original loop results include a tensor which is computed
  // only by a non-default partition, such tensor cannot be returned from the
  // first partition and and must be passed through shared memory. The
  // corresponding loop variable falls into this category.
  // Recognizing this category is necessary for the first partition. For other
  // partitions, some loop variables might be assigned this category, but that
  // information is not used.
  TensorResultFromOtherPartition,
};

bool isTensorResultComputedBy(scf::ForOp loop, size_t resultIdx,
                              const Partition *partition,
                              const WarpSchedule &schedule) {
  bool ret = false;
  schedule.iterateOutputs(loop, partition, [&](Operation *op, OpOperand &use) {
    if (isa<scf::YieldOp>(op) && use.getOperandNumber() == resultIdx &&
        isa<RankedTensorType>(loop.getResult(resultIdx).getType())) {
      ret = true;
    }
  });
  return ret;
}

SmallVector<LoopVarCategory> classifyLoopVars(scf::ForOp loop,
                                              const Partition *partition,
                                              const WarpSchedule &schedule) {
  auto inPartition = [&](Operation *op) {
    const Partition *opPartition =
        schedule.getPartition(loop.getBody()->findAncestorOpInBlock(*op));
    return llvm::is_contained({partition, schedule.getRootPartition()},
                              opPartition);
  };
  auto isTensorResultFromOtherPartition = [&](int i) {
    for (auto otherPartition : schedule.getPartitions()) {
      if (&otherPartition == partition) {
        continue;
      }
      if (isTensorResultComputedBy(loop, i, &otherPartition, schedule)) {
        return true;
      }
    }
    return false;
  };

  SmallVector<LoopVarCategory> categories(loop.getNumRegionIterArgs());
  for (auto [i, arg] : llvm::enumerate(loop.getRegionIterArgs())) {
    if (llvm::any_of(arg.getUsers(), inPartition)) {
      categories[i] = LoopVarCategory::Used;
    } else if (isTensorResultFromOtherPartition(i)) {
      categories[i] = LoopVarCategory::TensorResultFromOtherPartition;
    } else {
      categories[i] = LoopVarCategory::Unused;
    }
  }

  return categories;
}

std::pair<SmallVector<size_t>, SmallVector<std::optional<size_t>>>
getLoopVarIndicesToKeep(scf::ForOp loop, const Partition *partition,
                        ArrayRef<LoopVarCategory> loopVarCategories) {
  SmallVector<size_t> indices;
  // The null index means an invalid index, the corresponding loop variable in
  // the original loop is removed in the cloned loop
  SmallVector<std::optional<size_t>> reverseIndices(loop.getNumRegionIterArgs(),
                                                    std::nullopt);
  for (auto [i, arg] : llvm::enumerate(loop.getRegionIterArgs())) {
    // For the default partition, keep non-tensor results used outside of the
    // loop even if the corresponding loop variable is not used in that
    // partition.
    if (loopVarCategories[i] == LoopVarCategory::Used ||
        (partition->getIndex() == 0 && !loop.getResult(i).use_empty() &&
         loopVarCategories[i] !=
             LoopVarCategory::TensorResultFromOtherPartition)) {
      reverseIndices[i] = indices.size();
      indices.push_back(i);
    }
  }
  return std::make_pair(indices, reverseIndices);
}

std::pair<SmallVector<size_t>, SmallVector<std::optional<size_t>>>
getLoopVarIndicesToKeep(scf::ForOp loop, const Partition *partition,
                        const WarpSchedule &schedule) {
  auto loopVarCategories = classifyLoopVars(loop, partition, schedule);
  return getLoopVarIndicesToKeep(loop, partition, loopVarCategories);
}

SmallVector<size_t>
getLoopVarIndicesToClone(scf::ForOp loop, const Partition *partition,
                         const WarpSchedule &schedule) {
  SmallVector<size_t> indices =
      getLoopVarIndicesToKeep(loop, partition, schedule).first;
  ModuleOp module = loop->getParentOfType<ModuleOp>();
  bool hcuWasp = module && module->hasAttr("hcu.wasp_partition_warps");
  if (!hcuWasp)
    return indices;
  for (size_t i = 0; i < loop.getNumRegionIterArgs(); ++i) {
    if (loop.getResult(i).use_empty() || llvm::is_contained(indices, i))
      continue;
    if (isa<RankedTensorType>(loop.getResult(i).getType()) &&
        (hcuWasp || isTensorResultComputedBy(loop, i, partition, schedule)))
      indices.push_back(i);
  }
  return indices;
}

const Partition *getPartition(Operation *op, const WarpSchedule &schedule) {
  auto origOp = op;
  while (op && !schedule.getPartition(op)) {
    op = op->getParentOp();
  }
  if (op) {
    return schedule.getPartition(op);
  }

  // Some yield ops, e.g. automatically added one, might not have a partition
  assert(isa<scf::YieldOp>(origOp) && "No partition is found for an op.");
  return nullptr;
}

void mapRange(ValueRange fromRange, ValueRange toRange, IRMapping &mapping) {
  for (auto [from, to] : llvm::zip(fromRange, toRange)) {
    mapping.map(from, to);
  }
}

SmallVector<size_t>
getPartitionIndicesToCloneInto(const Partition *partition,
                               const WarpSchedule &schedule);

SmallVector<size_t>
getPartitionIndicesToCloneInto(Operation *op, const WarpSchedule &schedule) {
  auto parentLoop = op->getParentOfType<scf::ForOp>();
  bool hcuMls = parentLoop &&
                parentLoop->getParentOfType<ModuleOp>()->hasAttr(
                    "hcu.wasp_partition_warps") &&
                hasMlsOperation(parentLoop);
  if (!hcuMls)
    return getPartitionIndicesToCloneInto(getPartition(op, schedule), schedule);

  SmallVector<size_t> partitionIndices;

  if (!hasPartition(op)) {
    if (auto yieldOp = dyn_cast<scf::YieldOp>(op)) {
      if (auto ifOp = dyn_cast<scf::IfOp>(yieldOp->getParentOp()))
        return getPartitionIndicesToCloneInto(ifOp, schedule);
    }
    const Partition *partition = getPartition(op, schedule);
    if (partition && partition != schedule.getRootPartition()) {
      partitionIndices.push_back(partition->getIndex());
      return partitionIndices;
    }
    for (size_t i = 0; i < schedule.getNumPartitions(); ++i)
      partitionIndices.push_back(i);
    return partitionIndices;
  }

  auto ids = getPartitionIds(op);
  if (llvm::is_contained(ids, schedule.getRootPartition()->getIndex())) {
    for (size_t i = 0; i < schedule.getNumPartitions(); ++i) {
      partitionIndices.push_back(i);
    }
    return partitionIndices;
  }

  for (int id : ids)
    partitionIndices.push_back(static_cast<size_t>(id));
  return partitionIndices;
}

SmallVector<size_t>
getPartitionIndicesToCloneInto(const Partition *partition,
                               const WarpSchedule &schedule) {
  SmallVector<size_t> partitionIndices;
  if (!partition || partition == schedule.getRootPartition()) {
    for (size_t i = 0; i < schedule.getNumPartitions(); ++i)
      partitionIndices.push_back(i);
  } else {
    partitionIndices.push_back(partition->getIndex());
  }
  return partitionIndices;
}

void eraseOpAndNested(Operation *op) {
  op->dropAllReferences();
  op->erase();
}

int getPartitionIndex(Operation *op) {
  if (isa<nvws::WarpGroupOp>(op->getParentOp()))
    return op->getParentRegion()->getRegionNumber();
  return getPartitionIndex(op->getParentOp());
}

void cloneOpsInBlock(Block *block, SmallVector<WarpGroupBuilder> &builders,
                     const WarpSchedule &schedule,
                     ArrayRef<size_t> forcedPartitionIndices = {});

SmallVector<size_t>
getForcedPartitionIndices(Operation *op, ArrayRef<size_t> forcedIndices) {
  if (forcedIndices.empty())
    return {};

  auto asyncTaskIds = getAsyncTaskIds(op);
  if (asyncTaskIds.empty() || forcedIndices.size() == 1 ||
      asyncTaskIds.size() > forcedIndices.size())
    return SmallVector<size_t>(forcedIndices.begin(), forcedIndices.end());

  SmallVector<size_t> result;
  for (AsyncTaskId taskId : asyncTaskIds) {
    if (taskId < 0 || static_cast<size_t>(taskId) >= forcedIndices.size())
      return SmallVector<size_t>(forcedIndices.begin(), forcedIndices.end());
    result.push_back(forcedIndices[taskId]);
  }
  return result;
}

SmallVector<size_t>
getIfResultIndices(scf::IfOp ifOp, size_t partitionId,
                   ArrayRef<size_t> forcedPartitionIndices) {
  if (forcedPartitionIndices.size() == ifOp.getNumResults() &&
      forcedPartitionIndices.size() > 1) {
    for (auto [index, target] :
         llvm::enumerate(forcedPartitionIndices)) {
      if (target == partitionId)
        return {index};
    }
  }

  SmallVector<size_t> result;
  for (size_t index = 0; index < ifOp.getNumResults(); ++index)
    result.push_back(index);
  return result;
}

void cloneForOp(scf::ForOp forOp, SmallVector<WarpGroupBuilder> &builders,
                const WarpSchedule &schedule,
                ArrayRef<size_t> forcedPartitionIndices = {}) {
  SmallVector<size_t> partitionIndices;
  if (forcedPartitionIndices.empty()) {
    for (size_t i = 0; i < builders.size(); ++i)
      partitionIndices.push_back(i);
  } else {
    partitionIndices.assign(forcedPartitionIndices.begin(),
                            forcedPartitionIndices.end());
  }

  SmallVector<scf::ForOp> newForOps;
  for (size_t partitionIndex : partitionIndices) {
    auto &builder = builders[partitionIndex];
    const Partition *partition = schedule.getPartition(partitionIndex);
    SmallVector<size_t> newLoopIndices =
        getLoopVarIndicesToClone(forOp, partition, schedule);
    auto lb = builder.mapping.lookupOrDefault(forOp.getLowerBound());
    auto ub = builder.mapping.lookupOrDefault(forOp.getUpperBound());
    auto step = builder.mapping.lookupOrDefault(forOp.getStep());
    SmallVector<Value> initArgs;
    for (auto idx : newLoopIndices) {
      initArgs.push_back(
          builder.mapping.lookupOrDefault(forOp.getInitArgs()[idx]));
    }
    auto newForOp =
        scf::ForOp::create(builder, forOp.getLoc(), lb, ub, step, initArgs);
    newForOp->setAttrs(forOp->getAttrs());
    newForOps.push_back(newForOp);

    builder.mapping.map(forOp.getInductionVar(), newForOp.getInductionVar());

    auto oldIterArgs = forOp.getRegionIterArgs();
    auto newIterArgs = newForOp.getRegionIterArgs();
    for (auto [newIdx, oldIdx] : llvm::enumerate(newLoopIndices)) {
      builder.mapping.map(oldIterArgs[oldIdx], newIterArgs[newIdx]);
      builder.mapping.map(forOp.getResult(oldIdx), newForOp.getResult(newIdx));
    }

    builder.setInsertionPointToStart(newForOp.getBody());
  }

  cloneOpsInBlock(forOp.getBody(), builders, schedule,
                  forcedPartitionIndices);

  for (auto newForOp : newForOps) {
    builders[getPartitionIndex(newForOp)].setInsertionPointAfter(newForOp);
    WarpSchedule::eraseFrom(newForOp);
  }
}

void cloneIfOp(scf::IfOp ifOp, SmallVector<WarpGroupBuilder> &builders,
               const WarpSchedule &schedule,
               ArrayRef<size_t> forcedPartitionIndices = {}) {
  auto partition = getPartition(ifOp, schedule);
  auto partitionIndices =
      forcedPartitionIndices.empty()
          ? getPartitionIndicesToCloneInto(partition, schedule)
          : SmallVector<size_t>(forcedPartitionIndices.begin(),
                                forcedPartitionIndices.end());

  SmallVector<scf::IfOp> newIfOps;
  for (size_t idx : partitionIndices) {
    auto &b = builders[idx];
    auto cond = b.mapping.lookupOrDefault(ifOp.getCondition());
    auto resultIndices =
        getIfResultIndices(ifOp, idx, forcedPartitionIndices);
    SmallVector<Type> resultTypes;
    for (size_t resultIndex : resultIndices)
      resultTypes.push_back(ifOp.getResult(resultIndex).getType());
    auto newIfOp = scf::IfOp::create(b, ifOp.getLoc(), resultTypes, cond,
                                     ifOp.elseBlock() ? true : false);
    newIfOp->setAttrs(ifOp->getAttrs());
    newIfOps.push_back(newIfOp);

    for (auto [newIndex, oldIndex] : llvm::enumerate(resultIndices))
      b.mapping.map(ifOp.getResult(oldIndex), newIfOp.getResult(newIndex));
    mapRange(ifOp.thenBlock()->getArguments(),
             newIfOp.thenBlock()->getArguments(), b.mapping);

    if (ifOp.elseBlock()) {
      mapRange(ifOp.elseBlock()->getArguments(),
               newIfOp.elseBlock()->getArguments(), b.mapping);
    }

    b.setInsertionPointToStart(newIfOp.thenBlock());
  }

  ArrayRef<size_t> nestedPartitionIndices =
      forcedPartitionIndices.empty()
          ? llvm::ArrayRef<size_t>(partitionIndices)
          : forcedPartitionIndices;
  cloneOpsInBlock(ifOp.thenBlock(), builders, schedule,
                  nestedPartitionIndices);

  if (auto elseBlock = ifOp.elseBlock()) {
    for (auto [idx, newIfOp] : llvm::zip(partitionIndices, newIfOps)) {
      builders[idx].setInsertionPointToStart(newIfOp.elseBlock());
    }
    cloneOpsInBlock(elseBlock, builders, schedule,
                    nestedPartitionIndices);
  }

  for (auto [idx, newIfOp] : llvm::zip(partitionIndices, newIfOps)) {
    builders[idx].setInsertionPointAfter(newIfOp);
  }
}

void cloneReduceOp(triton::ReduceOp reduceOp,
                   SmallVector<WarpGroupBuilder> &builders,
                   const WarpSchedule &schedule,
                   ArrayRef<size_t> forcedPartitionIndices = {}) {
  SmallVector<size_t> partitionIndices;
  if (forcedPartitionIndices.empty()) {
    partitionIndices =
        getPartitionIndicesToCloneInto(getPartition(reduceOp, schedule),
                                       schedule);
  } else {
    partitionIndices.assign(forcedPartitionIndices.begin(),
                            forcedPartitionIndices.end());
  }

  SmallVector<ReduceOp> newReduceOps;
  for (size_t idx : partitionIndices) {
    auto &b = builders[idx];

    SmallVector<Value> srcs;
    for (auto src : reduceOp.getSrcs()) {
      srcs.push_back(b.mapping.lookupOrDefault(src));
    }
    auto axis = reduceOp.getAxis();
    auto newReduceOp =
        triton::ReduceOp::create(b, reduceOp.getLoc(), srcs, axis);
    newReduceOp->setAttrs(reduceOp->getAttrs());
    newReduceOps.push_back(newReduceOp);

    mapRange(reduceOp.getResults(), newReduceOp.getResults(), b.mapping);

    auto &region = newReduceOp.getRegion();
    Block *block = &region.emplaceBlock();
    for (auto arg : reduceOp.getRegion().getBlocks().front().getArguments()) {
      auto newArg = block->addArgument(arg.getType(), arg.getLoc());
      b.mapping.map(arg, newArg);
    }

    b.setInsertionPointToStart(block);
  }

  cloneOpsInBlock(reduceOp.getBody(), builders, schedule, partitionIndices);

  for (auto [idx, newReduceOp] : llvm::zip(partitionIndices, newReduceOps)) {
    builders[idx].setInsertionPointAfter(newReduceOp);
  }
}

void cloneOp(Operation *op, SmallVector<WarpGroupBuilder> &builders,
             SmallVector<size_t> const &partitionIndices) {
  if (op->getNumRegions() != 0) {
    llvm::report_fatal_error(
        "Ops are expected to be regionless at this point.");
  }

  for (size_t idx : partitionIndices) {
    auto &builder = builders[idx];
    auto newOp = builder.clone(*op, builder.mapping);
    mapRange(op->getResults(), newOp->getResults(), builder.mapping);
  }
}

void cloneOpsInBlock(Block *block, SmallVector<WarpGroupBuilder> &builders,
                     const WarpSchedule &schedule,
                     ArrayRef<size_t> forcedPartitionIndices) {
  for (auto &op_ : *block) {
    auto op = &op_;
    auto partitionIndices =
        forcedPartitionIndices.empty()
            ? getPartitionIndicesToCloneInto(op, schedule)
            : getForcedPartitionIndices(op, forcedPartitionIndices);

    if (auto forOp = dyn_cast<scf::ForOp>(op)) {
      cloneForOp(forOp, builders, schedule, partitionIndices);
    } else if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
      cloneIfOp(ifOp, builders, schedule, forcedPartitionIndices);
    } else if (auto reduceOp = dyn_cast<triton::ReduceOp>(op)) {
      cloneReduceOp(reduceOp, builders, schedule, partitionIndices);
    } else if (auto yieldOp = dyn_cast<scf::YieldOp>(op)) {
      if (yieldOp.getOperands().empty()) {
        continue;
      }

      for (size_t idx : partitionIndices) {
        auto &builder = builders[idx];
        SmallVector<size_t> newOperandIndices;
        if (auto forOp = dyn_cast<scf::ForOp>(yieldOp->getParentOp())) {
          newOperandIndices = getLoopVarIndicesToClone(
              forOp, schedule.getPartition(builder.partitionId), schedule);
        } else if (auto ifOp =
                       dyn_cast<scf::IfOp>(yieldOp->getParentOp())) {
          newOperandIndices =
              getIfResultIndices(ifOp, builder.partitionId,
                                 forcedPartitionIndices);
        } else {
          for (size_t i = 0; i < yieldOp.getOperands().size(); ++i) {
            newOperandIndices.push_back(i);
          }
        }

        SmallVector<Value> newYieldOperands;
        for (size_t i : newOperandIndices) {
          Value mapped = builder.mapping.lookupOrNull(yieldOp.getOperand(i));
          if (!mapped) {
            auto forOp = dyn_cast<scf::ForOp>(yieldOp->getParentOp());
            if (forOp)
              mapped = builder.mapping.lookupOrNull(
                  forOp.getRegionIterArgs()[i]);
          }
          if (!mapped) {
            yieldOp.emitError("failed to map WASP loop yield operand ")
                << i << " for partition " << builder.partitionId;
            return;
          }
          newYieldOperands.push_back(mapped);
        }

        if (!newYieldOperands.empty()) {
          scf::YieldOp::create(builder, op->getLoc(), newYieldOperands);
        }
      }
    } else {
      cloneOp(op, builders, partitionIndices);
    }
  }
}
} // namespace

namespace mlir::triton::gpu::hcu {
LogicalResult partitionLoop(scf::ForOp loop) {
  FailureOr<WarpSchedule> scheduleOr = WarpSchedule::deserialize(loop);
  if (failed(scheduleOr)) {
    loop.emitError("failed to deserialize WASP partition schedule");
    return failure();
  }
  WarpSchedule schedule = std::move(*scheduleOr);
  if (failed(schedule.verify(loop))) {
    loop.emitError("invalid WASP partition schedule");
    return failure();
  }

  // Only the root node should have consumers at this point. The root (default)
  // partition is replicated into every warp group region, so its outputs are
  // allowed to be consumed by any partition; skip it here. Non-root partitions
  // must have had their cross-partition SSA dependencies cut by the
  // rewrite-partition-dependencies pass.
  for (const Partition &partition : schedule.getPartitions()) {
    if (&partition == schedule.getRootPartition())
      continue;
    bool failed = false;
    auto callback = [&](OpResult output, OpOperand &use, unsigned distance) {
      Operation *owner = loop.getBody()->findAncestorOpInBlock(*use.getOwner());
      const Partition *usePartition = schedule.getPartition(owner);
      if (usePartition == schedule.getRootPartition() ||
          usePartition == &partition)
        return;
      failed = true;
      Operation *defOp = output.getDefiningOp();
      InFlightDiagnostic diag =
          mlir::emitError(output.getLoc(), "non-root partition #")
          << partition.getIndex() << " has direct SSA consumer in partition #"
          << usePartition->getIndex() << " (distance=" << distance << ")";
      if (defOp)
        diag.attachNote(defOp->getLoc()) << "producer op: " << defOp->getName();
      diag.attachNote(use.getOwner()->getLoc())
          << "consumer op: " << use.getOwner()->getName()
          << " operand #" << use.getOperandNumber();
    };
    schedule.iterateUses(loop, &partition, callback);
    if (failed)
      return failure();
  }

  // There is nothing to do if the loop has 1 or fewer partitions.
  if (llvm::size(schedule.getPartitions()) <= 1)
    return success();

  auto numPartitions = schedule.getNumPartitions();
  auto defaultPartition = schedule.getPartition((int)0);
  auto loopVarCategories = classifyLoopVars(loop, defaultPartition, schedule);
  auto [loopVarIndices, newResultIndices] =
      getLoopVarIndicesToKeep(loop, defaultPartition, loopVarCategories);
  ModuleOp module = loop->getParentOfType<ModuleOp>();
  bool hcuWasp = module && module->hasAttr("hcu.wasp_partition_warps");
  auto isHcuTensorResult = [&](size_t index) {
    if (!hcuWasp || loop.getResult(index).use_empty() ||
        !isa<RankedTensorType>(loop.getResult(index).getType()))
      return false;
    return true;
  };

  ImplicitLocOpBuilder topBuilder(loop.getLoc(), loop);
  SmallVector<Value> tensorResultAllocs(loop.getNumResults());
  for (auto [i, result] : llvm::enumerate(loop.getResults())) {
    if (hcuWasp ||
        loopVarCategories[i] !=
            LoopVarCategory::TensorResultFromOtherPartition)
      continue;
    auto tensorType = cast<RankedTensorType>(result.getType());
    auto memdescType = MemDescType::get(
        tensorType.getShape(), tensorType.getElementType(),
        getSharedEncoding(tensorType),
        SharedMemorySpaceAttr::get(tensorType.getContext()),
        /*mutableMemory=*/true);
    tensorResultAllocs[i] = LocalAllocOp::create(topBuilder, memdescType);
  }

  SmallVector<Type> resultTypes;
  auto resultIndices =
      hcuWasp ? getLoopVarIndicesToClone(loop, defaultPartition, schedule)
              : loopVarIndices;
  for (auto i : resultIndices)
    resultTypes.push_back(loop.getResultTypes()[i]);

  SmallVector<int32_t> numWarps(numPartitions, lookupNumWarps(loop));
  auto wgOp = nvws::WarpGroupOp::create(topBuilder, resultTypes, numWarps,
                                        numPartitions);

  SmallVector<WarpGroupBuilder> builders;
  for (Region &region : wgOp.getPartitionRegions()) {
    auto partitionId = builders.size();
    auto &block = region.emplaceBlock();
    builders.push_back(WarpGroupBuilder(&block, block.end(), partitionId));
  }

  SmallVector<Operation *> opsToErase;
  for (auto &op_ : *loop->getBlock()) {
    auto op = &op_;
    auto wsTag = op->getAttrOfType<IntegerAttr>(kWarpSpecializeTagAttrName);
    if (!wsTag || wsTag.getInt() != schedule.getTag())
      continue;
    // The partition attribute is a DenseI32ArrayAttr (upstream faeb1eb54
    // changed it from IntegerAttr); companion ops carry a single partition id.
    if (auto nestedFor = dyn_cast<scf::ForOp>(op)) {
      cloneForOp(nestedFor, builders, schedule);
      opsToErase.push_back(op);
    } else if (hasPartition(op)) {
      auto ids = getPartitionIds(op);
      SmallVector<size_t> indices;
      for (int id : ids)
        indices.push_back(static_cast<size_t>(id));
      cloneOp(op, builders, indices);
      opsToErase.push_back(op);
    } else {
      assert(loop.getOperation() == op && "Unexpected op");
      cloneForOp(loop, builders, schedule);
      opsToErase.push_back(loop);
    }
  }

  SmallVector<size_t> mmaPartitionIds;
  for (auto [b, region, partition] : llvm::zip(
           builders, wgOp.getPartitionRegions(), schedule.getPartitions())) {
    auto newForOp = *region.front().getOps<scf::ForOp>().begin();
    auto outputs = newForOp.getResults();

    // Partition 0 is the default (root) partition that produces the final
    // results of the warp group.
    if (b.partitionId == 0) {
      nvws::WarpGroupYieldOp::create(b, wgOp.getLoc(), outputs);
    } else {
      for (size_t i = 0; i < loop.getNumRegionIterArgs(); ++i) {
        bool partitionComputesTensor =
            isTensorResultComputedBy(loop, i, &partition, schedule) ||
            (isHcuTensorResult(i) &&
             llvm::any_of(newForOp.getBody()->getOperations(),
                          [](Operation &op) {
                            return isa<DotOpInterface>(&op);
                          }));
        if (hcuWasp ||
            loopVarCategories[i] !=
                LoopVarCategory::TensorResultFromOtherPartition ||
            !partitionComputesTensor)
          continue;
        Value result = b.mapping.lookupOrNull(loop.getResult(i));
        if (!result) {
          loop.emitError("failed to map tensor result from WASP partition ")
              << b.partitionId << " (result " << i << ")";
          return failure();
        }
        LocalStoreOp::create(b, wgOp.getLoc(), result, tensorResultAllocs[i]);
      }
      nvws::WarpGroupReturnOp::create(b, wgOp.getLoc());
    }

    // Record partitions that contain MMA ops so we can later route epilogue
    // ops into the correct MMA partitions based on async_task_id.
    bool hasMma = false;
    for (Operation &op : *newForOp.getBody()) {
      if (isa<DotOpInterface>(&op)) {
        hasMma = true;
        break;
      }
    }
    if (hasMma)
      mmaPartitionIds.push_back(b.partitionId);
  }

  topBuilder.setInsertionPointAfter(wgOp);

  SmallVector<Value> resultReplacements(loop.getNumResults());
  for (auto [i, res] : llvm::enumerate(loop.getResults())) {
    if (res.use_empty())
      continue;

    if (loopVarCategories[i] ==
            LoopVarCategory::TensorResultFromOtherPartition ||
        isHcuTensorResult(i)) {
      continue;
    } else {
      if (hcuWasp) {
        continue;
      }
      assert(newResultIndices[i] && "A valid index is expected.");
      resultReplacements[i] = wgOp.getResult(*newResultIndices[i]);
    }
  }

  // Clone all operations after wgOp into MMA partitions.
  //
  // - If there are **two** MMA partitions, we use async_task_id to route:
  //     * async_task_id contains only 0  -> first MMA partition
  //     * async_task_id contains only 1  -> second MMA partition
  //     * no async_task_id or {0, 1}     -> both MMA partitions
  //
  // - If there is **only one** MMA partition (e.g. "one mma + load" case
  //   without async_task_id), all epilogue ops are cloned into that single
  //   MMA partition.
  //
  // Other partitions (e.g. load) are not used for these epilogue ops.
  Block *wgOpBlock = wgOp->getBlock();
  auto wgOpIt = wgOp->getIterator();

  // Collect all operations after wgOp (excluding the block terminator).
  SmallVector<Operation *> opsToClone;
  Operation *wgOpBlockTerminator = wgOpBlock->getTerminator();
  for (auto it = std::next(wgOpIt); it != wgOpBlock->end(); ++it) {
    Operation *op = &*it;
    if (op == wgOpBlockTerminator)
      continue;
    opsToClone.push_back(op);
  }

  // Helper: given async_task_id (when available), decide target MMA partitions.
  // We map async task 0/1 to the first/second MMA partition we discovered
  // above when there are two MMA partitions. When there is only one MMA
  // partition, all epilogue ops go to that partition regardless of
  // async_task_id.
  auto getTargetMmaPartitions = [&](Operation *op) -> SmallVector<size_t> {
    // No MMA partitions detected: conservatively do nothing.
    if (mmaPartitionIds.empty())
      return {};

    // Single MMA partition: route all epilogue ops into that partition. This
    // covers the "one mma + load" case where there is no async_task_id.
    if (mmaPartitionIds.size() == 1)
      return {mmaPartitionIds.front()};

    // Two MMA partitions: use async_task_id 0/1 to select the target(s).
    if (mmaPartitionIds.size() != 2)
      return {};

    size_t async0Partition = mmaPartitionIds[0];
    size_t async1Partition = mmaPartitionIds[1];

    SmallVector<AsyncTaskId> ids = getAsyncTaskIds(op);
    bool has0 = llvm::is_contained(ids, 0);
    bool has1 = llvm::is_contained(ids, 1);

    // No async_task_id: duplicate into both partitions.
    if (ids.empty())
      return {async0Partition, async1Partition};

    // Exactly {0} or {1}.
    if (has0 && !has1)
      return {async0Partition};
    if (!has0 && has1)
      return {async1Partition};

    // Contains both 0 and 1 (or other combinations): duplicate into both.
    return {async0Partition, async1Partition};
  };

  auto isAvailableInWarpGroup = [&](Value value,
                                    const IRMapping &mapping) {
    if (mapping.lookupOrNull(value))
      return true;

    Operation *defOp = value.getDefiningOp();
    if (!defOp)
      defOp = cast<BlockArgument>(value).getOwner()->getParentOp();
    while (defOp && defOp->getBlock() != wgOpBlock)
      defOp = defOp->getParentOp();
    return !defOp || defOp->isBeforeInBlock(wgOp);
  };

  // Clone each op into the selected MMA partitions, using the existing
  // WarpGroupBuilder mappings so that operands are remapped correctly to the
  // per-partition SSA values. The original epilogue ops are erased afterwards.
  SmallVector<std::pair<Value, Value>> epilogueResultReplacements;
  if (!hcuWasp) {
    for (Operation *op : opsToClone) {
      if (op->getNumRegions() != 0)
        continue;
      SmallVector<size_t> targets = getTargetMmaPartitions(op);
      for (size_t idx : targets) {
        if (idx >= wgOp.getPartitionRegions().size())
          continue;
        auto &region = wgOp.getPartitionRegions()[idx];
        auto &builder = builders[idx];
        Operation *terminator = region.front().getTerminator();
        builder.setInsertionPoint(terminator);
        Operation *newOp = builder.clone(*op, builder.mapping);
        mapRange(op->getResults(), newOp->getResults(), builder.mapping);
      }
    }
    for (Operation *op : llvm::reverse(opsToClone)) {
      if (op->getNumRegions() == 0)
        op->erase();
    }
  } else {
    for (Operation *op : opsToClone) {
      if (op == loop.getOperation())
        continue;

      SmallVector<size_t> targets = getTargetMmaPartitions(op);
      bool canClone = llvm::all_of(targets, [&](size_t idx) {
        return llvm::all_of(op->getOperands(), [&](Value operand) {
          return isAvailableInWarpGroup(operand, builders[idx].mapping);
        });
      });
      if (!canClone)
        continue;

      if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
        cloneIfOp(ifOp, builders, schedule,
                  llvm::ArrayRef<size_t>(targets));
      } else {
        for (size_t idx : targets) {
          if (idx >= wgOp.getPartitionRegions().size())
            continue;

          auto &region = wgOp.getPartitionRegions()[idx];
          auto &builder = builders[idx];
          Operation *terminator = region.front().getTerminator();
          builder.setInsertionPoint(terminator);
          Operation *newOp = builder.clone(*op, builder.mapping);
          mapRange(op->getResults(), newOp->getResults(), builder.mapping);
        }
      }

      if (!targets.empty()) {
        auto &mapping = builders[targets.front()].mapping;
        for (Value result : op->getResults()) {
          if (Value mapped = mapping.lookupOrNull(result))
            epilogueResultReplacements.emplace_back(result, mapped);
        }
      }
    }

    for (auto [original, replacement] : epilogueResultReplacements)
      original.replaceAllUsesWith(replacement);

    for (Operation *op : llvm::reverse(opsToClone)) {
      if (op == loop.getOperation())
        continue;
      if (llvm::any_of(op->getResults(),
                       [](Value result) { return !result.use_empty(); }))
        continue;
      if (op->getNumRegions() != 0) {
        op->dropAllReferences();
        op->erase();
      } else {
        eraseOpAndNested(op);
      }
    }
  }

  topBuilder.setInsertionPointAfter(wgOp);
  for (auto [i, result] : llvm::enumerate(loop.getResults())) {
    if (hcuWasp || result.use_empty() ||
        loopVarCategories[i] !=
            LoopVarCategory::TensorResultFromOtherPartition)
      continue;
    auto tensorType = cast<RankedTensorType>(result.getType());
    Value output =
        LocalLoadOp::create(topBuilder, tensorType, tensorResultAllocs[i]);
    LocalDeallocOp::create(topBuilder, tensorResultAllocs[i]);
    resultReplacements[i] = output;
  }

  for (auto [index, result] : llvm::enumerate(loop.getResults())) {
    if (result.use_empty())
      continue;
    if (loopVarCategories[index] ==
            LoopVarCategory::TensorResultFromOtherPartition ||
        isHcuTensorResult(index)) {
      result.replaceAllUsesWith(resultReplacements[index]);
      continue;
    }
    if (hcuWasp) {
      continue;
    }
    result.replaceAllUsesWith(resultReplacements[index]);
  }

  // Some ops in opsToErase might already have been erased as part of
  // opsToClone. Guard on getBlock() to avoid double-erasing.
  if (loop->getBlock())
    eraseOpAndNested(loop);
  for (Operation *op : llvm::reverse(opsToErase)) {
    if (op == loop || !op->getBlock())
      continue;
    if (llvm::any_of(op->getResults(),
                     [](Value result) { return !result.use_empty(); })) {
      continue;
    }
    eraseOpAndNested(op);
  }

  return success();
}
} // namespace mlir::triton::gpu::hcu

//===----------------------------------------------------------------------===//
// Pass Definition
//===----------------------------------------------------------------------===//

namespace mlir::triton::gpu {
#define GEN_PASS_DEF_TRITONGPUPARTITIONLOOPSHCU
#include "triton/Dialect/TritonGPU/Transforms/Passes.h.inc"
} // namespace mlir::triton::gpu

namespace {
struct PartitionLoops
    : triton::gpu::impl::TritonGPUPartitionLoopsHCUBase<PartitionLoops> {
  using TritonGPUPartitionLoopsHCUBase::TritonGPUPartitionLoopsHCUBase;

  void runOnOperation() override;
};
} // namespace

void PartitionLoops::runOnOperation() {
  // Collect for loops to warp specialize. This pass expects the loop to already
  // be scheduled.
  SmallVector<scf::ForOp> loops;
  getOperation().walk([&](scf::ForOp loop) {
    if (loop->hasAttrOfType<ArrayAttr>(kPartitionStagesAttrName))
      loops.push_back(loop);
  });

  auto mod = getOperation();
  for (scf::ForOp loop : loops) {
    if (failed(mlir::triton::gpu::hcu::partitionLoop(loop)))
      return signalPassFailure();
  }
}
