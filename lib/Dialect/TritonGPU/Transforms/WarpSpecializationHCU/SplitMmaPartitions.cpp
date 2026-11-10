// SplitMmaPartitions.cpp
//
// HCU-specific pass that refines the warp-specialization partitioning by
// splitting a single MMA partition into multiple partitions based on
// async task ids that were assigned by the data-partitioning pass.

#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"
#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Partition.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "WarpSpecialization/PartitionAttrs.h"

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;
namespace tta = mlir::triton::amdgpu;

namespace mlir::triton::gpu {
#define GEN_PASS_DEF_TRITONGPUSPLITMMAPARTITIONS
#include "triton/Dialect/TritonGPU/Transforms/Passes.h.inc"
} // namespace mlir::triton::gpu

namespace {

using AsyncTaskId = int;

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

static std::optional<int>
splitPartitionByAsyncTaskId(scf::ForOp loop, int partitionIdx,
                            SmallVector<Attribute> &stagesAttrs) {
  SmallVector<Operation *> partitionOps;
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (!hasPartition(&op))
      continue;
    auto ids = getPartitionIds(&op);
    if (ids.size() == 1 && ids[0] == partitionIdx)
      partitionOps.push_back(&op);
  }
  if (partitionOps.empty())
    return std::nullopt;

  DenseMap<AsyncTaskId, SmallVector<Operation *>> groupToOps;
  for (Operation *op : partitionOps)
    for (AsyncTaskId id : getAsyncTaskIds(op))
      groupToOps[id].push_back(op);
  if (groupToOps.size() != 2 || partitionIdx < 0 ||
      static_cast<size_t>(partitionIdx) >= stagesAttrs.size())
    return std::nullopt;

  SmallVector<AsyncTaskId> keys;
  for (auto &entry : groupToOps)
    keys.push_back(entry.first);
  llvm::sort(keys);
  AsyncTaskId keepKey = keys.front();
  AsyncTaskId moveKey = keys.back();
  Attribute stageAttr = stagesAttrs[partitionIdx];
  int newPartitionIdx = stagesAttrs.size();
  stagesAttrs.push_back(stageAttr);

  SetVector<Operation *> partitionOpSet(partitionOps.begin(),
                                         partitionOps.end());
  SmallVector<Operation *> sortedOps =
      topologicalSort(partitionOpSet).takeVector();
  DenseMap<Operation *, Operation *> origToMoveClone;

  for (Operation *op : sortedOps) {
    auto asyncIds = getAsyncTaskIds(op);
    bool inKeep = asyncIds.empty() || llvm::is_contained(asyncIds, keepKey);
    bool inMove = asyncIds.empty() || llvm::is_contained(asyncIds, moveKey);
    if (inKeep && !inMove)
      continue;
    if (!inKeep && inMove) {
      SetVector<int> ids;
      ids.insert(newPartitionIdx);
      setPartition(op, ids);
      for (OpOperand &operand : op->getOpOperands()) {
        Operation *def = operand.get().getDefiningOp();
        auto it = origToMoveClone.find(def);
        if (it != origToMoveClone.end())
          if (auto result = dyn_cast<OpResult>(operand.get()))
            operand.set(it->second->getResult(result.getResultNumber()));
      }
      continue;
    }

    OpBuilder builder(op->getContext());
    builder.setInsertionPointAfter(op);
    IRMapping mapping;
    for (OpOperand &operand : op->getOpOperands()) {
      Operation *def = operand.get().getDefiningOp();
      auto it = origToMoveClone.find(def);
      if (it != origToMoveClone.end())
        if (auto result = dyn_cast<OpResult>(operand.get()))
          mapping.map(operand.get(),
                      it->second->getResult(result.getResultNumber()));
    }
    Operation *clone = builder.clone(*op, mapping);
    SetVector<int> ids;
    ids.insert(newPartitionIdx);
    setPartition(clone, ids);
    origToMoveClone[op] = clone;
    for (auto [resultIndex, original] : llvm::enumerate(op->getResults())) {
      Value cloneResult = clone->getResult(resultIndex);
      for (OpOperand &use :
           llvm::make_early_inc_range(original.getUses())) {
        Operation *user = use.getOwner();
        if (origToMoveClone.contains(user)) {
          use.set(cloneResult);
          continue;
        }
        auto userIds = getAsyncTaskIds(user);
        if (llvm::is_contained(userIds, moveKey) &&
            !llvm::is_contained(userIds, keepKey))
          use.set(cloneResult);
      }
    }
  }

  for (Operation &opRef : loop.getBody()->without_terminator()) {
    Operation *op = &opRef;
    if (hasPartition(op))
      continue;
    auto asyncIds = getAsyncTaskIds(op);
    if (asyncIds.empty())
      continue;
    bool inKeep = llvm::is_contained(asyncIds, keepKey);
    bool inMove = llvm::is_contained(asyncIds, moveKey);
    if (!inKeep && !inMove)
      continue;
    SetVector<int> ids;
    ids.insert(inMove && !inKeep ? newPartitionIdx : partitionIdx);
    setPartition(op, ids);
    if (!inKeep || !inMove)
      continue;
    OpBuilder builder(op->getContext());
    builder.setInsertionPointAfter(op);
    Operation *clone = builder.clone(*op);
    SetVector<int> cloneIds;
    cloneIds.insert(newPartitionIdx);
    setPartition(clone, cloneIds);
    for (auto [resultIndex, original] : llvm::enumerate(op->getResults())) {
      Value cloneResult = clone->getResult(resultIndex);
      for (OpOperand &use :
           llvm::make_early_inc_range(original.getUses())) {
        Operation *user = use.getOwner();
        if (user == clone)
          continue;
        auto userIds = getAsyncTaskIds(user);
        if (llvm::is_contained(userIds, moveKey) &&
            !llvm::is_contained(userIds, keepKey))
          use.set(cloneResult);
      }
    }
  }
  return newPartitionIdx;
}

static bool isLoadLikePartition(ArrayRef<Operation *> ops) {
  if (llvm::any_of(ops, [](Operation *op) {
        return isa<DotOpInterface>(op);
      }))
    return false;
  return llvm::any_of(ops, [](Operation *op) {
    return isa<LoadOp, DescriptorLoadOp, LocalStoreOp,
               tta::MatrixLoadToLocalOp, ROCDL::HCUAbarrierTryWaitOp,
               ROCDL::HCUAbarrierArriveOp, ROCDL::HCUAbarrierSeqOp>(op);
  });
}

static bool hasProducerTaskSplit(ArrayRef<Operation *> ops) {
  DenseSet<AsyncTaskId> groups;
  for (Operation *op : ops) {
    if (!isa<LoadOp, DescriptorLoadOp, LocalStoreOp,
             tta::MatrixLoadToLocalOp>(op))
      continue;
    for (AsyncTaskId id : getAsyncTaskIds(op))
      groups.insert(id);
  }
  return groups.size() == 2;
}

// For each warp-specialized loop, split the MMA partition into multiple
// partitions according to async task ids. This prepares the IR so that the
// subsequent loop-partitioning pass can materialize separate warp-group
// branches per MMA consumer group.
struct SplitMmaPartitions
    : public mlir::triton::gpu::impl::TritonGPUSplitMmaPartitionsBase<
          SplitMmaPartitions> {
  using TritonGPUSplitMmaPartitionsBase<
      SplitMmaPartitions>::TritonGPUSplitMmaPartitionsBase;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    Builder b(mod.getContext());

    mod.walk([&](scf::ForOp loop) {
      auto stagesAttr =
          loop->getAttrOfType<ArrayAttr>(kPartitionStagesAttrName);
      if (!stagesAttr)
        return;

      SmallVector<int32_t> stages;
      stages.reserve(stagesAttr.size());
      for (Attribute a : stagesAttr) {
        auto ia = dyn_cast<IntegerAttr>(a);
        if (!ia)
          return;
        stages.push_back(static_cast<int32_t>(ia.getInt()));
      }
      SmallVector<Attribute> newStagesAttrs(stagesAttr.begin(),
                                            stagesAttr.end());
      DenseMap<int, SmallVector<Operation *>> opsPerPartition;
      for (Operation &op : loop.getBody()->without_terminator()) {
        if (!hasPartition(&op))
          continue;
        auto ids = getPartitionIds(&op);
        if (ids.size() != 1)
          continue;
        opsPerPartition[ids[0]].push_back(&op);
      }

      // Split the MMA partition by its async task ids.
      std::optional<int> mmaPartitionIdx;
      for (auto &kv : opsPerPartition) {
        for (Operation *op : kv.second) {
          if (isa<DotOpInterface>(op)) {
            if (mmaPartitionIdx && *mmaPartitionIdx != kv.first)
              return;
            mmaPartitionIdx = kv.first;
          }
        }
      }
      if (mmaPartitionIdx)
        splitPartitionByAsyncTaskId(loop, *mmaPartitionIdx, newStagesAttrs);

      opsPerPartition.clear();
      for (Operation &op : loop.getBody()->without_terminator()) {
        if (!hasPartition(&op))
          continue;
        auto ids = getPartitionIds(&op);
        if (ids.size() == 1)
          opsPerPartition[ids[0]].push_back(&op);
      }
      std::optional<int> loadPartitionIdx;
      for (auto &entry : opsPerPartition) {
        if (!isLoadLikePartition(entry.second) ||
            !hasProducerTaskSplit(entry.second))
          continue;
        loadPartitionIdx = entry.first;
        break;
      }
      if (loadPartitionIdx)
        splitPartitionByAsyncTaskId(loop, *loadPartitionIdx, newStagesAttrs);

      // Write back the updated stages.
      loop->setAttr(kPartitionStagesAttrName, b.getArrayAttr(newStagesAttrs));
    });
  }
};

} // namespace
