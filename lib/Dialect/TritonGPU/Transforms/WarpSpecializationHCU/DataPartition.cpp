// Modified by Hygon Information Technology Co., Ltd., 2026.
// This file implements the data partitioning logic used by the Warp
// Specialization pass for the HCU backend.  The goal is to split
// computations across the two MMA partitions that the hardware provides.
//
// The implementation includes utilities for tracking asynchronous task
// identifiers, propagating them through the def-use graph, and building a
// partitioning scheme that records how each operation should be duplicated
// or split.  The HCU-specific helpers are kept local to avoid symbol
// conflicts with the Hopper implementation.
//
//===----------------------------------------------------------------------===//

#include "mlir/Pass/Pass.h"
#include "mlir/Analysis/TopologicalSortUtils.h"
#include "TritonHCU/BufferLdsEncoding.h"
#include "TritonHCU/MlsGroup.h"
#include "TritonHCU/WaspSplitPlan.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Transforms/RegionUtils.h"
#include "triton/Analysis/Utility.h"
#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;
namespace ttng = mlir::triton::nvidia_gpu;
namespace tta = mlir::triton::amdgpu;
namespace hcuMls = mlir::triton::HCU;

namespace mlir {
  namespace hcu {
    // ------------------------------------------------------------------
    //  HCU-specific async task id helpers
    //
    // The Warp Specialization pass marks portions of the IR with an
    // "async_task_id" attribute to indicate which half of the MMA unit they
    // belong to.  The generic Hopper pipeline defines similar helpers, but we
    // replicate a minimal subset here in a nested namespace to avoid ODR
    // collisions when both pipelines are linked into the same binary.
    // ------------------------------------------------------------------

    typedef int AsyncTaskId;

    SmallVector<AsyncTaskId> getAsyncTaskIds(Operation *op) {
      (void)op;
      // For HCU WS data partition, always assume two async tasks {0, 1}
      // corresponding to the two MMA partitions.
      SmallVector<AsyncTaskId> asyncTaskIds = {0, 1};
      return asyncTaskIds;
    }

    SmallVector<AsyncTaskId> getAsyncTaskIdsFromAttr(Operation *op) {
      SmallVector<AsyncTaskId> ids;
      if (auto attr = op->getAttrOfType<DenseI32ArrayAttr>("async_task_id")) {
        for (AsyncTaskId id : attr.asArrayRef())
          if (ids.empty() || ids.back() != id)
            ids.push_back(id);
      }
      return ids;
    }

    bool hasAsyncTaskId(Operation *op, AsyncTaskId asyncTaskId) {
      return llvm::is_contained(hcu::getAsyncTaskIds(op), asyncTaskId);
    }

    void setAsyncTaskIds(Operation *op, ArrayRef<AsyncTaskId> asyncTaskIds) {
      if (asyncTaskIds.empty()) {
        op->removeAttr("async_task_id");
        return;
      }
      SmallVector<AsyncTaskId> sortedAsyncTaskIds(asyncTaskIds.begin(),
                                                  asyncTaskIds.end());
      sort(sortedAsyncTaskIds);
      op->setAttr("async_task_id",
                  DenseI32ArrayAttr::get(op->getContext(), sortedAsyncTaskIds));
    }

    void addAsyncTaskIds(Operation *op, ArrayRef<AsyncTaskId> asyncTasks) {
      auto asyncTasksVec = hcu::getAsyncTaskIds(op);
      DenseSet<AsyncTaskId> asyncTasksSet(asyncTasksVec.begin(),
                                          asyncTasksVec.end());
      for (auto a : asyncTasks) {
        if (!asyncTasksSet.contains(a))
          asyncTasksVec.push_back(a);
      }
    }

    // Local builder that automatically stamps created ops with async task ids.
    class OpBuilderWithAsyncTaskIds : public OpBuilder {
    public:
      OpBuilderWithAsyncTaskIds(MLIRContext *context) : OpBuilder(context) {}

      explicit OpBuilderWithAsyncTaskIds(Operation *op) : OpBuilder(op) {
        setAsyncTaskIdsFromOp(op);
      }

      void setAsynTaskIdsFromArray(ArrayRef<AsyncTaskId> newAsyncTaskIds) {
        asyncTaskIds.assign(newAsyncTaskIds.begin(), newAsyncTaskIds.end());
      }

      void setAsyncTaskIdsFromOp(Operation *op) {
        setAsynTaskIdsFromArray(getAsyncTaskIds(op));
      }

      template <typename OpTy, typename... Args>
      OpTy createWithAsyncTaskIds(Args &&...args) {
        OpTy op = OpTy::create(*this, std::forward<Args>(args)...);
        if (!asyncTaskIds.empty())
          setAsyncTaskIds(op, asyncTaskIds);
        return op;
      }

    private:
      SmallVector<AsyncTaskId> asyncTaskIds;
    };
  } // namespace hcu

  // Make AsyncTaskId directly visible as `mlir::AsyncTaskId` inside this file.
  using hcu::AsyncTaskId;

#define DEBUG_TYPE "tritongpu-data-partition"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

// Utility used by task-id propagation routines.  Returns true if every
// element of `subset` appears in `superset`.
static bool containsAll(const SmallVector<AsyncTaskId> &superset,
                        const SmallVector<AsyncTaskId> &subset) {
  for (AsyncTaskId id : subset) {
    if (!llvm::is_contained(superset, id))
      return false;
  }
  return true;
}

// Simple predicate to identify operations that represent control flow
// boundaries.  These ops are treated specially when propagating async task
// identifiers because they may be inserted/removed by canonicalization passes.
static bool isControlFlowOp(Operation *op) {
  return isa<ReturnOp, FuncOp, scf::YieldOp, scf::ForOp, scf::IfOp>(op);
}

// Walk the function and perform an iterative fix-up of async task ids.
//
// Backward propagation: if a user has a task id that its defining value
// doesn't, and the def is a pure arithmetic op, then give the def the
// missing id.  Forward propagation: if a value with a single use has task
// ids that the user doesn't, copy them into the user.  Special handling is
// required for scf::YieldOp and scf::IfOp as they may lose attributes during
// canonicalization.
static void fixTaskId(triton::FuncOp &funcOp) {
  bool changed = false;
  do {
    changed = false;
    funcOp.walk([&](Operation *op) {
      auto asyncTaskIds = hcu::getAsyncTaskIds(op);
      for (Value operand : op->getOperands()) {
        Operation *defOp = operand.getDefiningOp();
        if (!defOp)
          continue;
        // Do not update loads.
        if (isa<LoadOp, DescriptorLoadOp>(defOp))
          continue;
        auto defTaskIds = hcu::getAsyncTaskIds(defOp);
        // Backward propagation: ensure def covers op's task IDs.
        if (!containsAll(defTaskIds, asyncTaskIds)) {
          // Skip control flow ops.
          if (isa<scf::YieldOp, scf::ForOp, scf::IfOp>(op))
            continue;
          // Only propagate backward to arithmetic ops (e.g. constants).
          // Const ops with same value but different task ids can be folded.
          if (defOp->getDialect()->getNamespace() == "arith") {
            LLVM_DEBUG({
              LDBG("backward fixing taskId for");
              defOp->dump();
            });
            hcu::addAsyncTaskIds(defOp, asyncTaskIds);
            changed = true;
            LLVM_DEBUG({
              LDBG("resulting");
              defOp->dump();
            });
          }
        }

        // Forward propagation: ensure op covers def's task IDs
        if (operand.hasOneUse() && !containsAll(asyncTaskIds, defTaskIds)) {
          // YieldOp may lose task attribute during MLIR canonicalization.
          if (isa<scf::YieldOp, scf::IfOp>(op)) {
            LLVM_DEBUG({
              LDBG("forward fixing taskId for");
              defOp->dump();
            });
            hcu::addAsyncTaskIds(op, defTaskIds);
            changed = true;
            LLVM_DEBUG({
              LDBG("resulting");
              defOp->dump();
            });
          }
        }
      }
    });
  } while (changed);
}

// Represents a candidate partitioning of a region of the IR.  The scheme
// records which operations should be duplicated versus split, along with the
// dimension and operand for dot operations.  It also tracks values that need
// to be rematerialized in multiple partitions, and a set of ops to skip if
// rematerialization is not possible.
struct DataPartitionScheme {
  unsigned numPartitions = 0;
  bool producerSliced = false;
  // All operations that participate in this partitioning scheme.
  SetVector<Operation *> ops;
  // Which dimension to partition. For dot, dim 0 means along M dimension, 1
  // means along N dimension.
  DenseMap<Operation *, unsigned> opPartitionDims;
  // For dot, which operand to partition along opPartitionDims.
  DenseMap<Operation *, unsigned> dotPartitionOperand;
  // Ops that are rematerialized through both dimensions.
  DenseMap<Operation *, SetVector<unsigned>> rematerializedOps;
  // Ops should not be partitioned due to rematerialization.
  DenseSet<Operation *> opsToSkip;
  DenseMap<Operation *, Operation *> sharedMlsClones;

  // op with noOpPartitionDim will be duplicated instead of partitioned.
  // Use -2 to avoid conflict with Empty/Tombstone value.
  static const unsigned noOpPartitionDim = ~0U - 2;

  void append(DataPartitionScheme &other) {
    producerSliced = producerSliced || other.producerSliced;
    for (auto op : other.ops)
      ops.insert(op);
    for (auto op : other.opPartitionDims)
      opPartitionDims.insert(op);
    for (auto op : other.dotPartitionOperand)
      dotPartitionOperand.insert(op);
    for (auto &op : other.rematerializedOps)
      rematerializedOps.insert(op);
    for (auto op : other.opsToSkip)
      opsToSkip.insert(op);
    for (auto &op : other.sharedMlsClones)
      sharedMlsClones.insert(op);
  }

  bool partitionIsCompatible() { return true; }

  bool isValidPartitionDim(unsigned dim) const {
    return dim < numPartitions || dim == DataPartitionScheme::noOpPartitionDim;
  }

  unsigned flipPartitionDim(unsigned dim) const {
    if (dim == DataPartitionScheme::noOpPartitionDim)
      return dim;
    return numPartitions - 1 - dim;
  }

  bool isPartitioned(Operation *op) const {
    return opPartitionDims.contains(op) || rematerializedOps.contains(op);
  }

  bool isSkipped(Operation *op) const { return opsToSkip.contains(op); }

  void undoPartition(Operation *op) {
    if (opPartitionDims.contains(op)) {
      opPartitionDims.erase(op);
      ops.remove(op);
      opsToSkip.insert(op);
    }
  }

  void dump() const {
    LDBG("=================== DataPartitionScheme ====================");
    LDBG(" numPartitions " << numPartitions);
    LDBG(" ops to partition:");
    for (auto &op : ops) {
      std::string operand;
      if (dotPartitionOperand.contains(op)) {
        operand = "operand " + std::to_string(dotPartitionOperand.at(op));
      }
      assert(opPartitionDims.contains(op) && "missing partition dim");
      LDBG(" dim " << opPartitionDims.at(op) << " " << operand);
      op->dump();
    }
    LDBG("\n");
    if (!rematerializedOps.empty()) {
      LDBG(" ops to rematerialize\n");
      for (auto &op : rematerializedOps) {
        op.first->dump();
        LDBG(" along dim ");
        for (auto &dim : op.second) {
          LDBG(dim << " ");
        }
      }
      LDBG("\n");
    }

    if (!opsToSkip.empty()) {
      LDBG(" ops to skip\n");
      for (auto &op : opsToSkip)
        op->dump();
      LDBG("\n");
    }

    LDBG("===========================================================");
  };
};

static SmallVector<int64_t> getShape(Type type) {
  if (auto descType = dyn_cast<MemDescType>(type))
    return {descType.getShape().begin(), descType.getShape().end()};
  else if (auto tensorType = dyn_cast<RankedTensorType>(type))
    return {tensorType.getShape().begin(), tensorType.getShape().end()};
  else if (auto tensorDescType = dyn_cast<TensorDescType>(type))
    return {tensorDescType.getBlockType().getShape().begin(),
            tensorDescType.getBlockType().getShape().end()};
  else if (auto ptrType = dyn_cast<PointerType>(type))
    return getShape(ptrType.getPointeeType());
  return {};
}

static SmallVector<int64_t> getShape(Value v) { return getShape(v.getType()); }

static Attribute repairMfmaEncodingForShape(Attribute encoding,
                                            ArrayRef<int64_t> shape) {
  if (!encoding)
    return encoding;
  auto mfma = dyn_cast<AMDMfmaEncodingAttr>(encoding);
  if (mfma) {
    SmallVector<unsigned> tiles(mfma.getTilesPerWarp().begin(),
                                mfma.getTilesPerWarp().end());
    auto warps = mfma.getWarpsPerCTA();
    auto instr = mfma.getInstrShape();
    bool changed = false;
    unsigned dims = std::min<unsigned>(
        {static_cast<unsigned>(shape.size()),
         static_cast<unsigned>(tiles.size()),
         static_cast<unsigned>(warps.size()),
         static_cast<unsigned>(instr.size())});
    for (unsigned dim = 0; dim < dims; ++dim) {
      if (tiles[dim] <= 1 || shape[dim] <= 0)
        continue;
      int64_t perTile = static_cast<int64_t>(warps[dim]) * instr[dim];
      if (perTile <= 0 || shape[dim] % perTile != 0)
        continue;
      unsigned neededTiles = static_cast<unsigned>(shape[dim] / perTile);
      if (neededTiles >= 1 && neededTiles < tiles[dim] &&
          tiles[dim] % neededTiles == 0) {
        tiles[dim] = neededTiles;
        changed = true;
      }
    }
    if (!changed)
      return encoding;
    return AMDMfmaEncodingAttr::get(
        mfma.getContext(), mfma.getVersion(), mfma.getWarpsPerCTA(),
        mfma.getInstrShape(), mfma.getIsTransposed(), mfma.getCGALayout(),
        tiles, mfma.getElementBitWidth(), mfma.getMmacLayout());
  }
  if (auto slice = dyn_cast<SliceEncodingAttr>(encoding)) {
    auto parent = dyn_cast<AMDMfmaEncodingAttr>(slice.getParent());
    if (!parent)
      return encoding;
    unsigned parentRank = parent.getWarpsPerCTA().size();
    SmallVector<int64_t> parentShape(parentRank, 1);
    auto warps = parent.getWarpsPerCTA();
    auto tiles = parent.getTilesPerWarp();
    auto instr = parent.getInstrShape();
    for (unsigned dim = 0; dim < parentRank; ++dim)
      parentShape[dim] =
          static_cast<int64_t>(warps[dim]) * tiles[dim] * instr[dim];
    unsigned sliceDim = slice.getDim();
    for (unsigned parentDim = 0, shapeDim = 0; parentDim < parentRank;
         ++parentDim) {
      if (parentDim == sliceDim)
        continue;
      if (shapeDim < shape.size())
        parentShape[parentDim] = shape[shapeDim++];
    }
    Attribute newParent = repairMfmaEncodingForShape(parent, parentShape);
    if (newParent == Attribute(parent))
      return encoding;
    return SliceEncodingAttr::get(slice.getContext(), slice.getDim(),
                                  cast<DistributedEncodingTrait>(newParent));
  }
  if (auto dot = dyn_cast<DotOperandEncodingAttr>(encoding)) {
    auto parent = dyn_cast<AMDMfmaEncodingAttr>(dot.getParent());
    if (!parent || shape.size() < 2)
      return encoding;
    unsigned nonK = dot.getOpIdx() == 0 ? 0 : 1;
    auto warps = parent.getWarpsPerCTA();
    auto tiles = parent.getTilesPerWarp();
    auto instr = parent.getInstrShape();
    SmallVector<int64_t> parentShape(warps.size(), 1);
    for (unsigned dim = 0;
         dim < warps.size() && dim < tiles.size() && dim < instr.size();
         ++dim)
      parentShape[dim] =
          static_cast<int64_t>(warps[dim]) * tiles[dim] * instr[dim];
    parentShape[nonK] = shape[nonK];
    Attribute newParent = repairMfmaEncodingForShape(parent, parentShape);
    if (newParent == Attribute(dot.getParent()))
      return encoding;
    return DotOperandEncodingAttr::get(
        dot.getContext(), dot.getOpIdx(), newParent, dot.getKWidth(),
        dot.getMlsScaledExt());
  }
  return encoding;
}

static void setRankedTensorEncoding(Value value, Attribute encoding) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type || encoding == type.getEncoding())
    return;
  auto newType =
      RankedTensorType::get(type.getShape(), type.getElementType(), encoding);
  if (auto constant = value.getDefiningOp<arith::ConstantOp>()) {
    if (auto dense = dyn_cast<DenseElementsAttr>(constant.getValueAttr())) {
      constant.setValueAttr(
          DenseElementsAttr::get(newType, dense.getSplatValue<Attribute>()));
      constant.getResult().setType(newType);
      return;
    }
  }
  value.setType(newType);
}

static void syncMfmaFamilyEncodings(triton::FuncOp funcOp) {
  SmallVector<AMDMfmaEncodingAttr> targetMfmas;
  auto sameMfmaFamily = [](AMDMfmaEncodingAttr lhs,
                           AMDMfmaEncodingAttr rhs) {
    return lhs.getVersion() == rhs.getVersion() &&
           lhs.getWarpsPerCTA() == rhs.getWarpsPerCTA() &&
           lhs.getInstrShape() == rhs.getInstrShape() &&
           lhs.getIsTransposed() == rhs.getIsTransposed() &&
           lhs.getCGALayout() == rhs.getCGALayout() &&
           lhs.getElementBitWidth() == rhs.getElementBitWidth() &&
           lhs.getMmacLayout() == rhs.getMmacLayout();
  };
  auto findTarget = [&](AMDMfmaEncodingAttr encoding) {
    for (auto target : targetMfmas)
      if (sameMfmaFamily(encoding, target))
        return target;
    return AMDMfmaEncodingAttr();
  };

  funcOp.walk([&](Operation *op) {
    if (!isa<DotOpInterface>(op) || op->getNumOperands() < 3 ||
        op->getNumResults() == 0)
      return;
    auto resultType =
        dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!resultType ||
        !isa<AMDMfmaEncodingAttr>(resultType.getEncoding()))
      return;
    auto repaired = cast<AMDMfmaEncodingAttr>(
        repairMfmaEncodingForShape(resultType.getEncoding(),
                                   resultType.getShape()));
    setRankedTensorEncoding(op->getResult(0), repaired);
    Value accumulator = op->getOperand(2);
    setRankedTensorEncoding(accumulator, repaired);
    if (auto blockArg = dyn_cast<BlockArgument>(accumulator)) {
      if (auto forOp =
              dyn_cast<scf::ForOp>(blockArg.getOwner()->getParentOp())) {
        unsigned argNumber = blockArg.getArgNumber();
        if (argNumber >= 1 && argNumber - 1 < forOp.getInitArgs().size()) {
          unsigned resultIndex = argNumber - 1;
          setRankedTensorEncoding(forOp.getInitArgs()[resultIndex], repaired);
          setRankedTensorEncoding(forOp.getResult(resultIndex), repaired);
        }
      }
    } else if (auto def = accumulator.getDefiningOp()) {
      if (isa<ConvertLayoutOp>(def) && def->getNumOperands() == 1) {
        Value source = def->getOperand(0);
        auto sourceType = dyn_cast<RankedTensorType>(source.getType());
        if (sourceType &&
            isa<AMDMfmaEncodingAttr>(sourceType.getEncoding()))
          setRankedTensorEncoding(source, repaired);
      }
    }

    if (isa<triton::DotScaledOp>(op)) {
      auto mfma = repaired;
      SmallVector<unsigned> tiles(mfma.getTilesPerWarp());
      for (unsigned side : {0u, 1u}) {
        auto load = op->getOperand(side).getDefiningOp<LocalLoadOp>();
        if (!load)
          continue;
        auto shared = dyn_cast<HCUMlsSharedEncodingAttr>(
            load.getSrc().getType().getEncoding());
        if (!shared)
          continue;
        unsigned nonK = side;
        unsigned k = 1 - side;
        auto tile = shared.getMlsTile();
        auto mlsInsn = hcuMls::MlsInsn::selectOrGetMlsInsn(
            tile[nonK], tile[k], shared.getElemBitWidth(),
            static_cast<MlsElemBitTyKind>(shared.getElemBitTyKind()), side,
            shared.getOrder()[0] == k, shared.getVersion(),
            static_cast<hcuMls::MlsInterleaveKind>(shared.getAlt2Kind()));
        if (failed(mlsInsn))
          continue;
        unsigned instrSize = mfma.getInstrShape()[side];
        unsigned readSize =
            mlsInsn->getDsReadMatrixInsnAttr().instrShape[nonK];
        unsigned minTiles = llvm::divideCeil(readSize, instrSize);
        unsigned maxTiles = tile[nonK] / instrSize;
        tiles[side] = std::clamp(tiles[side], minTiles, maxTiles);
      }
      repaired = AMDMfmaEncodingAttr::get(
          mfma.getContext(), mfma.getVersion(), mfma.getWarpsPerCTA(),
          mfma.getInstrShape(), mfma.getIsTransposed(), mfma.getCGALayout(),
          tiles, mfma.getElementBitWidth(), mfma.getMmacLayout());
      setRankedTensorEncoding(op->getResult(0), repaired);
      setRankedTensorEncoding(accumulator, repaired);
    }
    if (!findTarget(repaired))
      targetMfmas.push_back(repaired);

    for (unsigned operandIndex : {0u, 1u}) {
      Value operand = op->getOperand(operandIndex);
      auto operandType = dyn_cast<RankedTensorType>(operand.getType());
      if (!operandType)
        continue;
      auto dotEncoding =
          dyn_cast<DotOperandEncodingAttr>(operandType.getEncoding());
      if (!dotEncoding)
        continue;
      setRankedTensorEncoding(
          operand,
          DotOperandEncodingAttr::get(
              dotEncoding.getContext(), dotEncoding.getOpIdx(), repaired,
              dotEncoding.getKWidth(), dotEncoding.getMlsScaledExt()));
    }
  });

  if (targetMfmas.empty())
    return;

  auto rewriteEncoding = [&](Attribute encoding) -> Attribute {
    if (auto mfma = dyn_cast<AMDMfmaEncodingAttr>(encoding)) {
      auto target = findTarget(mfma);
      return target ? Attribute(target) : encoding;
    }
    if (auto slice = dyn_cast<SliceEncodingAttr>(encoding)) {
      auto parent = dyn_cast<AMDMfmaEncodingAttr>(slice.getParent());
      auto target = parent ? findTarget(parent) : AMDMfmaEncodingAttr();
      if (!target)
        return encoding;
      return SliceEncodingAttr::get(slice.getContext(), slice.getDim(),
                                    cast<DistributedEncodingTrait>(target));
    }
    if (auto dot = dyn_cast<DotOperandEncodingAttr>(encoding)) {
      auto parent = dyn_cast<AMDMfmaEncodingAttr>(dot.getParent());
      auto target = parent ? findTarget(parent) : AMDMfmaEncodingAttr();
      if (!target)
        return encoding;
      return DotOperandEncodingAttr::get(
          dot.getContext(), dot.getOpIdx(), target, dot.getKWidth(),
          dot.getMlsScaledExt());
    }
    return encoding;
  };

  funcOp.walk([&](Operation *op) {
    auto rewriteValue = [&](Value value) {
      auto type = dyn_cast<RankedTensorType>(value.getType());
      if (!type || !type.getEncoding())
        return;
      setRankedTensorEncoding(value, rewriteEncoding(type.getEncoding()));
    };
    for (Value result : op->getResults())
      rewriteValue(result);
    if (auto forOp = dyn_cast<scf::ForOp>(op))
      for (Value arg : forOp.getRegionIterArgs())
        rewriteValue(arg);
  });
}

static bool mlsTileFitsShape(ArrayRef<unsigned> tile, ArrayRef<int64_t> shape,
                             unsigned numWarps) {
  if (tile.size() != 2 || shape.size() < 2)
    return false;
  auto matrixShape = shape.take_back(2);
  int64_t tileElems = 1;
  int64_t shapeElems = 1;
  for (unsigned i = 0; i < 2; ++i) {
    if (tile[i] == 0 || matrixShape[i] <= 0 ||
        matrixShape[i] % tile[i] != 0)
      return false;
    tileElems *= tile[i];
    shapeElems *= matrixShape[i];
  }
  return tileElems * static_cast<int64_t>(numWarps) <= shapeElems;
}

static SmallVector<unsigned>
warpsPerCTAMatrixLoad(ArrayRef<int64_t> shape, ArrayRef<unsigned> shapePerWarp,
                      ArrayRef<unsigned> order, unsigned numWarps) {
  unsigned rank = shape.size();
  SmallVector<unsigned> warpsPerCTA(rank, 1);
  if (rank == 0 || order.size() != rank || numWarps == 0)
    return warpsPerCTA;

  unsigned remainingWarps = numWarps;
  unsigned previousWarps = 1;
  for (unsigned dim = 0; dim + 1 < rank; ++dim) {
    unsigned axis = order[dim];
    unsigned maxWarpsInDim =
        std::max<unsigned>(1, static_cast<unsigned>(shape[axis]) /
                                  shapePerWarp[axis]);
    warpsPerCTA[axis] =
        std::clamp<unsigned>(remainingWarps, 1, maxWarpsInDim);
    remainingWarps /= warpsPerCTA[axis];
    previousWarps *= warpsPerCTA[axis];
  }
  warpsPerCTA[order[rank - 1]] =
      std::max<unsigned>(1, numWarps / previousWarps);
  return warpsPerCTA;
}

static bool opIdxKMajor(unsigned opIdx, ArrayRef<unsigned> order) {
  if (order.size() < 2)
    return opIdx == 0;
  return opIdx == 0 ? order[0] == 1 : order[0] == 0;
}

static SmallVector<unsigned>
reselectMlsTileForShape(unsigned opIdx, bool kMajor, unsigned bitwidth,
                        MlsElemBitTyKind elemBitTyKind, unsigned version,
                        ArrayRef<int64_t> shape, unsigned numWarps,
                        ArrayRef<unsigned> fallbackTile) {
  auto candidates = hcuMls::MlsInsn::getMlsElemsTileCandidates(
      opIdx, kMajor, bitwidth, elemBitTyKind, version,
      hcuMls::MlsInterleaveKind::InterleaveNone);
  for (int index = static_cast<int>(candidates.size()) - 1; index >= 0;
       --index) {
    unsigned nonKTile = candidates[index].first;
    unsigned kTile = candidates[index].second;
    SmallVector<unsigned> tile =
        opIdx == 0 ? SmallVector<unsigned>{nonKTile, kTile}
                   : SmallVector<unsigned>{kTile, nonKTile};
    SmallVector<unsigned> storageTile = tile;
    if (elemBitTyKind != MlsElemBitTyKind::None) {
      auto instruction = hcuMls::MlsInsn::selectOrGetMlsInsn(
          nonKTile, kTile, bitwidth, elemBitTyKind, opIdx, kMajor, version,
          hcuMls::MlsInterleaveKind::InterleaveNone);
      if (failed(instruction))
        continue;
      storageTile =
          instruction->getMlsTile(hcuMls::MlsTileKind::Shared);
    }
    if (mlsTileFitsShape(storageTile, shape, numWarps))
      return tile;
  }
  return SmallVector<unsigned>(fallbackTile.begin(), fallbackTile.end());
}

static MemDescType retypeMlsMemDesc(MemDescType memTy,
                                    ArrayRef<int64_t> shape,
                                    unsigned numWarpsForTile) {
  Attribute encoding = memTy.getEncoding();
  if (auto shared = dyn_cast_or_null<HCUMlsSharedEncodingAttr>(encoding)) {
    SmallVector<int64_t> matrixShape;
    if (shape.size() >= 2)
      matrixShape.assign(shape.end() - 2, shape.end());
    SmallVector<unsigned> mlsTile(shared.getMlsTile().begin(),
                                  shared.getMlsTile().end());
    if (matrixShape.size() == 2 && mlsTile.size() == 2 &&
        !mlsTileFitsShape(mlsTile, matrixShape, numWarpsForTile)) {
      SmallVector<unsigned> order(shared.getOrder().begin(),
                                  shared.getOrder().end());
      mlsTile = reselectMlsTileForShape(
          shared.getOpIdx(), opIdxKMajor(shared.getOpIdx(), order),
          shared.getElemBitWidth(),
          static_cast<MlsElemBitTyKind>(shared.getElemBitTyKind()),
          shared.getVersion(), matrixShape, numWarpsForTile, mlsTile);
    }
    encoding = HCUMlsSharedEncodingAttr::get(
        memTy.getContext(), shared.getOpIdx(), mlsTile,
        shared.getElemBitWidth(), shared.getElemBitTyKind(),
        shared.getAlt2Kind(), shared.getVersion(), shared.getOrder(),
        shared.getCGALayout());
  }
  return MemDescType::get(shape, memTy.getElementType(), encoding,
                          memTy.getMemorySpace(), memTy.getMutableMemory());
}

static bool getBackwardSliceToPartition(Value v,
                                        DataPartitionScheme &partitionScheme,
                                        unsigned currentDim);

static bool isMlsProducerOp(Operation *op) {
  return isa<tta::MatrixLoadToLocalOp>(op);
}

static bool isMlsSharedValue(Value value) {
  auto memDescType = dyn_cast<MemDescType>(value.getType());
  return memDescType &&
         isa<HCUMlsSharedEncodingAttr>(memDescType.getEncoding());
}

static bool trackMlsProducerChain(Value dest,
                                  DataPartitionScheme &partitionScheme,
                                  unsigned currentDim);

static bool trackLocalStoreProducerChain(
    Value dest, DataPartitionScheme &partitionScheme, unsigned currentDim);

static bool trackMlsProducerChain(Value dest,
                                  DataPartitionScheme &partitionScheme,
                                  unsigned currentDim) {
  for (Operation *user : dest.getUsers()) {
    auto mlsOp = dyn_cast<tta::MatrixLoadToLocalOp>(user);
    if (!mlsOp)
      continue;
    auto it = partitionScheme.opPartitionDims.find(user);
    if (it != partitionScheme.opPartitionDims.end()) {
      if (it->second != currentDim)
        return false;
    } else {
      partitionScheme.ops.insert(user);
      partitionScheme.opPartitionDims[user] = currentDim;
    }
    for (Operation *commitUser : user->getUsers()) {
      auto commit = dyn_cast<AsyncCommitGroupOp>(commitUser);
      if (!commit)
        continue;
      partitionScheme.ops.insert(commit);
      partitionScheme.opPartitionDims[commit] = currentDim;
      for (Operation *waitUser : commit->getUsers()) {
        if (isa<AsyncWaitOp>(waitUser)) {
          partitionScheme.ops.insert(waitUser);
          partitionScheme.opPartitionDims[waitUser] = currentDim;
        }
      }
    }
    if (!getBackwardSliceToPartition(mlsOp.getBase(), partitionScheme,
                                     currentDim))
      return false;
    for (Value index : mlsOp.getIndices())
      if (!getBackwardSliceToPartition(index, partitionScheme, currentDim))
        return false;
  }
  return true;
}

static bool trackLocalStoreProducerChain(
    Value dest, DataPartitionScheme &partitionScheme, unsigned currentDim) {
  for (Operation *user : dest.getUsers()) {
    auto storeOp = dyn_cast<LocalStoreOp>(user);
    if (!storeOp)
      continue;
    auto it = partitionScheme.opPartitionDims.find(storeOp);
    if (it != partitionScheme.opPartitionDims.end()) {
      if (it->second != currentDim)
        return false;
    } else {
      partitionScheme.ops.insert(storeOp);
      partitionScheme.opPartitionDims[storeOp] = currentDim;
    }
    if (!getBackwardSliceToPartition(storeOp.getSrc(), partitionScheme,
                                     currentDim))
      return false;
  }
  return true;
}

static bool needToSlice(Value v, unsigned dim, int size) {
  auto shape = getShape(v);
  if (shape.empty())
    return false;
  if (dim == DataPartitionScheme::noOpPartitionDim)
    return true;
  return shape.size() > dim && shape[dim] > size;
}

static bool isPureTensorOp(Operation *op) {
  return op->getNumRegions() == 0 && op->getNumResults() == 1 &&
         isa<RankedTensorType>(op->getResult(0).getType()) &&
         isMemoryEffectFree(op);
}

// Duplicate the op for different partition dims.
static bool rematerializeOp(Operation *op, DataPartitionScheme &partitionScheme,
                            unsigned currentDim) {
  // Bail out if op is already rematerialized.
  if (partitionScheme.rematerializedOps.contains(op)) {
    partitionScheme.rematerializedOps[op].insert(currentDim);
    return true;
  }

  if (isa<LocalAllocOp, arith::ConstantOp>(op) || isPureTensorOp(op)) {
    // assert op has a conflicting partition dim.
    auto existingDim = partitionScheme.opPartitionDims[op];
    assert(existingDim != currentDim && "op has no conflicting partition dim");
    partitionScheme.rematerializedOps[op].insert(existingDim);
    partitionScheme.rematerializedOps[op].insert(currentDim);
    if (!isPureTensorOp(op)) {
      // Undo the partition of the dependency ops in the backward slice.
      SetVector<Operation *> slice;
      BackwardSliceOptions opt;
      opt.omitBlockArguments = true;
      (void)getBackwardSlice(op, &slice);
      for (auto depOp : slice)
        partitionScheme.undoPartition(depOp);
    }
    return true;
  }
  return false;
}

static bool getBackwardSliceToPartition(Value v,
                                        DataPartitionScheme &partitionScheme,
                                        unsigned currentDim) {
  assert(partitionScheme.isValidPartitionDim(currentDim) && "invalid dim");
  if (!needToSlice(v, currentDim, partitionScheme.numPartitions))
    return true;
  if (auto op = v.getDefiningOp()) {
    // Keep the first partition dimension for the op itself. Pure tensor
    // computations can be rematerialized along another path, whose operands
    // still need to be visited with that path's dimension.
    if (!partitionScheme.ops.insert(op)) {
      if (isControlFlowOp(op) ||
          partitionScheme.opPartitionDims[op] == currentDim ||
          (partitionScheme.rematerializedOps.contains(op) &&
           partitionScheme.rematerializedOps[op].contains(currentDim)))
        return true;
      if (!rematerializeOp(op, partitionScheme, currentDim)) {
        LLVM_DEBUG({
          LDBG("incompatible partitioning during backwards:");
          LDBG("dim " << currentDim);
          op->dump();
        });
        return false;
      }
      if (!isPureTensorOp(op))
        return true;
    } else {
      partitionScheme.opPartitionDims[op] = currentDim;
    }

    // Flip dim when op is trans
    if (isa<TransOp, MemDescTransOp>(op))
      currentDim = partitionScheme.flipPartitionDim(currentDim);

    if (auto expandDimsOp = dyn_cast<ExpandDimsOp>(op);
        expandDimsOp &&
        currentDim != DataPartitionScheme::noOpPartitionDim) {
      // currentDim is the dim after expansion.
      assert(expandDimsOp.getAxis() != currentDim &&
             "expanded dim always has shape 1");
      // Parition along currentDim - 1 for ExpandDimsOp.
      if (expandDimsOp.getAxis() < currentDim)
        currentDim--;
    }

    // Recusively process operands backwards.
    if (op->hasTrait<OpTrait::Elementwise>() ||
        isa<arith::ConstantOp, arith::ExtSIOp, arith::ExtUIOp, arith::ExtFOp,
            BroadcastOp, ExpandDimsOp, MakeRangeOp, SplatOp, ConvertLayoutOp,
            LoadOp, TransOp, MemDescTransOp,
            AtomicRMWOp, triton::AddPtrOp, DescriptorLoadOp,
            LocalLoadOp, AsyncCommitGroupOp, AsyncWaitOp,
            nvidia_gpu::TMEMAllocOp, nvidia_gpu::TMEMLoadOp, FpToFpOp>(op)) {
      for (Value operand : op->getOperands())
        if (!getBackwardSliceToPartition(operand, partitionScheme, currentDim))
          return false;
    } else if (isa<triton::gpu::LocalStoreOp>(op)) {
      for (Value operand : op->getOperands())
        if (!getBackwardSliceToPartition(operand, partitionScheme, currentDim))
          return false;
    } else if (auto mlsOp = dyn_cast<tta::MatrixLoadToLocalOp>(op)) {
      if (!getBackwardSliceToPartition(mlsOp.getDest(), partitionScheme,
                                       currentDim) ||
          !getBackwardSliceToPartition(mlsOp.getBase(), partitionScheme,
                                       currentDim))
        return false;
      for (Value index : mlsOp.getIndices())
        if (!getBackwardSliceToPartition(index, partitionScheme, currentDim))
          return false;
      for (Value shape : mlsOp.getShape())
        if (!getBackwardSliceToPartition(shape, partitionScheme, currentDim))
          return false;
      for (Value stride : mlsOp.getStrides())
        if (!getBackwardSliceToPartition(stride, partitionScheme, currentDim))
          return false;
    } else if (isa<MemDescIndexOp>(op)) {
      unsigned parentDim =
          currentDim == DataPartitionScheme::noOpPartitionDim
              ? currentDim
              : currentDim + 1;
      for (Value operand : op->getOperands())
        if (!getBackwardSliceToPartition(operand, partitionScheme, parentDim))
          return false;
      if (isMlsSharedValue(op->getResult(0))) {
        if (!trackMlsProducerChain(op->getResult(0), partitionScheme,
                                   currentDim))
          return false;
      } else if (partitionScheme.producerSliced &&
                 !trackLocalStoreProducerChain(op->getResult(0),
                                               partitionScheme, currentDim)) {
        return false;
      }
    } else if (auto dotOp = dyn_cast<DotOpInterface>(op)) {
      unsigned operandDim = currentDim == 0 ? 0 : 1;
      partitionScheme.dotPartitionOperand[dotOp] = operandDim;
      if (!getBackwardSliceToPartition(dotOp->getOperand(operandDim),
                                       partitionScheme, currentDim))
        return false;
      unsigned otherOperandDim = 1 - operandDim;
      if (!getBackwardSliceToPartition(
              dotOp->getOperand(otherOperandDim), partitionScheme,
              DataPartitionScheme::noOpPartitionDim))
        return false;
      if (!getBackwardSliceToPartition(dotOp->getOperand(2), partitionScheme,
                                       currentDim))
        return false;
      if (auto scaled = dyn_cast<triton::DotScaledOp>(op)) {
        // Both scale tensors use [M or N, K/32], irrespective of the
        // corresponding matrix operand's K packing or orientation.
        for (auto [side, scale] : llvm::enumerate(
                 SmallVector<Value>{scaled.getAScale(), scaled.getBScale()}))
          if (scale && (side == currentDim || partitionScheme.producerSliced) &&
              !getBackwardSliceToPartition(
                  scale, partitionScheme,
                  side == currentDim ? 0
                                     : DataPartitionScheme::noOpPartitionDim))
            return false;
      }
    } else if (isa<ttng::ReinterpretTensorDescOp, MakeTensorDescOp>(op)) {
      return true;
    } else if (auto allocOp = dyn_cast<triton::gpu::LocalAllocOp>(op)) {
      if (partitionScheme.producerSliced && !allocOp.getSrc()) {
        for (Operation *user : allocOp->getUsers()) {
          if (isa<triton::gpu::LocalDeallocOp>(user)) {
            partitionScheme.ops.insert(user);
            partitionScheme.opPartitionDims[user] =
                DataPartitionScheme::noOpPartitionDim;
          }
        }
      }
      // Recurse into the source operand so that the data chain feeding the
      // allocation (e.g. truncf -> exp2 -> ... -> dot) is also partitioned.
      // Without this, the original full-width chain stays alive because the
      // local_alloc still references it.
      if (allocOp.getSrc())
        if (!getBackwardSliceToPartition(allocOp.getSrc(), partitionScheme,
                                         currentDim))
          return false;
      if (partitionScheme.producerSliced && !allocOp.getSrc() &&
          !trackMlsProducerChain(allocOp.getResult(), partitionScheme,
                                 currentDim))
        return false;
      return true;
    } else if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
      // track yield value
      // find result index of v
      unsigned resultIndex = 0;
      for (int i = 0; i < op->getNumResults(); ++i) {
        if (op->getResult(i) == v) {
          resultIndex = i;
          break;
        }
      }
      partitionScheme.ops.insert(ifOp.thenYield());
      partitionScheme.opPartitionDims[ifOp.thenYield()] = currentDim;
      partitionScheme.ops.insert(ifOp.elseYield());
      partitionScheme.opPartitionDims[ifOp.elseYield()] = currentDim;
      auto thenYieldArg = ifOp.thenYield().getOperand(resultIndex);
      auto elseYieldArg = ifOp.elseYield().getOperand(resultIndex);
      if (getBackwardSliceToPartition(thenYieldArg, partitionScheme,
                                      currentDim))
        return false;
      if (!getBackwardSliceToPartition(elseYieldArg, partitionScheme,
                                       currentDim))
        return false;
    } else {
      llvm_unreachable("Unexpected op");
    }
  } else {
    assert(isa<BlockArgument>(v) && "value is not an operation or block ");
    auto bbArg = cast<BlockArgument>(v);
    Operation *bbAargOwner = bbArg.getOwner()->getParentOp();
    if (auto forOp = dyn_cast<scf::ForOp>(bbAargOwner)) {
      // Make sure the forOp itself participates in the partition scheme so that
      // it can be sliced later.
      if (!partitionScheme.ops.insert(forOp)) {
        if (!isControlFlowOp(forOp) &&
            partitionScheme.opPartitionDims[forOp] != currentDim) {
          LLVM_DEBUG({
            LDBG("incompatible partitioning for forOp during backwards:");
            LDBG("dim " << currentDim);
            forOp->dump();
          });
          return false;
        }
      }
      partitionScheme.opPartitionDims[forOp] = currentDim;
      if (bbArg.getArgNumber() == 0)
        return true;
      // track initial value
      auto initArg = forOp.getInitArgs()[bbArg.getArgNumber() - 1];
      if (!getBackwardSliceToPartition(initArg, partitionScheme, currentDim))
        return false;
      // track yield value
      auto yieldArg = forOp.getYieldedValues()[bbArg.getArgNumber() - 1];
      if (!getBackwardSliceToPartition(yieldArg, partitionScheme, currentDim))
        return false;
    }
  }

  return true;
};

// Return false if the partition is not possible.
static bool getForwardSliceToPartition(Value v,
                                       DataPartitionScheme &partitionScheme,
                                       unsigned currentDim,
                                       DenseSet<Value> &seen) {
  assert(partitionScheme.isValidPartitionDim(currentDim) && "invalid dim");
  if (!seen.insert(v).second)
    return true;
  if (!needToSlice(v, currentDim, partitionScheme.numPartitions))
    return true;

  // Recusively process operands forwards.
  unsigned originalDim = currentDim;
  for (Operation *depOp : v.getUsers()) {
    currentDim = originalDim;
    // Flip dim when op is trans
    if (isa<TransOp, MemDescTransOp>(depOp))
      currentDim = partitionScheme.flipPartitionDim(currentDim);

    // Check dim compatibility
    if (!partitionScheme.ops.insert(depOp)) {
      if (!isControlFlowOp(depOp) &&
          partitionScheme.opPartitionDims[depOp] != currentDim) {
        LLVM_DEBUG({
          LDBG("incompatible partitioning during forwards:");
          depOp->dump();
        });
        return false;
      }
      // YieldOp can be partitioned multiple times, one for each of its
      // operands.
      if (!isa<scf::YieldOp>(depOp))
        continue;
    }

    partitionScheme.opPartitionDims[depOp] = currentDim;

    auto onlyUsedByAtomicStore = [](Value v) {
      SetVector<Operation *> forwardSlice;
      getForwardSlice(v, &forwardSlice);
      Operation *atomicStore;
      for (auto op : forwardSlice) {
        if (isa<AtomicRMWOp, DescriptorReduceOp>(op)) {
          atomicStore = op;
          break;
        }
      }

      if (!atomicStore)
        return false;

      // Check all ops in fowardSlice are only connected to atomicStore
      SmallVector<Operation *> queue = {atomicStore};
      forwardSlice.remove(atomicStore);
      while (!queue.empty()) {
        auto op = queue.back();
        queue.pop_back();
        for (Value operand : op->getOperands()) {
          if (auto defOp = operand.getDefiningOp()) {
            if (forwardSlice.contains(defOp)) {
              forwardSlice.remove(defOp);
              queue.push_back(defOp);
            }
          }
        }
      }

      return forwardSlice.empty();
    };

    if (auto dotOp = dyn_cast<DotOpInterface>(depOp)) {
      // WarpGroupDotOp and generic tt.dot share the same partition rules. Dots
      // reached only via forward (e.g. PV dot after QK root in flash-attn)
      // must still get dotPartitionOperand or sliceOp will assert.
      if ((currentDim == 0 && v == dotOp.getB()) ||
          (currentDim == 1 && v == dotOp.getA())) {
        // Partitioning along K of A/B: only valid if the dot output is a
        // partial result consumed only by atomic store.
        Value dotOut = dotOp->getResult(0);
        if (onlyUsedByAtomicStore(dotOut)) {
          partitionScheme.dotPartitionOperand[dotOp] =
              v == dotOp.getA() ? 0 : 1;
          currentDim = DataPartitionScheme::noOpPartitionDim;
        } else {
          LLVM_DEBUG({
            auto opnd = (v == dotOp.getA()) ? "A" : "B";
            LDBG("skip partitioning along K of " << opnd << " of dot\n");
            dotOp.dump();
          });
          return false;
        }
      } else {
        partitionScheme.dotPartitionOperand[dotOp] = currentDim == 0 ? 0 : 1;
      }
    }

    for (Value result : depOp->getResults())
      if (!getForwardSliceToPartition(result, partitionScheme, currentDim,
                                      seen))
        return false;

    if (auto yieldOp = dyn_cast<scf::YieldOp>(depOp)) {
      auto parentOp = yieldOp->getParentOp();
      for (OpOperand &operand : yieldOp->getOpOperands()) {
        if (operand.get() == v) {
          partitionScheme.ops.insert(parentOp);
          if (!getForwardSliceToPartition(
                  parentOp->getResult(operand.getOperandNumber()),
                  partitionScheme, currentDim, seen))
            return false;
          ;
        }
      }
    }
  }

  return true;
};

// Compute a closure of all ops originated from
// or being dependent on by the root op.
static bool getSliceToPartition(Value root,
                                DataPartitionScheme &partitionScheme,
                                unsigned currentDim) {
  if (!getBackwardSliceToPartition(root, partitionScheme, currentDim))
    return false;
  DataPartitionScheme forwardPartitionScheme = partitionScheme;
  DenseSet<Value> seen;
  LLVM_DEBUG({
    LDBG("backward slice:\n");
    partitionScheme.dump();
  });
  bool forwardSuccess = getForwardSliceToPartition(root, forwardPartitionScheme,
                                                   currentDim, seen);
  LLVM_DEBUG({
    LDBG("forward slice:\n");
    forwardPartitionScheme.dump();
  });
  // Merge the two partition schemes
  partitionScheme.append(forwardPartitionScheme);
  if (!forwardSuccess)
    return false;

  for (auto op : forwardPartitionScheme.ops) {
    // skip ops that have noOpPartitionDim
    currentDim = partitionScheme.opPartitionDims[op];
    if (currentDim == DataPartitionScheme::noOpPartitionDim)
      continue;
    if (op->hasTrait<OpTrait::Elementwise>() ||
        isa<StoreOp, DescriptorStoreOp, AtomicRMWOp,
            tta::MatrixStoreFromRegOp>(op)) {
      for (OpOperand &operand : op->getOpOperands()) {
        if (!getBackwardSliceToPartition(operand.get(), partitionScheme,
                                         currentDim))
          return false;
      }
    } else if (auto dotOp = dyn_cast<DotOpInterface>(op)) {
      // A dot can enter the forward closure through its loop-carried
      // accumulator. In that case the initial backward walk did not visit the
      // dot operands, leaving a sliced accumulator paired with full-size
      // A/B values. Revisit the generic dot operands here before cloning.
      auto dotPartitionIt = partitionScheme.dotPartitionOperand.find(op);
      unsigned opndIndx =
          dotPartitionIt == partitionScheme.dotPartitionOperand.end()
              ? (currentDim == 0 ? 0 : 1)
              : dotPartitionIt->second;
      partitionScheme.dotPartitionOperand[dotOp] = opndIndx;
      if (!getBackwardSliceToPartition(dotOp->getOperand(opndIndx),
                                       partitionScheme, currentDim))
        return false;
      if (!getBackwardSliceToPartition(
              dotOp->getOperand(1 - opndIndx), partitionScheme,
              DataPartitionScheme::noOpPartitionDim))
        return false;
      if (!getBackwardSliceToPartition(dotOp->getOperand(2),
                                       partitionScheme, currentDim))
        return false;
    } else if (isa<nvidia_gpu::WarpGroupDotOp, nvidia_gpu::TCGen5MMAOp>(op)) {
      unsigned opndIndx = partitionScheme.dotPartitionOperand[op];
      if (!getBackwardSliceToPartition(op->getOperand(opndIndx),
                                       partitionScheme, currentDim))
        return false;
      Value accumulator;
      if (auto dotOp = dyn_cast<nvidia_gpu::WarpGroupDotOp>(op)) {
        accumulator = dotOp.getC();
      } else if (auto dotOp = dyn_cast<nvidia_gpu::TCGen5MMAOp>(op)) {
        accumulator = dotOp.getD();
      }

      if (currentDim == 0 && opndIndx == 0 ||
          currentDim == 1 && opndIndx == 1) {
        // Hanlde accumulator
        if (!getBackwardSliceToPartition(accumulator, partitionScheme,
                                         currentDim))
          return false;
      } else {
        // slice the other operand
        unsigned otherOpndIndx = 1 - opndIndx;
        if (!getBackwardSliceToPartition(op->getOperand(otherOpndIndx),
                                         partitionScheme, 1 - currentDim))
          return false;
        // Hanlde accumulator
        if (!getBackwardSliceToPartition(accumulator, partitionScheme,
                                         DataPartitionScheme::noOpPartitionDim))
          return false;
      }
    }
  }

  return true;
}

static bool computePartitionScheme(triton::FuncOp &funcOp,
                                   DataPartitionScheme &partitionScheme) {
  // Use dot to drive the partition
  SetVector<Operation *> dots;

  // check all dot ops that have more than one async task id
  funcOp.walk([&](Operation *op) {
    if (isa<DotOpInterface>(op))
      dots.insert(op);
  });

  if (dots.empty())
    return true;

  // Checking if all dots can be partitioned in the same way
  int numWarps = mlir::triton::gpu::lookupNumWarps(funcOp);
  for (auto op : dots) {
    if (partitionScheme.isPartitioned(op) || partitionScheme.isSkipped(op)) {
      continue;
    }

    // partition along the precomputed WASP dimension when available;
    // otherwise preserve the legacy M-then-N selection.
    Value opndA = cast<DotOpInterface>(op).getA();
    Value opndB = cast<DotOpInterface>(op).getB();
    Value accumulator = cast<DotOpInterface>(op)->getResult(0);

    auto dotType = accumulator.getType();
    LLVM_DEBUG({
      LDBG("Computing partition scheme for");
      op->dump();
      LDBG("\n");
    });

    auto shapePerCTA = getShapePerCTA(dotType);
    if (shapePerCTA.size() != 2) {
      LDBG("partition not possible: shapePerCTA " << shapePerCTA.size());
      return false;
    }
    auto waspPlan = hcuMls::getWaspSplitPlan(op);
    unsigned requestedFactor = waspPlan ? waspPlan->factor : 2;
    if (requestedFactor != 2)
      return false;
    int sliceSizeM = shapePerCTA[0] / requestedFactor;
    int sliceSizeN = shapePerCTA[1] / requestedFactor;
    SmallVector<unsigned, 2> partitionDim, partitionSize;

    if (waspPlan) {
      unsigned dim = waspPlan->resultDim;
      int sliceSize = dim == 0 ? sliceSizeM : sliceSizeN;
      if (waspPlan->partitionedOperand != dim || sliceSize < 16)
        return false;
      partitionDim.push_back(dim);
      partitionSize.push_back(sliceSize);
    } else {
      if (sliceSizeM >= 16) {
        partitionDim.push_back(0);
        partitionSize.push_back(sliceSizeM);
      }
      if (sliceSizeN >= 16) {
        partitionDim.push_back(1);
        partitionSize.push_back(sliceSizeN);
      }
    }

    if (partitionDim.empty()) {
      LDBG("Partition not available: " << sliceSizeM << " " << sliceSizeN);
      return false;
    }

    if (partitionScheme.numPartitions == 0) {
      partitionScheme.numPartitions = requestedFactor;
    } else {
      if (partitionScheme.numPartitions != requestedFactor) {
        LDBG("partition not possible, in conflict with previous partition\n");
        return false;
      }
    }

    bool success = false;
    for (int i = 0; i < partitionDim.size(); ++i) {
      // Partition the slice closure
      auto trialPartitionScheme = partitionScheme;
      LLVM_DEBUG(
          { LDBG("Trying partition along " << partitionDim[i] << " \n"); });

      if (getSliceToPartition(accumulator, trialPartitionScheme,
                              partitionDim[i])) {
        success = true;
        partitionScheme = trialPartitionScheme;
      }

      LLVM_DEBUG({
        LDBG(" Trial slice:\n");
        trialPartitionScheme.dump();
        LDBG("\n");
      });

      if (success)
        break;
    }

    if (!success) {
      LDBG("partition not possible\n");
      return false;
    }
  }

  LLVM_DEBUG({
    LDBG("\n");
    LDBG(" Final slice:\n");
    partitionScheme.dump();
    LDBG("\n");
  });

  return !partitionScheme.ops.empty();
}

// For each op to be rematerialized, create a new op and replace its user with
// the new op.
static void rewriteRematerializedOps(triton::FuncOp &funcOp,
                                     DataPartitionScheme &partitionScheme) {
  if (partitionScheme.rematerializedOps.empty())
    return;

  hcu::OpBuilderWithAsyncTaskIds builder(funcOp.getContext());

  // Clone users before definitions so operand rewrites also reach new users.
  SetVector<Operation *> rematOps;
  for (const auto &entry : partitionScheme.rematerializedOps)
    rematOps.insert(entry.first);
  rematOps = topologicalSort(rematOps);
  for (Operation *oldOp : llvm::reverse(rematOps)) {
    const auto &dims = partitionScheme.rematerializedOps[oldOp];
    builder.setInsertionPoint(oldOp);
    builder.setAsyncTaskIdsFromOp(oldOp);

    // Skip the first dim which will be using the original op.
    for (unsigned i = 1; i < dims.size(); i++) {
      unsigned dim = dims[i];
      LLVM_DEBUG({
        LDBG("rewriting op along dim " << dim << ":");
        oldOp->dump();
      });

      Operation *newOp = nullptr;
      if (auto allocOp = dyn_cast<LocalAllocOp>(oldOp)) {
        // create a memdesc view
        auto memdescType = allocOp.getType();
        SmallVector<int64_t> shape = getShape(memdescType);
        int sliceSize = shape[dim] / partitionScheme.numPartitions;
        shape[dim] = sliceSize;
        // 保持底层分配形状不变，只缩小逻辑 shape。这样 allocShape 仍然是
        // 原来的整块（例如 32x32），而当前 view 的 shape 是切分后的
        // 16x32，便于后端通过 allocShape 与 shape 的差异识别出这是
        // 一个 subview，并正确计算 LDS 偏移。
        SmallVector<int64_t> allocShape(memdescType.getAllocShape().begin(),
                                        memdescType.getAllocShape().end());
        auto slicedMemdescType = MemDescType::get(
            shape, memdescType.getElementType(), memdescType.getEncoding(),
            memdescType.getMemorySpace(), memdescType.getMutableMemory(),
            allocShape);
        SmallVector<int32_t> offsets(shape.size(), 0);
        auto viewOp = builder.createWithAsyncTaskIds<MemDescSubsliceOp>(
            allocOp.getLoc(), slicedMemdescType, allocOp.getResult(), offsets);
        newOp = viewOp;
      } else if (isa<arith::ConstantOp>(oldOp) || isPureTensorOp(oldOp)) {
        newOp = builder.clone(*oldOp);
      } else {
        llvm_unreachable("Unexpected op");
      }

      LLVM_DEBUG({
        LDBG("new op:");
        newOp->dump();
      });

      hcu::setAsyncTaskIds(newOp, hcu::getAsyncTaskIds(oldOp));
      partitionScheme.ops.insert(newOp);
      partitionScheme.opPartitionDims[newOp] = dim;

      // replace the users that have same partition dim with the op.
      auto dimMatches = [&](OpOperand &operand) {
        auto user = operand.getOwner();
        auto it = partitionScheme.opPartitionDims.find(user);
        if (it == partitionScheme.opPartitionDims.end())
          return false;
        unsigned userDim = it->second;
        if (isa<TransOp, MemDescTransOp>(user)) {
          // flip userDim for trans
          userDim = partitionScheme.flipPartitionDim(userDim);
        } else if (auto expand = dyn_cast<ExpandDimsOp>(user)) {
          if (userDim != DataPartitionScheme::noOpPartitionDim &&
              expand.getAxis() < userDim)
            --userDim;
        } else if (auto dotOp = dyn_cast<nvidia_gpu::WarpGroupDotOp>(user)) {
          // infer userDim for dot
          assert(partitionScheme.dotPartitionOperand.contains(user) &&
                 "no operand info");
          unsigned opndIndx = partitionScheme.dotPartitionOperand[user];
          if (userDim == 0 && opndIndx == 1 || userDim == 1 && opndIndx == 0)
            userDim = DataPartitionScheme::noOpPartitionDim;
        } else if (isa<DotOpInterface>(user)) {
          unsigned index = operand.getOperandNumber();
          if (index < 2 && index != partitionScheme.dotPartitionOperand[user])
            userDim = DataPartitionScheme::noOpPartitionDim;
          else if (auto scaled = dyn_cast<triton::DotScaledOp>(user);
                   scaled && index >= 3) {
            unsigned side = index == 3 && scaled.getAScale() ? 0 : 1;
            userDim =
                side == userDim ? 0 : DataPartitionScheme::noOpPartitionDim;
          }
        }

        if (userDim != dim)
          return false;
        LLVM_DEBUG({
          LDBG("replacing user with dim " << userDim << ":");
          user->dump();
        });
        return true;
      };

      oldOp->getResult(0).replaceUsesWithIf(newOp->getResult(0), dimMatches);
    }
  }
}

static Operation *sliceOp(Value v, int offset, IRMapping &mappings,
                          IRMapping &reverseMappings,
                          DataPartitionScheme &partitionScheme);

static void mapOpIdentity(Operation *op, IRMapping &mappings,
                          IRMapping &reverseMappings) {
  mappings.map(op, op);
  reverseMappings.map(op, op);
  for (Value value : op->getResults()) {
    mappings.map(value, value);
    reverseMappings.map(value, value);
  }
}

// A BufferLds tile is a complete physical placement contract: its encoding
// fixes the exact row/byte geometry that the producer waves fill in one LDS
// tile. A producer partition therefore cannot keep the original encoding and
// simply shrink the view (that would describe a partial backing tile); the
// private tile geometry and the encoding both have to come from that
// producer's own copy configuration. Returns the unchanged type when this
// producer fills the whole tile, and failure when no configuration describes
// the view so the caller can leave the (valid) full tile alone.
static FailureOr<MemDescType> getProducerSlicedBufferLdsType(MemDescType type,
                                                             Operation *op) {
  auto encoding = dyn_cast<HCUBufferLdsSharedEncodingAttr>(type.getEncoding());
  if (!encoding)
    return failure();
  auto topology = hcuMls::getWaspTopologyFromModule(op);
  if (!topology || !topology->producerSliced())
    return failure();

  auto configAttr = op->getAttrOfType<DenseI32ArrayAttr>(
      hcuMls::kBufferLdsProducerConfigAttrName);
  auto target =
      op->getParentOfType<ModuleOp>()->getAttrOfType<StringAttr>("ttg.target");
  auto config = hcuMls::decodeBufferLdsConfig(configAttr);
  if (!config || !target || !target.getValue().starts_with("hip:")) {
    op->emitError("missing or invalid BufferLds producer configuration");
    return failure();
  }
  StringRef arch = target.getValue().drop_front(4);
  auto profile = hcuMls::getBufferLdsTargetProfile(
      std::string_view(arch.data(), arch.size()));
  if (!profile) {
    op->emitError("missing BufferLds target profile for producer slice");
    return failure();
  }

  unsigned elementBytes = encoding.getElementBytes();
  unsigned contiguousDim = encoding.getContiguousDim();
  if (config->rowBytes % elementBytes) {
    op->emitError("BufferLds producer row bytes are not element aligned");
    return failure();
  }
  uint64_t producerRows = config->rows;
  uint64_t producerColumns = config->rowBytes / elementBytes;
  auto shape = llvm::to_vector(type.getShape());
  if (shape.size() < 2) {
    op->emitError("BufferLds producer slice requires a rank-2 tile");
    return failure();
  }
  uint64_t fullRows = shape[shape.size() - 2 + (1 - contiguousDim)];
  uint64_t fullColumns = shape[shape.size() - 2 + contiguousDim];
  if (!producerRows || !producerColumns || fullRows % producerRows ||
      fullColumns % producerColumns ||
      config->waves != topology->getPartitionWarps(0) ||
      !hcuMls::isBufferLdsConfigEncodable(*config, *profile)) {
    op->emitError() << "preselected BufferLds configuration does not match "
                       "producer slice: tile "
                    << fullRows << "x" << fullColumns * elementBytes
                    << " bytes versus config rows=" << config->rows
                    << " rowBytes=" << config->rowBytes
                    << " waves=" << config->waves << " producer waves="
                    << topology->getPartitionWarps(0);
    return failure();
  }
  if (producerRows == fullRows && producerColumns == fullColumns &&
      config->waves == encoding.getWaves() &&
      config->copyBytesPerLane == encoding.getCopyBytesPerLane() &&
      config->rowsPerChunk == encoding.getRowsPerChunk() &&
      config->wrapCount == encoding.getWrapCount() &&
      config->wrapStepBytes == encoding.getWrapStepBytes() &&
      (config->wavesPerRowGroup ? config->wavesPerRowGroup : config->waves) ==
          (encoding.getWavesPerRowGroup() ? encoding.getWavesPerRowGroup()
                                          : encoding.getWaves()))
    return type;
  shape[shape.size() - 2 + (1 - contiguousDim)] = producerRows;
  shape[shape.size() - 2 + contiguousDim] = producerColumns;
  auto allocShape = llvm::to_vector(type.getAllocShape());
  if (allocShape.size() >= 2) {
    allocShape[allocShape.size() - 2 + (1 - contiguousDim)] = producerRows;
    allocShape[allocShape.size() - 2 + contiguousDim] = producerColumns;
  }
  auto slicedEncoding = hcuMls::bufferLdsSharedEncoding(
      type.getContext(), *config, elementBytes, contiguousDim);
  return allocShape.empty()
             ? MemDescType::get(shape, type.getElementType(), slicedEncoding,
                                type.getMemorySpace(), type.getMutableMemory())
             : MemDescType::get(shape, type.getElementType(), slicedEncoding,
                                type.getMemorySpace(), type.getMutableMemory(),
                                allocShape);
}

static Operation *sliceOp(Operation *op, int offset, IRMapping &mappings,
                          IRMapping &reverseMappings,
                          DataPartitionScheme &partitionScheme) {
  if (!partitionScheme.ops.contains(op))
    return op;
  if (mappings.contains(op))
    return mappings.lookupOrNull(op);
  if (reverseMappings.contains(op))
    return op;

  unsigned dim = partitionScheme.opPartitionDims[op];
  unsigned numOfPartitions = partitionScheme.numPartitions;
  if (!partitionScheme.producerSliced &&
      isa<MemDescIndexOp>(op) &&
      isMlsSharedValue(op->getResult(0))) {
    mapOpIdentity(op, mappings, reverseMappings);
    return op;
  }

  LLVM_DEBUG({
    LDBG("slicing along dim " << dim << ":");
    op->dump();
  });

  SmallVector<AsyncTaskId, 3> asyncTaskIds = {0, 1};
  SmallVector<AsyncTaskId, 3> sliceTaskIds;
  // We are slicing the op for consumer only
  sliceTaskIds.push_back(asyncTaskIds[offset]);

  hcu::OpBuilderWithAsyncTaskIds builder(op->getContext());
  builder.setAsynTaskIdsFromArray(sliceTaskIds);
  auto cloneAndSetResultType = [&](Operation *op) {
    builder.setInsertionPoint(op);
    auto newOp = builder.clone(*op, mappings);
    hcu::setAsyncTaskIds(newOp, sliceTaskIds);
    mappings.map(op, newOp);
    reverseMappings.map(newOp, op);
    // set result shape
    if (!op->getResults().empty()) {
      auto v = op->getResult(0);
      auto newV = newOp->getResult(0);
      bool needRetype = true;
    if (dim == DataPartitionScheme::noOpPartitionDim) {
      // Just duplicate the op for noOpPartitionDim
      needRetype = false;
      } else if (isa<nvidia_gpu::WarpGroupDotOp, nvidia_gpu::TCGen5MMAOp>(op)) {
        assert(partitionScheme.dotPartitionOperand.contains(op) &&
               "no operand info");
        unsigned opndIndx = partitionScheme.dotPartitionOperand[op];
        if (dim == 0 && opndIndx == 1 || dim == 1 && opndIndx == 0) {
          needRetype = false;
        }
      }

      if (needRetype) {
        if (auto type = dyn_cast<MemDescType>(v.getType())) {
          SmallVector<int64_t> shape{type.getShape().begin(),
                                     type.getShape().end()};
          int sliceSize = shape[dim] / numOfPartitions;
          shape[dim] = sliceSize;
          // change encoding for ttng.tensor_memory_encoding to match gen5.
          if (auto tmem = dyn_cast<nvidia_gpu::TensorMemoryEncodingAttr>(
                  type.getEncoding())) {
            Attribute accEncoding =
                triton::nvidia_gpu::TensorMemoryEncodingAttr::get(
                    builder.getContext(),
                    dim == 0 ? tmem.getBlockM() / 2 : tmem.getBlockM(),
                    dim == 1 ? tmem.getBlockN() / 2 : tmem.getBlockN(),
                    tmem.getColStride(), tmem.getCGALayout(), tmem.getTwoCTAs(),
                    tmem.getFp4Padded());
            auto newType = MemDescType::get(shape, type.getElementType(),
                                            accEncoding, type.getMemorySpace(),
                                            type.getMutableMemory());
            newV.setType(newType);
          } else {
            auto newType = MemDescType::get(
                shape, type.getElementType(), type.getEncoding(),
                type.getMemorySpace(), type.getMutableMemory());
            newV.setType(newType);
          }
        } else if (auto type = dyn_cast<RankedTensorType>(v.getType())) {
          SmallVector<int64_t> shape{type.getShape().begin(),
                                     type.getShape().end()};
          int sliceSize = shape[dim] / numOfPartitions;
          shape[dim] = sliceSize;
          Attribute newEncoding =
              repairMfmaEncodingForShape(type.getEncoding(), shape);
          auto newType = RankedTensorType::get(shape, type.getElementType(),
                                               newEncoding);
          newV.setType(newType);
        } else if (auto type = dyn_cast<TensorDescType>(v.getType())) {
          auto blockType = type.getBlockType();
          SmallVector<int64_t> shape{blockType.getShape().begin(),
                                     blockType.getShape().end()};
          int sliceSize = shape[dim] / numOfPartitions;
          shape[dim] = sliceSize;
          auto newType = TensorDescType::get(shape, type.getElementType(),
                                             type.getSharedLayout());
          newV.setType(newType);
        }
      }
      if (!needRetype && partitionScheme.producerSliced) {
        if (auto oldType = dyn_cast<MemDescType>(v.getType())) {
          if (isa<HCUBufferLdsSharedEncodingAttr>(oldType.getEncoding())) {
            FailureOr<MemDescType> slicedType =
                getProducerSlicedBufferLdsType(oldType, op);
            if (succeeded(slicedType))
              newV.setType(*slicedType);
          }
        }
      }
      mappings.map(v, newV);
      reverseMappings.map(newV, v);
    }
    return newOp;
  };

  // slice operands first
  Operation *newOp;
  if ((dim == DataPartitionScheme::noOpPartitionDim &&
       !isa<LocalLoadOp, tta::MatrixLoadToLocalOp, AsyncCommitGroupOp,
            AsyncWaitOp>(op)) ||
      op->hasTrait<OpTrait::Elementwise>() ||
      isa<ConvertLayoutOp, BroadcastOp, SplatOp, ExpandDimsOp, FpToFpOp,
          AtomicRMWOp>(op)) {
    for (Value operand : op->getOperands())
      sliceOp(operand, offset, mappings, reverseMappings, partitionScheme);
    newOp = cloneAndSetResultType(op);
    if (auto indexOp = dyn_cast<MemDescIndexOp>(op)) {
      auto parentType = dyn_cast<MemDescType>(newOp->getOperand(0).getType());
      if (parentType) {
        SmallVector<int64_t> resultShape(parentType.getShape().begin() + 1,
                                         parentType.getShape().end());
        auto resultType = MemDescType::get(
            resultShape, parentType.getElementType(), parentType.getEncoding(),
            parentType.getMemorySpace(), parentType.getMutableMemory());
        newOp->getResult(0).setType(resultType);
      }
    }
    if (partitionScheme.producerSliced) {
      if (auto localLoadOp = dyn_cast<LocalLoadOp>(op)) {
        Value mappedSrc = mappings.lookupOrNull(localLoadOp.getSrc());
        auto srcType =
            mappedSrc ? dyn_cast<MemDescType>(mappedSrc.getType())
                      : MemDescType();
        auto resultType =
            dyn_cast<RankedTensorType>(newOp->getResult(0).getType());
        if (srcType && resultType &&
            srcType.getShape() != resultType.getShape()) {
          newOp->getResult(0).setType(RankedTensorType::get(
              srcType.getShape(), resultType.getElementType(),
              resultType.getEncoding()));
        }
      }
    }
  } else if (auto allocOp = dyn_cast<triton::gpu::LocalAllocOp>(op)) {
    // Empty pipelined buffers (e.g. matmul A/B: local_alloc : () -> memdesc)
    // are shared by load (full tile) and MMA (M-sliced). Cloning them creates
    // extra LDS (192KB instead of 128KB). Keep the original alloc; LocalLoad
    // creates memdesc_subslice views. Only clone allocs that materialize a
    // tensor src (e.g. FA P staging: local_alloc %tensor).
    if (!allocOp.getSrc() && !partitionScheme.producerSliced) {
      mappings.map(op, op);
      reverseMappings.map(op, op);
      for (Value v : op->getResults()) {
        mappings.map(v, v);
        reverseMappings.map(v, v);
      }
      return op;
    }
    if (!allocOp.getSrc() && partitionScheme.producerSliced &&
        !isa<HCUMlsSharedEncodingAttr>(
            cast<MemDescType>(allocOp.getType()).getEncoding())) {
      auto partAttr = op->getAttr("ttg.partition");
      auto identity = [&]() {
        mappings.map(op, op);
        reverseMappings.map(op, op);
        for (Value value : op->getResults()) {
          mappings.map(value, value);
          reverseMappings.map(value, value);
        }
        return op;
      };
      // A BufferLds tile is a complete physical placement contract: every
      // producer owns a private tile whose geometry and encoding come from its
      // own copy configuration. Derive that type once and share it between the
      // in-place producer and the clones. Other swizzled allocs keep the
      // generic whole-tile partition below.
      auto memTy = cast<MemDescType>(allocOp.getType());
      if (isa<HCUBufferLdsSharedEncodingAttr>(memTy.getEncoding())) {
        FailureOr<MemDescType> slicedType =
            getProducerSlicedBufferLdsType(memTy, op);
        if (failed(slicedType))
          return identity();
        if (offset == 0) {
          op->getResult(0).setType(*slicedType);
          hcu::setAsyncTaskIds(op, sliceTaskIds);
          if (partAttr)
            op->setAttr("ttg.partition", partAttr);
          return identity();
        }
        builder.setInsertionPoint(op);
        newOp = builder.clone(*op);
        newOp->getResult(0).setType(*slicedType);
        hcu::setAsyncTaskIds(newOp, sliceTaskIds);
        if (partAttr)
          newOp->setAttr("ttg.partition", partAttr);
        mappings.map(op, newOp);
        reverseMappings.map(newOp, op);
        mappings.map(op->getResult(0), newOp->getResult(0));
        reverseMappings.map(newOp->getResult(0), op->getResult(0));
        return newOp;
      }
      if (dim != DataPartitionScheme::noOpPartitionDim && offset == 0) {
        SmallVector<int64_t> shape(memTy.getShape().begin(),
                                   memTy.getShape().end());
        assert(dim < shape.size() && "swizzled alloc partition dim OOB");
        shape[dim] /= static_cast<int64_t>(numOfPartitions);
        SmallVector<int64_t> allocShape(memTy.getAllocShape().begin(),
                                        memTy.getAllocShape().end());
        if (!allocShape.empty() && dim < allocShape.size())
          allocShape[dim] /= static_cast<int64_t>(numOfPartitions);
        auto slicedType = allocShape.empty()
                              ? MemDescType::get(
                                    shape, memTy.getElementType(),
                                    memTy.getEncoding(), memTy.getMemorySpace(),
                                    memTy.getMutableMemory())
                              : MemDescType::get(
                                    shape, memTy.getElementType(),
                                    memTy.getEncoding(), memTy.getMemorySpace(),
                                    memTy.getMutableMemory(), allocShape);
        op->getResult(0).setType(slicedType);
        hcu::setAsyncTaskIds(op, sliceTaskIds);
        if (partAttr)
          op->setAttr("ttg.partition", partAttr);
        return identity();
      }
      if (dim != DataPartitionScheme::noOpPartitionDim && offset > 0) {
        builder.setInsertionPoint(op);
        newOp = builder.clone(*op);
        hcu::setAsyncTaskIds(newOp, sliceTaskIds);
        if (partAttr)
          newOp->setAttr("ttg.partition", partAttr);
        mappings.map(op, newOp);
        reverseMappings.map(newOp, op);
        mappings.map(op->getResult(0), newOp->getResult(0));
        reverseMappings.map(newOp->getResult(0), op->getResult(0));
        return newOp;
      }
      return identity();
    }
    if (!allocOp.getSrc() && partitionScheme.producerSliced &&
        isa<HCUMlsSharedEncodingAttr>(
            cast<MemDescType>(allocOp.getType()).getEncoding())) {
      auto originalTaskIds = hcu::getAsyncTaskIdsFromAttr(op);
      builder.setAsynTaskIdsFromArray(originalTaskIds);
      if (dim != DataPartitionScheme::noOpPartitionDim) {
        auto memTy = allocOp.getType();
        SmallVector<int64_t> shape{memTy.getShape().begin(),
                                   memTy.getShape().end()};
        assert(dim < shape.size() && "MLS alloc partition dim OOB");
        shape[dim] /= static_cast<int64_t>(numOfPartitions);
        unsigned writerWarps = 0;
        for (Operation *user : op->getUsers()) {
          Operation *mlsUser = user;
          if (auto indexOp = dyn_cast<MemDescIndexOp>(user)) {
            for (Operation *indexUser : indexOp.getResult().getUsers()) {
              if (isMlsProducerOp(indexUser)) {
                mlsUser = indexUser;
                break;
              }
            }
          }
          if (auto encoding = mlsUser->getAttrOfType<tta::MlsEncodingAttr>(
                  tta::MlsEncodingAttr::getMnemonic())) {
            unsigned warps = 1;
            for (unsigned count : encoding.getWarpsPerCTA())
              warps *= count;
            writerWarps = std::max(writerWarps, warps);
          }
        }
        if (!writerWarps)
          writerWarps = std::max<unsigned>(1, lookupNumWarps(op));
        unsigned warpsPerPartition =
            std::max<unsigned>(1, writerWarps / numOfPartitions);
        auto slicedType = retypeMlsMemDesc(memTy, shape, warpsPerPartition);
        builder.setInsertionPoint(op);
        newOp = builder.clone(*op);
        newOp->getResult(0).setType(slicedType);
        hcu::setAsyncTaskIds(newOp, originalTaskIds);
        if (auto partitionAttr = op->getAttr("ttg.partition"))
          newOp->setAttr("ttg.partition", partitionAttr);
        mappings.map(op, newOp);
        reverseMappings.map(newOp, op);
        mappings.map(allocOp.getResult(), newOp->getResult(0));
        reverseMappings.map(newOp->getResult(0), allocOp.getResult());
        builder.setAsynTaskIdsFromArray(sliceTaskIds);
        return newOp;
      }
      newOp = cloneAndSetResultType(op);
      hcu::setAsyncTaskIds(newOp, originalTaskIds);
      if (auto partitionAttr = op->getAttr("ttg.partition"))
        newOp->setAttr("ttg.partition", partitionAttr);
      if (dim != DataPartitionScheme::noOpPartitionDim) {
        auto memTy = allocOp.getType();
        SmallVector<int64_t> shape{memTy.getShape().begin(),
                                   memTy.getShape().end()};
        shape[dim] /= static_cast<int64_t>(numOfPartitions);
        unsigned writerWarps = std::max<unsigned>(1, lookupNumWarps(op));
        auto slicedType = retypeMlsMemDesc(
            memTy, shape,
            std::max<unsigned>(1, writerWarps / numOfPartitions));
        newOp->getResult(0).setType(slicedType);
      }
      builder.setAsynTaskIdsFromArray(sliceTaskIds);
      return newOp;
    }
    for (Value operand : op->getOperands())
      sliceOp(operand, offset, mappings, reverseMappings, partitionScheme);
    newOp = cloneAndSetResultType(op);
  } else if (isa<triton::gpu::LocalStoreOp>(op)) {
    for (Value operand : op->getOperands())
      sliceOp(operand, offset, mappings, reverseMappings, partitionScheme);
    newOp = cloneAndSetResultType(op);
  } else if (auto tmemLdOp = dyn_cast<nvidia_gpu::TMEMLoadOp>(op)) {
    for (Value operand : op->getOperands())
      sliceOp(operand, offset, mappings, reverseMappings, partitionScheme);
    auto srcTy = mappings.lookupOrNull(tmemLdOp.getSrc()).getType();
    auto type = cast<MemDescType>(srcTy);
    auto tmem = cast<nvidia_gpu::TensorMemoryEncodingAttr>(type.getEncoding());

    RankedTensorType oldRetType = tmemLdOp.getType();
    auto retShapePerCTA = getShapePerCTA(oldRetType);
    int numWarps = mlir::triton::gpu::lookupNumWarps(op);
    builder.setInsertionPoint(op);
    // The source op is already sliced at this point, so srcTy, type, tmem is
    // sliced. We use getTmemCompatibleLayout to get a block layout that is for
    // the sliced tmem here.
    auto newDistributedEncoding =
        nvidia_gpu::getDefaultLayoutForTmemLdSt(type, numWarps);

    // oldRetType is the desired output, we slice it and convert from the
    // compatible layout to the sliced desired output.
    SmallVector<int64_t> shape{oldRetType.getShape().begin(),
                               oldRetType.getShape().end()};
    int sliceSize = shape[dim] / numOfPartitions;
    shape[dim] = sliceSize;
    auto newAccType = RankedTensorType::get(shape, oldRetType.getElementType(),
                                            newDistributedEncoding);
    auto ld = builder.createWithAsyncTaskIds<triton::nvidia_gpu::TMEMLoadOp>(
        op->getLoc(), newAccType, mappings.lookupOrNull(tmemLdOp.getSrc()));

    auto newType = RankedTensorType::get(shape, oldRetType.getElementType(),
                                         oldRetType.getEncoding());
    auto cvtOp = builder.createWithAsyncTaskIds<ConvertLayoutOp>(op->getLoc(),
                                                                 newType, ld);
    auto v = tmemLdOp->getResult(0);
    auto newV = cvtOp->getResult(0);
    mappings.map(v, newV);
    reverseMappings.map(newV, v);
    newOp = cvtOp;
  } else if (auto tmemAllocOp = dyn_cast<nvidia_gpu::TMEMAllocOp>(op)) {
    for (Value operand : op->getOperands())
      sliceOp(operand, offset, mappings, reverseMappings, partitionScheme);
    // Check for src.
    if (tmemAllocOp.getSrc()) {
      // src is blocked layout. apply convert layout on src
      auto srcTy = cast<RankedTensorType>(
          mappings.lookupOrNull(tmemAllocOp.getSrc()).getType());

      // convert from srcTy to a compatible blocked layout.
      auto retShapePerCTA = getShapePerCTA(srcTy);
      int numWarps = mlir::triton::gpu::lookupNumWarps(op);
      builder.setInsertionPoint(op);

      // calculate new tmem type.
      auto retType = cast<MemDescType>(tmemAllocOp.getType());
      SmallVector<int64_t> shape{retType.getShape().begin(),
                                 retType.getShape().end()};
      int sliceSize = shape[dim] / numOfPartitions;
      shape[dim] = sliceSize;
      auto tmem =
          cast<nvidia_gpu::TensorMemoryEncodingAttr>(retType.getEncoding());
      auto accEncoding = triton::nvidia_gpu::TensorMemoryEncodingAttr::get(
          builder.getContext(),
          dim == 0 ? tmem.getBlockM() / 2 : tmem.getBlockM(),
          dim == 1 ? tmem.getBlockN() / 2 : tmem.getBlockN(),
          tmem.getColStride(), tmem.getCGALayout(), tmem.getTwoCTAs(),
          tmem.getFp4Padded());
      auto newType = MemDescType::get(shape, retType.getElementType(),
                                      accEncoding, retType.getMemorySpace(),
                                      retType.getMutableMemory());

      auto newDistributedEncoding =
          nvidia_gpu::getDefaultLayoutForTmemLdSt(retType, numWarps);
      auto newAccType = RankedTensorType::get(
          srcTy.getShape(), srcTy.getElementType(), newDistributedEncoding);
      auto cvtOp = builder.createWithAsyncTaskIds<ConvertLayoutOp>(
          op->getLoc(), newAccType,
          mappings.lookupOrNull(tmemAllocOp.getSrc()));

      // replace tmemAllocOp with alloc, where the src is cvtOp.
      auto alloc =
          builder.createWithAsyncTaskIds<triton::nvidia_gpu::TMEMAllocOp>(
              op->getLoc(), newType, cvtOp);

      auto v = tmemAllocOp->getResult(0);
      auto newV = alloc->getResult(0);
      mappings.map(v, newV);
      reverseMappings.map(newV, v);
      newOp = alloc;
    } else
      newOp = cloneAndSetResultType(op);
  } else if (auto constOp = dyn_cast<arith::ConstantOp>(op)) {
    builder.setInsertionPoint(op);
    auto valAttr = cast<DenseElementsAttr>(constOp.getValueAttr());
    auto valType = cast<ShapedType>(valAttr.getType());
    SmallVector<int64_t> shape{valType.getShape().begin(),
                               valType.getShape().end()};
    int sliceSize = shape[dim] / numOfPartitions;
    shape[dim] = sliceSize;
    ShapedType newValType = valType.clone(shape);
    if (auto rankedType = dyn_cast<RankedTensorType>(valType)) {
      Attribute newEncoding =
          repairMfmaEncodingForShape(rankedType.getEncoding(), shape);
      newValType =
          RankedTensorType::get(shape, rankedType.getElementType(), newEncoding);
    }
    auto newValAttr = valAttr.resizeSplat(newValType);
    newOp = builder.createWithAsyncTaskIds<arith::ConstantOp>(op->getLoc(),
                                                              newValAttr);
    // Do not drop original task id as constant folding may lose one constant.
    hcu::setAsyncTaskIds(newOp, hcu::getAsyncTaskIds(op));
    auto v = op->getResult(0);
    auto newV = newOp->getResult(0);
    mappings.map(v, newV);
    reverseMappings.map(newV, v);
  } else if (auto makeRangeOp = dyn_cast<MakeRangeOp>(op)) {
    builder.setInsertionPoint(op);
    int newRangeStart = makeRangeOp.getStart();
    int newRangeEnd = makeRangeOp.getEnd();
    int sliceSize = (newRangeEnd - newRangeStart) / numOfPartitions;
    newRangeStart += offset * sliceSize;
    newRangeEnd = newRangeStart + sliceSize;
    auto v = op->getResult(0);
    auto type = cast<RankedTensorType>(v.getType());
    auto newType = RankedTensorType::get({sliceSize}, builder.getI32Type(),
                                         type.getEncoding());
    newOp = builder.createWithAsyncTaskIds<MakeRangeOp>(
        op->getLoc(), newType, newRangeStart, newRangeEnd);
    auto newV = newOp->getResult(0);
    mappings.map(v, newV);
    reverseMappings.map(newV, v);
  } else if (isa<StoreOp, LoadOp, LocalLoadOp>(op)) {
    if (auto localLdOp = dyn_cast<LocalLoadOp>(op)) {
      // For pipelined empty buffers, do not clone LocalAlloc / shrink
      // MemDescIndex — view the shared full tile with memdesc_subslice.
      // For LocalAlloc with a tensor src (FA P), recurse so the producer
      // chain is sliced and the cloned alloc is used directly.
      Value src = localLdOp.getSrc();
      Operation *srcDef = src.getDefiningOp();
      auto srcAlloc = dyn_cast_or_null<LocalAllocOp>(srcDef);
      bool sliceSrcAlloc = srcAlloc && srcAlloc.getSrc();
      bool isMls = isMlsSharedValue(src);
      bool followSlicedProducer = partitionScheme.producerSliced;
      bool followMlsProducer =
          isMls && (partitionScheme.producerSliced ||
                    dim == DataPartitionScheme::noOpPartitionDim);
      if (sliceSrcAlloc || followMlsProducer || followSlicedProducer) {
        sliceOp(src, offset, mappings, reverseMappings, partitionScheme);
        if (Value mappedSrc = mappings.lookupOrNull(src))
          mappings.map(localLdOp.getSrc(), mappedSrc);
      } else if (dim != DataPartitionScheme::noOpPartitionDim) {
        Value base = mappings.lookupOrNull(src);
        if (!base)
          base = src;
        if (auto memTy = dyn_cast<MemDescType>(base.getType())) {
          SmallVector<int64_t> shape{memTy.getShape().begin(),
                                     memTy.getShape().end()};
          if (shape.size() > dim && shape[dim] > 0 &&
              shape[dim] % static_cast<int64_t>(numOfPartitions) == 0 &&
              shape[dim] / static_cast<int64_t>(numOfPartitions) < shape[dim]) {
            int64_t sliceSize =
                shape[dim] / static_cast<int64_t>(numOfPartitions);
            int32_t addrOffset =
                static_cast<int32_t>(offset * static_cast<int32_t>(sliceSize));
            SmallVector<int32_t> offsets(shape.size(), 0);
            offsets[dim] = addrOffset;
            shape[dim] = sliceSize;

            SmallVector<int64_t> allocShape(memTy.getAllocShape().begin(),
                                            memTy.getAllocShape().end());
            auto slicedTy =
                MemDescType::get(shape, memTy.getElementType(),
                                 memTy.getEncoding(), memTy.getMemorySpace(),
                                 memTy.getMutableMemory(), allocShape);

            builder.setInsertionPoint(op);
            auto viewOp =
                builder.createWithAsyncTaskIds<MemDescSubsliceOp>(
                    op->getLoc(), slicedTy, base, offsets);

            mappings.map(localLdOp.getSrc(), viewOp.getResult());
          }
        }
      }
      // Only slice non-address operands (e.g. token); do not recurse into
      // empty-buffer / memdesc_index src (handled above).
      for (Value operand : op->getOperands())
        if (operand != localLdOp.getSrc())
          sliceOp(operand, offset, mappings, reverseMappings, partitionScheme);
    } else {
      // LoadOp / StoreOp: only slice operands. Do NOT also AddPtr by
      // offset*sliceSize — MakeRange / index chains already carry the
      // partition row offset after operand slicing. Adding both double-
      // offsets task1 loads (e.g. FA Q: make_range(32,64) + AddPtr(+32)).
      for (Value operand : op->getOperands())
        sliceOp(operand, offset, mappings, reverseMappings, partitionScheme);
    }
    newOp = cloneAndSetResultType(op);
    if (partitionScheme.producerSliced) {
      if (auto localLoadOp = dyn_cast<LocalLoadOp>(op)) {
        Value mappedSrc = mappings.lookupOrNull(localLoadOp.getSrc());
        auto srcType = mappedSrc ? dyn_cast<MemDescType>(mappedSrc.getType())
                                 : MemDescType();
        auto resultType =
            dyn_cast<RankedTensorType>(newOp->getResult(0).getType());
        if (srcType && resultType &&
            srcType.getShape() != resultType.getShape()) {
          newOp->getResult(0).setType(RankedTensorType::get(
              srcType.getShape(), resultType.getElementType(),
              resultType.getEncoding()));
        }
      }
    }
  } else if (isa<tta::MatrixStoreFromRegOp>(op)) {
    // MLS matrix_store uses block-level scalar indices (pid * BLOCK_*), not
    // MakeRange. After M/N-splitting the value tile, bump indices[dim] for
    // consumer offset>0 so the two halves land at distinct GMEM bases
    // (same idea as DescriptorStore / MatrixLoad TwoPTwoC). Also shrink
    // tensorShape to the sliced tile.
    for (Value operand : op->getOperands())
      sliceOp(operand, offset, mappings, reverseMappings, partitionScheme);

    auto matrixStore = cast<tta::MatrixStoreFromRegOp>(op);
    SmallVector<int32_t> tensorShape(matrixStore.getTensorShape().begin(),
                                     matrixStore.getTensorShape().end());
    ValueRange indices = matrixStore.getIndices();

    int sliceSize = 0;
    if (dim != DataPartitionScheme::noOpPartitionDim) {
      assert(dim < tensorShape.size() &&
             "matrix_store partition dim exceeds tensorShape rank");
      assert(tensorShape[dim] % static_cast<int>(numOfPartitions) == 0 &&
             "matrix_store tensorShape not divisible by WASP partitions");
      sliceSize = tensorShape[dim] / static_cast<int>(numOfPartitions);
      tensorShape[dim] = sliceSize;

      if (offset != 0) {
        assert(static_cast<unsigned>(dim) < indices.size() &&
               "matrix_store missing index for partition dim");
        Value idx = indices[dim];
        Value mapped = mappings.lookupOrNull(idx);
        if (!mapped)
          mapped = idx;
        builder.setInsertionPoint(op);
        Value offVal = builder.createWithAsyncTaskIds<arith::ConstantIntOp>(
            op->getLoc(), offset * sliceSize, 32);
        Value newIdx = builder.createWithAsyncTaskIds<arith::AddIOp>(
            op->getLoc(), mapped, offVal);
        // Remap only for this store clone — do not replace other uses of the
        // block offset (e.g. producers) in this partition's mapping.
        mappings.map(idx, newIdx);
        reverseMappings.map(newIdx, idx);
      }
    }

    newOp = cloneAndSetResultType(op);
    if (dim != DataPartitionScheme::noOpPartitionDim) {
      newOp->setAttr("tensorShape",
                     builder.getDenseI32ArrayAttr(tensorShape));
    }
  } else if (isa<DescriptorLoadOp, DescriptorStoreOp>(op)) {
    SmallVector<int64_t> shape;
    Value coordVal;
    if (auto loadOp = dyn_cast<DescriptorLoadOp>(op)) {
      sliceOp(loadOp.getDesc(), offset, mappings, reverseMappings,
              partitionScheme);
      coordVal = loadOp.getIndices()[dim];
      shape = getShape(loadOp.getResult());
    } else if (auto storeOp = dyn_cast<DescriptorStoreOp>(op)) {
      sliceOp(storeOp.getDesc(), offset, mappings, reverseMappings,
              partitionScheme);
      coordVal = storeOp.getIndices()[dim];
      shape = getShape(storeOp.getSrc());
    }
    auto newCoordVal = coordVal;
    if (offset) {
      builder.setInsertionPointAfter(coordVal.getDefiningOp());
      Value offsetVal = builder.createWithAsyncTaskIds<arith::ConstantIntOp>(
          op->getLoc(), offset * shape[dim] / numOfPartitions, 32);
      newCoordVal = builder.createWithAsyncTaskIds<arith::AddIOp>(
          op->getLoc(), coordVal, offsetVal);
      mappings.map(coordVal, newCoordVal);
      reverseMappings.map(newCoordVal, coordVal);
    }

    newOp = cloneAndSetResultType(op);
    if (isa<DescriptorLoadOp>(op)) {
      // map load result
      auto v = op->getResult(0);
      auto newV = newOp->getResult(0);
      mappings.map(v, newV);
      reverseMappings.map(newV, v);
    }
  } else if (auto tensorDescOp = dyn_cast<MakeTensorDescOp>(op)) {
    newOp = cloneAndSetResultType(op);
  } else if (auto mlsOp = dyn_cast<tta::MatrixLoadToLocalOp>(op)) {
    bool shareFullTileMls = !partitionScheme.producerSliced;
    if (shareFullTileMls) {
      if (Operation *existing = partitionScheme.sharedMlsClones.lookup(op)) {
        mappings.map(op, existing);
        reverseMappings.map(existing, op);
        for (auto [oldValue, newValue] :
             llvm::zip(op->getResults(), existing->getResults())) {
          mappings.map(oldValue, newValue);
          reverseMappings.map(newValue, oldValue);
        }
        return existing;
      }
    }

    auto originalTaskIds = hcu::getAsyncTaskIdsFromAttr(op);
    builder.setAsynTaskIdsFromArray(originalTaskIds);
    sliceOp(mlsOp.getDest(), offset, mappings, reverseMappings, partitionScheme);
    sliceOp(mlsOp.getBase(), offset, mappings, reverseMappings, partitionScheme);
    for (Value index : mlsOp.getIndices())
      sliceOp(index, offset, mappings, reverseMappings, partitionScheme);
    for (Value shape : mlsOp.getShape())
      sliceOp(shape, offset, mappings, reverseMappings, partitionScheme);
    for (Value stride : mlsOp.getStrides())
      sliceOp(stride, offset, mappings, reverseMappings, partitionScheme);

    SmallVector<int32_t> tensorShape(mlsOp.getTensorShape().begin(),
                                     mlsOp.getTensorShape().end());
    bool sliceMlsWrite =
        dim != DataPartitionScheme::noOpPartitionDim &&
        partitionScheme.producerSliced;
    int sliceSize = 0;
    if (sliceMlsWrite) {
      assert(dim < tensorShape.size() &&
             "MLS partition dim exceeds tensorShape rank");
      sliceSize = tensorShape[dim] / static_cast<int>(numOfPartitions);
      tensorShape[dim] = sliceSize;
    }

    builder.setInsertionPoint(op);
    SmallVector<Value> indices;
    for (auto [index, value] : llvm::enumerate(mlsOp.getIndices())) {
      Value mapped = mappings.lookupOrNull(value);
      if (!mapped)
        mapped = value;
      if (sliceMlsWrite && index == dim && offset != 0) {
        Value offsetValue = builder.createWithAsyncTaskIds<arith::ConstantIntOp>(
            op->getLoc(), offset * sliceSize, 32);
        mapped = builder.createWithAsyncTaskIds<arith::AddIOp>(
            op->getLoc(), mapped, offsetValue);
      }
      indices.push_back(mapped);
    }
    SmallVector<Value> shapeValues;
    for (Value value : mlsOp.getShape()) {
      Value mapped = mappings.lookupOrNull(value);
      shapeValues.push_back(mapped ? mapped : value);
    }
    SmallVector<Value> strideValues;
    for (Value value : mlsOp.getStrides()) {
      Value mapped = mappings.lookupOrNull(value);
      strideValues.push_back(mapped ? mapped : value);
    }
    Value base = mappings.lookupOrNull(mlsOp.getBase());
    if (!base)
      base = mlsOp.getBase();
    Value dest = mappings.lookupOrNull(mlsOp.getDest());
    assert(dest && "MLS dest must be mapped before matrix_load_to_local");
    auto clonedMls = builder.createWithAsyncTaskIds<tta::MatrixLoadToLocalOp>(
        op->getLoc(), base, shapeValues, strideValues, tensorShape, indices,
        mlsOp.getBoundaryCheck(), mlsOp.getCache(), mlsOp.getEvict(),
        mlsOp.getIsVolatile(), dest, Value());
    if (partitionScheme.producerSliced)
      hcu::setAsyncTaskIds(clonedMls, sliceTaskIds);
    else
      hcu::setAsyncTaskIds(clonedMls, originalTaskIds);
    if (auto partitionAttr = op->getAttr("ttg.partition"))
      clonedMls->setAttr("ttg.partition", partitionAttr);

    if (auto oldEncoding =
            op->getAttrOfType<tta::MlsEncodingAttr>(
                tta::MlsEncodingAttr::getMnemonic())) {
      SmallVector<unsigned> mlsTile(oldEncoding.getMlsTile().begin(),
                                    oldEncoding.getMlsTile().end());
      SmallVector<unsigned> order(oldEncoding.getOrder().begin(),
                                  oldEncoding.getOrder().end());
      unsigned oldWarps = 1;
      for (unsigned warps : oldEncoding.getWarpsPerCTA())
        oldWarps *= warps;
      SmallVector<unsigned> newWarpsPerCTA;
      if (!sliceMlsWrite) {
        newWarpsPerCTA.assign(oldEncoding.getWarpsPerCTA().begin(),
                              oldEncoding.getWarpsPerCTA().end());
      } else {
        unsigned warpsPerPart =
            std::max<unsigned>(1, oldWarps / numOfPartitions);
        SmallVector<int64_t> slicedShape(tensorShape.begin(),
                                         tensorShape.end());
        if (!mlsTileFitsShape(mlsTile, slicedShape, warpsPerPart)) {
          mlsTile = reselectMlsTileForShape(
              oldEncoding.getOpIdx(),
              opIdxKMajor(oldEncoding.getOpIdx(), order),
              oldEncoding.getElemBitWidth(),
              static_cast<MlsElemBitTyKind>(oldEncoding.getElemBitTyKind()),
              oldEncoding.getVersion(), slicedShape, warpsPerPart, mlsTile);
        }
        newWarpsPerCTA = warpsPerCTAMatrixLoad(
            slicedShape, mlsTile, order, warpsPerPart);
      }
      auto newEncoding = tta::MlsEncodingAttr::get(
          op->getContext(), oldEncoding.getOpIdx(), mlsTile,
          oldEncoding.getElemBitWidth(), oldEncoding.getElemBitTyKind(),
          oldEncoding.getAlt2Kind(), oldEncoding.getVersion(), order,
          newWarpsPerCTA);
      clonedMls->setAttr(tta::MlsEncodingAttr::getMnemonic(), newEncoding);
    }

    mappings.map(op, clonedMls.getOperation());
    reverseMappings.map(clonedMls.getOperation(), op);
    mappings.map(op->getResult(0), clonedMls.getResult());
    reverseMappings.map(clonedMls.getResult(), op->getResult(0));
    newOp = clonedMls.getOperation();
    if (shareFullTileMls)
      partitionScheme.sharedMlsClones[op] = newOp;
    builder.setAsynTaskIdsFromArray(sliceTaskIds);
  } else if (isa<AsyncCommitGroupOp, AsyncWaitOp>(op)) {
    bool shareFullTileMls = !partitionScheme.producerSliced;
    if (shareFullTileMls) {
      if (Operation *existing = partitionScheme.sharedMlsClones.lookup(op)) {
        mappings.map(op, existing);
        reverseMappings.map(existing, op);
        for (auto [oldValue, newValue] :
             llvm::zip(op->getResults(), existing->getResults())) {
          mappings.map(oldValue, newValue);
          reverseMappings.map(newValue, oldValue);
        }
        return existing;
      }
    }
    auto originalTaskIds = hcu::getAsyncTaskIdsFromAttr(op);
    builder.setAsynTaskIdsFromArray(originalTaskIds);
    for (Value operand : op->getOperands())
      sliceOp(operand, offset, mappings, reverseMappings, partitionScheme);
    newOp = cloneAndSetResultType(op);
    if (partitionScheme.producerSliced)
      hcu::setAsyncTaskIds(newOp, sliceTaskIds);
    else
      hcu::setAsyncTaskIds(newOp, originalTaskIds);
    if (auto partitionAttr = op->getAttr("ttg.partition"))
      newOp->setAttr("ttg.partition", partitionAttr);
    if (shareFullTileMls)
      partitionScheme.sharedMlsClones[op] = newOp;
    builder.setAsynTaskIdsFromArray(sliceTaskIds);
  } else if (auto memDescIndexOp = dyn_cast<MemDescIndexOp>(op)) {
    Value parent = memDescIndexOp.getSrc();
    if (isMlsSharedValue(op->getResult(0))) {
      assert(partitionScheme.producerSliced &&
             "OneP2C MLS MemDescIndex should be identity-mapped");
      Operation *parentOp = parent.getDefiningOp();
      if (parentOp && partitionScheme.ops.contains(parentOp)) {
        sliceOp(parent, offset, mappings, reverseMappings, partitionScheme);
      } else if (auto parentAlloc = dyn_cast_or_null<LocalAllocOp>(parentOp)) {
        if (isa<HCUMlsSharedEncodingAttr>(
                cast<MemDescType>(parentAlloc.getType()).getEncoding()) &&
            !mappings.contains(parentAlloc)) {
          unsigned parentDim = dim + 1;
          auto memTy = cast<MemDescType>(parentAlloc.getType());
          SmallVector<int64_t> shape(memTy.getShape().begin(),
                                     memTy.getShape().end());
          assert(parentDim < shape.size() &&
                 "MLS parent partition dim out of range");
          shape[parentDim] /= numOfPartitions;
          auto slicedTy = MemDescType::get(
              shape, memTy.getElementType(), memTy.getEncoding(),
              memTy.getMemorySpace(), memTy.getMutableMemory());
          builder.setInsertionPoint(parentAlloc);
          auto originalTaskIds = hcu::getAsyncTaskIdsFromAttr(parentAlloc);
          builder.setAsynTaskIdsFromArray(originalTaskIds);
          auto newAlloc = builder.createWithAsyncTaskIds<LocalAllocOp>(
              parentAlloc.getLoc(), slicedTy);
          hcu::setAsyncTaskIds(newAlloc, originalTaskIds);
          if (auto partitionAttr = parentAlloc->getAttr("ttg.partition"))
            newAlloc->setAttr("ttg.partition", partitionAttr);
          mappings.map(parentAlloc.getOperation(), newAlloc.getOperation());
          reverseMappings.map(newAlloc.getOperation(),
                              parentAlloc.getOperation());
          mappings.map(parentAlloc.getResult(), newAlloc.getResult());
          reverseMappings.map(newAlloc.getResult(), parentAlloc.getResult());
          builder.setAsynTaskIdsFromArray(sliceTaskIds);
        }
      }
    } else if (partitionScheme.producerSliced &&
               dim != DataPartitionScheme::noOpPartitionDim) {
      sliceOp(parent, offset, mappings, reverseMappings, partitionScheme);
    }
    builder.setInsertionPoint(op);
    newOp = builder.clone(*op, mappings);
    if (isMlsSharedValue(op->getResult(0))) {
      auto originalTaskIds = hcu::getAsyncTaskIdsFromAttr(op);
      hcu::setAsyncTaskIds(newOp, originalTaskIds);
      if (auto partitionAttr = op->getAttr("ttg.partition"))
        newOp->setAttr("ttg.partition", partitionAttr);
    } else if (partitionScheme.producerSliced) {
      hcu::setAsyncTaskIds(newOp, sliceTaskIds);
      if (auto partitionAttr = op->getAttr("ttg.partition"))
        newOp->setAttr("ttg.partition", partitionAttr);
    } else {
      hcu::setAsyncTaskIds(newOp, sliceTaskIds);
    }
    mappings.map(op, newOp);
    reverseMappings.map(newOp, op);
    for (auto [oldValue, newValue] :
         llvm::zip(op->getResults(), newOp->getResults())) {
      if (isMlsSharedValue(oldValue) || partitionScheme.producerSliced) {
        Value mappedParent = mappings.lookupOrNull(parent);
        auto parentType = cast<MemDescType>(
            (mappedParent ? mappedParent : parent).getType());
        SmallVector<int64_t> resultShape(parentType.getShape().begin() + 1,
                                         parentType.getShape().end());
        newValue.setType(MemDescType::get(
            resultShape, parentType.getElementType(), parentType.getEncoding(),
            parentType.getMemorySpace(), parentType.getMutableMemory()));
      }
      mappings.map(oldValue, newValue);
      reverseMappings.map(newValue, oldValue);
    }
  } else if (auto tensorDescOp = dyn_cast<ttng::ReinterpretTensorDescOp>(op)) {
    newOp = cloneAndSetResultType(op);
  } else if (isa<TransOp, MemDescTransOp>(op)) {
    sliceOp(op->getOperand(0), offset, mappings, reverseMappings,
            partitionScheme);
    builder.setInsertionPoint(op);
    auto v = op->getResult(0);
    SmallVector<int64_t> shape = getShape(v.getType());
    int sliceSize = shape[dim] / numOfPartitions;
    shape[dim] = sliceSize;
    Type newType;
    if (auto descType = dyn_cast<MemDescType>(v.getType())) {
      newType = MemDescType::get(
          shape, descType.getElementType(), descType.getEncoding(),
          descType.getMemorySpace(), descType.getMutableMemory());
    } else if (auto tensorType = dyn_cast<RankedTensorType>(v.getType())) {
      Attribute newEncoding =
          repairMfmaEncodingForShape(tensorType.getEncoding(), shape);
      newType = RankedTensorType::get(shape, tensorType.getElementType(),
                                      newEncoding);
    } else {
      llvm_unreachable("unsupported type");
    }
    builder.setInsertionPoint(op);
    newOp = builder.clone(*op, mappings);
    hcu::setAsyncTaskIds(newOp, sliceTaskIds);
    auto newV = newOp->getResult(0);
    newV.setType(newType);
    mappings.map(v, newV);
    reverseMappings.map(newV, v);
  } else if (isa<DotOpInterface>(op)) {
    assert(partitionScheme.dotPartitionOperand.contains(op) &&
           "no operand info");
    unsigned opndIndx = partitionScheme.dotPartitionOperand[op];
    LDBG("slicing operand " << opndIndx << "\n");
    sliceOp(op->getOperand(opndIndx), offset, mappings, reverseMappings,
            partitionScheme);
    if (partitionScheme.producerSliced ||
        (dim == 0 && opndIndx == 1) ||
        (dim == 1 && opndIndx == 0)) {
      // slice the other operand
      unsigned otherOpndIndx = 1 - opndIndx;
      LDBG("slicing operand " << otherOpndIndx << "\n");
      sliceOp(op->getOperand(otherOpndIndx), offset, mappings, reverseMappings,
              partitionScheme);
    }
    if (auto scaled = dyn_cast<triton::DotScaledOp>(op))
      for (auto [side, scale] : llvm::enumerate(
               SmallVector<Value>{scaled.getAScale(), scaled.getBScale()}))
        if (scale && (side == opndIndx || partitionScheme.producerSliced))
          sliceOp(scale, offset, mappings, reverseMappings, partitionScheme);
    // Hanlde accumulator
    Value accumulator = cast<DotOpInterface>(op)->getOperand(2);
    sliceOp(accumulator, offset, mappings, reverseMappings, partitionScheme);
    newOp = cloneAndSetResultType(op);
    if (newOp->getNumOperands() >= 3 && !newOp->getResults().empty()) {
      Type accumulatorType = newOp->getOperand(2).getType();
      if (newOp->getResult(0).getType() != accumulatorType)
        newOp->getResult(0).setType(accumulatorType);
      auto accumulatorTensorType =
          dyn_cast<RankedTensorType>(accumulatorType);
      if (accumulatorTensorType &&
          isa<AMDMfmaEncodingAttr>(accumulatorTensorType.getEncoding())) {
        Attribute repairedMfma = accumulatorTensorType.getEncoding();
        for (unsigned operandIndex : {0u, 1u}) {
          Value operand = newOp->getOperand(operandIndex);
          auto operandTensorType =
              dyn_cast<RankedTensorType>(operand.getType());
          if (!operandTensorType)
            continue;
          auto dotEncoding =
              dyn_cast<DotOperandEncodingAttr>(operandTensorType.getEncoding());
          if (!dotEncoding)
            continue;
          auto newDotEncoding = DotOperandEncodingAttr::get(
              dotEncoding.getContext(), dotEncoding.getOpIdx(), repairedMfma,
              dotEncoding.getKWidth(), dotEncoding.getMlsScaledExt());
          if (newDotEncoding == Attribute(dotEncoding))
            continue;
          operand.setType(RankedTensorType::get(
              operandTensorType.getShape(), operandTensorType.getElementType(),
              newDotEncoding));
        }
      }
    }
  } else if (auto forOp = dyn_cast<scf::ForOp>(op)) {
    // Add new loop arguments
    SmallVector<Value> newLoopArgs;
    for (auto initArg : forOp.getInitArgs())
      newLoopArgs.push_back(initArg);
    DenseMap<int, int> newArgIdices;
    for (unsigned i = 0; i < forOp.getInitArgs().size(); i++) {
      auto initArg = forOp.getInitArgs()[i];
      Value newInitArg;
      auto newInitArgOp =
          sliceOp(initArg, offset, mappings, reverseMappings, partitionScheme);
      if (auto bbArg = dyn_cast<BlockArgument>(initArg)) {
        // find the corresponding new block argument
        Block *parentBlock = bbArg.getOwner();
        unsigned argIndex = parentBlock->getNumArguments();
        for (unsigned i = 0; i < parentBlock->getNumArguments(); ++i) {
          if (parentBlock->getArgument(i) == bbArg) {
            argIndex = i;
            break;
          }
        }
        assert(argIndex < parentBlock->getNumArguments() &&
               "new init argment not found");
        Region *parentRegion = parentBlock->getParent();
        Region &newParentRegion =
            newInitArgOp->getRegion(parentRegion->getRegionNumber());
        newInitArg = parentRegion->getArgument(argIndex);
      } else {
        newInitArg = mappings.lookupOrNull(initArg);
      }

      if (newInitArg) {
        assert(newInitArg != initArg && "value not sliced");
        newLoopArgs.append({newInitArg});
        forOp.getBody()->insertArgument(forOp.getBody()->getNumArguments(),
                                        newInitArg.getType(), forOp.getLoc());
        newArgIdices[i] = newLoopArgs.size() - 1;
      }
    }

    // Create newForOp and take the region of forOp
    builder.setInsertionPoint(op);
    auto newForOp = builder.createWithAsyncTaskIds<scf::ForOp>(
        forOp.getLoc(), forOp.getLowerBound(), forOp.getUpperBound(),
        forOp.getStep(), newLoopArgs);
    assert(newForOp.getRegionIterArgs().size() ==
           newForOp.getInitArgs().size());
    newForOp->setAttrs(forOp->getAttrs());
    partitionScheme.ops.insert(newForOp);
    newOp = newForOp;

    // Replace forOp with newForOp
    newForOp.getRegion().takeBody(forOp.getRegion());
    for (unsigned i = 0; i < forOp.getNumResults(); ++i)
      forOp.getResult(i).replaceAllUsesWith(newForOp.getResult(i));
    op->setAttr("to_be_removed", builder.getUnitAttr());

    // Map new loop arguments
    for (auto argIndex : newArgIdices) {
      Value v = newForOp.getResult(argIndex.first);
      Value newV = newForOp.getResult(argIndex.second);
      mappings.map(v, newV);
      reverseMappings.map(newV, v);

      auto regionArg = newForOp.getRegionIterArg(argIndex.first);
      auto newRegionArg = newForOp.getRegionIterArg(argIndex.second);
      mappings.map(regionArg, newRegionArg);
      reverseMappings.map(newRegionArg, regionArg);
    }
  } else if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
    // Slice the yield op and update if results
    auto thenYieldOp = ifOp.thenYield();
    auto elseYieldOp = ifOp.elseYield();
    auto newThenYieldOp = sliceOp(thenYieldOp, offset, mappings,
                                  reverseMappings, partitionScheme);
    sliceOp(elseYieldOp, offset, mappings, reverseMappings, partitionScheme);
    assert(newThenYieldOp->getNumOperands() > ifOp->getNumResults() &&
           "no need to slice if op");
    // Clone ifOp with updated results but re-use the original regions.
    builder.setInsertionPoint(op);
    SmallVector<Type, 4> newResultTypes;
    for (auto thenResult : thenYieldOp.getResults()) {
      newResultTypes.push_back(thenResult.getType());
    }
    auto newIfOp = scf::IfOp::create(builder, ifOp.getLoc(), newResultTypes,
                                     ifOp.getCondition());
    // Move the original regions to the cloned operation.
    newIfOp.getThenRegion().takeBody(ifOp.getThenRegion());
    newIfOp.getElseRegion().takeBody(ifOp.getElseRegion());
    newOp = newIfOp;
    newIfOp->setAttrs(ifOp->getAttrs());
    partitionScheme.ops.insert(newIfOp);
    ifOp->setAttr("to_be_removed", builder.getUnitAttr());

    // Replace ifOp with newIfOp
    for (unsigned i = 0; i < ifOp.getNumResults(); ++i)
      ifOp.getResult(i).replaceAllUsesWith(newIfOp.getResult(i));

    // Map if results based on the mapping for yield
    for (auto &v : thenYieldOp->getOpOperands()) {
      auto newV = mappings.lookupOrNull(v.get());
      if (newV) {
        int operandIndex = v.getOperandNumber();
        // find the corresponding operand index of newV in newYieldOp
        int newOperandIndex = -1;
        for (int i = 0; i < newThenYieldOp->getNumOperands(); ++i) {
          if (newThenYieldOp->getOperand(i) == newV) {
            newOperandIndex = i;
            break;
          }
        }
        assert(newOperandIndex >= 0 && "newV not found in newYieldOp");
        auto newResult = newIfOp.getResult(operandIndex);
        auto newSlicedResult = newIfOp.getResult(newOperandIndex);
        mappings.map(newResult, newSlicedResult);
        reverseMappings.map(newSlicedResult, newResult);
      }
    }
  } else if (auto yieldOp = dyn_cast<scf::YieldOp>(op)) {
    int num = yieldOp.getNumOperands();
    for (int i = 0; i < num; i++) {
      auto operand = yieldOp.getOperand(i);
      sliceOp(operand, offset, mappings, reverseMappings, partitionScheme);
      if (auto newV = mappings.lookupOrNull(operand))
        yieldOp->insertOperands(op->getNumOperands(), newV);
    }
    newOp = op;
  } else if (auto reduceOp = dyn_cast<ReduceOp>(op)) {
    assert(reduceOp.getAxis() != dim &&
           "reduce should not happen on the partitioned dimension");
    for (Value operand : op->getOperands())
      sliceOp(operand, offset, mappings, reverseMappings, partitionScheme);
    newOp = cloneAndSetResultType(op);
    // recursively set async task ids for child ops
    newOp->walk(
        [&](Operation *childOp) { hcu::setAsyncTaskIds(childOp, sliceTaskIds); });
  } else {
    llvm_unreachable("unsupported op type");
  }

  LLVM_DEBUG({
    LDBG("resulting");
    newOp->dump();
  });
  mappings.map(op, newOp);
  reverseMappings.map(newOp, op);
  return newOp;
}

static Operation *sliceOp(Value v, int offset, IRMapping &mappings,
                          IRMapping &reverseMappings,
                          DataPartitionScheme &partitionScheme) {
  if (auto op = v.getDefiningOp()) {
    return sliceOp(op, offset, mappings, reverseMappings, partitionScheme);
  } else {
    assert(isa<BlockArgument>(v) && "value is not an operation or block ");
    auto bbArg = cast<BlockArgument>(v);
    Operation *bbAargOwner = bbArg.getOwner()->getParentOp();
    return sliceOp(bbAargOwner, offset, mappings, reverseMappings,
                   partitionScheme);
  }
}

static void eraseOpAndNested(Operation *op) {
  SmallVector<Operation *> nestedOps;
  op->walk([&](Operation *nested) {
    if (nested != op)
      nestedOps.push_back(nested);
  });
  DenseSet<Operation *> remaining(nestedOps.begin(), nestedOps.end());
  while (!remaining.empty()) {
    Operation *candidate = nullptr;
    for (Operation *nested : llvm::reverse(nestedOps)) {
      if (!remaining.contains(nested))
        continue;
      bool hasNestedOps = false;
      for (Region &region : nested->getRegions()) {
        for (Block &block : region) {
          for (Operation &child : block) {
            if (remaining.contains(&child)) {
              hasNestedOps = true;
              break;
            }
          }
          if (hasNestedOps)
            break;
        }
        if (hasNestedOps)
          break;
      }
      if (hasNestedOps)
        continue;

      bool hasInternalUsers = false;
      for (Value result : nested->getResults()) {
        for (Operation *user : result.getUsers()) {
          if (remaining.contains(user)) {
            hasInternalUsers = true;
            break;
          }
        }
        if (hasInternalUsers)
          break;
      }
      if (!hasInternalUsers) {
        candidate = nested;
        break;
      }
    }
    if (!candidate)
      break;
    remaining.erase(candidate);
    candidate->erase();
  }
  op->erase();
}

static bool doDeepCleanup(triton::FuncOp &funcOp,
                          DataPartitionScheme &partitionScheme) {
  SmallVector<Operation *> opsToDelete;
  DenseSet<Operation *> opsCanBeTriviallyDead;

  do {
    opsToDelete.clear();
    opsCanBeTriviallyDead.clear();

    // Identify root ops that are not used so to be deleted.
    funcOp.walk([&](Operation *op) {
      if (isa<scf::YieldOp>(op))
        return;
      if (!partitionScheme.ops.contains(op))
        return;

      // Ignore the side effect of ops that are already sliced. The
      // resulting ops preserve the side effect.
      if (!isMemoryEffectFree(op))
        opsCanBeTriviallyDead.insert(op);

      bool notUsed = true;
      for (auto result : op->getResults()) {
        if (!result.getUsers().empty()) {
          notUsed = false;
          break;
        }
      }
      if (notUsed)
        opsToDelete.push_back(op);
    });

    LLVM_DEBUG({
      LDBG("opsToDelete:\n");
      for (auto op : opsToDelete) {
        LDBG("op: ");
        op->dump();
      }
      LDBG("\n");
    });

    if (opsToDelete.empty())
      return true;

    // Delete root ops.
    for (auto op : opsToDelete) {
      partitionScheme.ops.remove(op);
      eraseOpAndNested(op);
    }

    LLVM_DEBUG({
      LDBG("prior to loop arg deletion:");
      funcOp.dump();
    });

    // delete block arguments
    RewritePatternSet cleanUpPatterns(funcOp.getContext());
    populateForOpDeadArgumentElimination(cleanUpPatterns);
    scf::IfOp::getCanonicalizationPatterns(cleanUpPatterns,
                                           funcOp.getContext());
    GreedyRewriteConfig cleanupConfig;
    cleanupConfig.setUseTopDownTraversal(true);
    cleanupConfig.setRegionSimplificationLevel(
        GreedySimplifyRegionLevel::Normal);
    if (applyPatternsGreedily(funcOp, std::move(cleanUpPatterns),
                              cleanupConfig).failed()) {
      return false;
    }
  } while (!opsToDelete.empty());
  return true;
}

static bool doDataPartition(triton::FuncOp &funcOp,
                            unsigned numConsumerGroups) {
  DataPartitionScheme partitionScheme;
  auto topology = hcuMls::getWaspTopologyFromModule(funcOp);
  partitionScheme.producerSliced =
      topology && topology->producerSliced();
  if (!computePartitionScheme(funcOp, partitionScheme)) {
    if (numConsumerGroups > 1) {
      LDBG("computePartitionScheme failed when requested");
      funcOp.emitError(
          "WASP data partitioning failed to compute a valid consumer split");
      return false;
    }
    return true;
  }

  bool hasLocalStoreOp = false;
  for (auto *op : partitionScheme.ops) {
    if (isa<triton::gpu::LocalStoreOp>(op)) {
      hasLocalStoreOp = true;
      break;
    }
  }
  if (hasLocalStoreOp && !partitionScheme.producerSliced) {
    LDBG("local store op found, skipping data partition");
    return true;
  }

  // Rewrite the rematerialized ops.
  LDBG("Rewriting rematerialized Ops");
  rewriteRematerializedOps(funcOp, partitionScheme);
  LLVM_DEBUG({
    LDBG("After rewriting rematerialized Ops:");
    funcOp.dump();
    LDBG("\n");
    LDBG(" Final parition scheme:\n");
    partitionScheme.dump();
  });

  // Slice the ops.
  for (int i = 0; i < partitionScheme.numPartitions; i++) {
    IRMapping mappings, reverseMappings;
    LDBG("partitioning op for task " << i + 1 << ":\n");
    int numOps = partitionScheme.ops.size();
    for (int j = 0; j < numOps; j++) {
      auto op = partitionScheme.ops[j];
      sliceOp(op, i, mappings, reverseMappings, partitionScheme);
    }

    // clean up
    LLVM_DEBUG({
      LDBG("prior to clean up:");
      funcOp.dump();
    });
    SmallVector<Operation *> opsToDelete;
    for (auto op : partitionScheme.ops) {
      if (op->hasAttr("to_be_removed"))
        opsToDelete.push_back(op);
    }
    for (auto op : opsToDelete) {
      partitionScheme.ops.remove(op);
      eraseOpAndNested(op);
    }
  }

  LLVM_DEBUG({
    LDBG("prior to final cleanup:");
    funcOp.dump();
  });

  // Make sure original ops are not used
  if (!doDeepCleanup(funcOp, partitionScheme)) {
    LDBG("final cleanup failed");
    funcOp.emitError("WASP data partitioning failed during final cleanup");
    return false;
  }

  syncMfmaFamilyEncodings(funcOp);

  // Make sure original ops are not used
  LLVM_DEBUG({
    LDBG("after partition");
    funcOp.dump();
    LDBG("\n");
  });

  fixTaskId(funcOp);
  return true;
}

} // namespace mlir
namespace mlir::triton::gpu {
#define GEN_PASS_DEF_TRITONGPUDATAPARTITION
#include "triton/Dialect/TritonGPU/Transforms/Passes.h.inc"
} // namespace mlir::triton::gpu

namespace {
// HCU-specific data partition pass that reuses the generic data partition
// algorithm above to split work along the data dimension before lowering
// warp-specialized loops into warp groups.
struct TritonGPUDataPartition
    : mlir::triton::gpu::impl::TritonGPUDataPartitionBase<
          TritonGPUDataPartition> {
  using mlir::triton::gpu::impl::TritonGPUDataPartitionBase<
      TritonGPUDataPartition>::TritonGPUDataPartitionBase;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    auto topology = hcuMls::getWaspTopologyFromModule(mod);
    if (mod->hasAttr(hcuMls::kWaspPartitionWarpsAttrName) && !topology) {
      mod.emitError("invalid hcu.wasp_partition_warps attribute");
      return signalPassFailure();
    }
    if (topology && !topology->hasSplitConsumers())
      return;
    unsigned numConsumerGroups =
        topology ? topology->numConsumerGroups() : 2;

    // Upstream canonicalization can express expand_dims as a reshape with
    // linear encodings. Restore the explicit singleton axis so the partition
    // analysis below can propagate dimensions as it does for expand_dims.
    SmallVector<ReshapeOp> reshapes;
    mod.walk([&](ReshapeOp op) { reshapes.push_back(op); });
    for (ReshapeOp op : reshapes) {
      auto srcType = op.getSrc().getType();
      auto dstType = op.getType();
      auto dstEncoding =
          dyn_cast<DistributedEncodingTrait>(dstType.getEncoding());
      if (!dstEncoding || dstType.getRank() != srcType.getRank() + 1)
        continue;
      for (unsigned axis = 0; axis < dstType.getRank(); ++axis) {
        if (dstType.getShape()[axis] != 1)
          continue;
        SmallVector<int64_t> shape(dstType.getShape());
        shape.erase(shape.begin() + axis);
        if (ArrayRef<int64_t>(shape) != srcType.getShape())
          continue;
        OpBuilder builder(op);
        auto sliceType = RankedTensorType::get(
            shape, srcType.getElementType(),
            SliceEncodingAttr::get(op.getContext(), axis, dstEncoding));
        Value src = op.getSrc();
        if (srcType != sliceType) {
          auto cvt =
              ConvertLayoutOp::create(builder, op.getLoc(), sliceType, src);
          if (auto ids = op->getAttr("async_task_id"))
            cvt->setAttr("async_task_id", ids);
          src = cvt;
        }
        auto expand = ExpandDimsOp::create(builder, op.getLoc(), src, axis);
        if (auto ids = op->getAttr("async_task_id"))
          expand->setAttr("async_task_id", ids);
        op.replaceAllUsesWith(expand.getResult());
        op.erase();
        break;
      }
    }

    WalkResult result = mod.walk([&](triton::FuncOp funcOp) {
      if (!doDataPartition(funcOp, numConsumerGroups))
        return WalkResult::interrupt();
      return WalkResult::advance();
    });

    if (result.wasInterrupted())
      signalPassFailure();
  }
};
} // namespace
