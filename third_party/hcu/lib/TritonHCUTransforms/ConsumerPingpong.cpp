#include "TritonHCU/Passes.h"
#include "TritonHCU/WaspSplitPlan.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;
namespace hcu = mlir::triton::HCU;

namespace mlir {
#define GEN_PASS_DEF_TRITONHCUCONSUMERPINGPONG
#include "TritonHCU/Passes.h.inc"
} // namespace mlir

namespace {

static void insertClusterBarrier(OpBuilder &builder, Location loc) {
  ROCDL::SchedBarrier::create(builder, loc, ROCDL::SchedGroupMask::none);
  auto barrier = ROCDL::SBarrierOp::create(builder, loc);
  barrier->setAttr(hcu::kConsumerPingpongBarrierAttrName,
                   builder.getUnitAttr());
}

static void insertConditionalClusterBarrier(OpBuilder &builder, Location loc,
                                            Value condition) {
  auto ifOp = scf::IfOp::create(builder, loc, condition,
                                /*withElseRegion=*/false);
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
  insertClusterBarrier(builder, loc);
}

static bool isPingpongBarrier(Operation *op) {
  return op && isa<ROCDL::SBarrierOp>(op) &&
         op->hasAttr(hcu::kConsumerPingpongBarrierAttrName);
}

static LogicalResult pingpongConsumerLoop(scf::ForOp forOp, bool isTail) {
  SmallVector<Operation *> dots;
  for (Operation &op : *forOp.getBody()) {
    if (isa<DotOpInterface>(&op))
      dots.push_back(&op);
  }
  if (dots.size() != 1)
    return success();

  Operation *dot = dots.front();
  if (isPingpongBarrier(dot->getPrevNode()))
    return success();

  OpBuilder builder(forOp);
  Location loc = dot->getLoc();

  if (isTail) {
    builder.setInsertionPoint(forOp);
    Value nonEmpty = arith::CmpIOp::create(
        builder, forOp.getLoc(), arith::CmpIPredicate::slt,
        forOp.getLowerBound(), forOp.getUpperBound());
    insertConditionalClusterBarrier(builder, forOp.getLoc(), nonEmpty);
  }

  builder.setInsertionPoint(dot);
  insertClusterBarrier(builder, loc);
  ROCDL::SetPrioOp::create(builder, loc, /*priority=*/1);

  builder.setInsertionPointAfter(dot);
  ROCDL::SetPrioOp::create(builder, loc, /*priority=*/0);
  if (isTail) {
    Value nextIv = arith::AddIOp::create(
        builder, loc, forOp.getInductionVar(), forOp.getStep());
    Value hasNext = arith::CmpIOp::create(
        builder, loc, arith::CmpIPredicate::slt, nextIv,
        forOp.getUpperBound());
    insertConditionalClusterBarrier(builder, loc, hasNext);
  } else {
    insertClusterBarrier(builder, loc);
  }

  return success();
}

static LogicalResult pingpongMmaPartition(Region *partition, bool isTail) {
  SmallVector<scf::ForOp> loops;
  partition->walk([&](scf::ForOp forOp) { loops.push_back(forOp); });
  for (scf::ForOp forOp : loops) {
    if (failed(pingpongConsumerLoop(forOp, isTail)))
      return failure();
  }
  return success();
}

} // namespace

namespace mlir {

class ConsumerPingpongPass
    : public impl::TritonHCUConsumerPingpongBase<ConsumerPingpongPass> {
public:
  using Base::Base;

  void runOnOperation() override {
    WalkResult result = getOperation().walk([&](WarpSpecializeOp wsOp) {
      auto topology = hcu::WaspTopology::get(wsOp.getPartitionNumWarpsAttr());
      if (!topology) {
        wsOp.emitError("invalid HCU WASP partitionNumWarps");
        return WalkResult::interrupt();
      }
      if (!topology->hasSplitConsumers())
        return WalkResult::advance();
      for (auto [index, partition] :
           llvm::enumerate(wsOp.getPartitionRegions())) {
        if (!topology->isMmaPartition(index))
          continue;
        if (failed(pingpongMmaPartition(
                partition, topology->isMmaTailPartition(index))))
          return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (result.wasInterrupted())
      signalPassFailure();
  }
};

} // namespace mlir
