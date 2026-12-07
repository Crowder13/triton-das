// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include "TritonHCU/Passes.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/IR/BuiltinOps.h"

namespace mlir {
#define GEN_PASS_DEF_TRITONHCUDISABLEEBARRIER
#include "TritonHCU/Passes.h.inc"

class DisableEbarrierPass
    : public impl::TritonHCUDisableEbarrierBase<DisableEbarrierPass> {
public:
  void runOnOperation() override {
    ModuleOp mod = getOperation();

    auto result = mod.walk([&](Operation *op) {
      if (!isa<ROCDL::HCUEbarrierArriveOp, ROCDL::HCUEbarrierSyncOp,
               ROCDL::HCUEbarrierAndOp, ROCDL::HCUEbarrierOrOp,
               ROCDL::HCUEbarrierPopcOp, ROCDL::HCUEbarrierObjectOp>(op))
        return WalkResult::advance();
      op->emitError("TRITON_DISABLE_EBARRIER=1 forbids explicit ebarrier "
                    "operations; use a native synchronization protocol");
      return WalkResult::interrupt();
    });
    if (result.wasInterrupted())
      return signalPassFailure();

  }
};

} // namespace mlir
