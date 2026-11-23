// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#ifndef TRITON_HCU_NATIVE_SCALE_INFO_H
#define TRITON_HCU_NATIVE_SCALE_INFO_H

#include "mlir/IR/BuiltinOps.h"
#include "triton/Tools/LinearLayout.h"
#include "llvm/ADT/DenseMap.h"
#include <array>
#include <optional>

namespace mlir::triton::HCU {

struct ScaleOperandInfo {
  // K/32 column origin of this dot's view in the root scale descriptor.
  int64_t kOffset = 0;
  // B-scale logical N coordinates derived from the interleave2 layout.
  std::optional<triton::LinearLayout> nPermutation;
  // Contiguous Scale Buffer partitions indexed by the consumer's M/N warp.
  // Zero preserves the original storage mapping.
  int64_t numScalePartitions = 0;
  int64_t tilesPerWarp = 0;
};

// Compute consumer geometry and static view origins before dialect conversion.
// Patterns only read the entry for the operation they lower.
using NativeScaleLoweringInfo =
    llvm::DenseMap<Operation *, std::array<ScaleOperandInfo, 2>>;
NativeScaleLoweringInfo analyzeNativeScaleOperands(ModuleOp mod);

} // namespace mlir::triton::HCU
#endif
