// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include "TargetInfo.h"
#include "TritonAMDGPUToLLVM/TargetUtils.h"
#include "Utility.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"

#include <algorithm>

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;

namespace {

class HCUFp4ToFpOpPattern : public ConvertOpToLLVMPattern<Fp4ToFpOp> {
  const AMD::TargetInfo &targetInfo;

public:
  HCUFp4ToFpOpPattern(LLVMTypeConverter &converter,
                      const AMD::TargetInfo &targetInfo, PatternBenefit benefit)
      : ConvertOpToLLVMPattern<Fp4ToFpOp>(converter, benefit),
        targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(Fp4ToFpOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    Type elemType = op.getType().getElementType();
    // Preserve 3.9's unique-register packing, including replicated layouts.
    auto inputs = unpackUniqueTensorElements(loc, adaptor.getSrc(), rewriter);
    SmallVector<Value> results;
    results.reserve(inputs.size() * 2);
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    if (!AMD::supportsHCUISAFeature(targetInfo.getArch(),
                                    AMD::HCUISAFeature::CVT_SCALE_PK)) {
      // Match 3.6 for partial groups too; the generic 3.9 base requires four
      // unique packed inputs. HCU's LUT can handle one or two inputs.
      for (unsigned i = 0; i < inputs.size(); i += 4) {
        unsigned count = std::min<unsigned>(4, inputs.size() - i);
        Value packed = b.undef(vec_ty(i8_ty, 4));
        for (unsigned j = 0; j < count; ++j)
          packed = b.insert_element(packed, inputs[i + j], b.i32_val(j));
        auto values = LLVM::AMD::upcast8xMxfp4_SW(
            rewriter, op, elemType.isF16(), packed, amdgpu::ISAFamily::Unknown);
        results.append(values.begin(), values.begin() + count * 2);
      }
    } else {
      Value scale = b.i32_val(127);
      for (Value value : inputs) {
        Value input = b.zext(i32_ty, value);
        Value pair;
        // E8M0 127 is scale=1; src_sel=4 selects the low compact FP4 byte.
        if (elemType.isF16()) {
          pair = ROCDL::HCUCvtScalePkF16Fp4Op::create(
              rewriter, loc, vec_ty(elemType, 2), input, scale,
              /*srcSel=*/4, /*clamp=*/false, /*scaleSel=*/0);
        } else {
          pair = ROCDL::HCUCvtScalePkBf16Fp4Op::create(
              rewriter, loc, vec_ty(i16_ty, 2), input, scale,
              /*srcSel=*/4, /*clamp=*/false, /*scaleSel=*/0);
          pair = b.bitcast(pair, vec_ty(elemType, 2));
        }
        results.push_back(b.extract_element(elemType, pair, b.i32_val(0)));
        results.push_back(b.extract_element(elemType, pair, b.i32_val(1)));
      }
    }
    rewriter.replaceOp(op, packUniqueTensorElements(loc, getTypeConverter(),
                                                    results, rewriter,
                                                    op.getType()));
    return success();
  }
};
} // namespace

namespace mlir::triton::HCU {
void populateFp4ToFpToLLVMPatterns(LLVMTypeConverter &converter,
                                   RewritePatternSet &patterns,
                                   const AMD::TargetInfo &targetInfo,
                                   PatternBenefit benefit) {
  patterns.add<HCUFp4ToFpOpPattern>(converter, targetInfo, benefit);
}
} // namespace mlir::triton::HCU
