#include "Utility.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"

using namespace mlir;

using ::mlir::triton::gpu::AMDWmmaEncodingAttr;
using ::mlir::triton::gpu::getShapePerCTA;
using ::mlir::triton::gpu::isPermutationMatrixLayout;
using ::mlir::triton::gpu::toLinearLayout;

namespace mlir::triton::AMD {
LogicalResult convertAMDFMADot(triton::DotOp op, triton::DotOp::Adaptor adaptor,
                               const LLVMTypeConverter *typeConverter,
                               ConversionPatternRewriter &rewriter);

LogicalResult convertMFMA(triton::DotOp op, triton::DotOp::Adaptor adaptor,
                          const LLVMTypeConverter *typeConverter,
                          ConversionPatternRewriter &rewriter);

LogicalResult convertScaledMFMA(triton::DotScaledOp op,
                                triton::DotScaledOp::Adaptor adaptor,
                                const LLVMTypeConverter *typeConverter,
                                ConversionPatternRewriter &rewriter);

LogicalResult convertWMMA(triton::DotOp op, triton::DotOp::Adaptor adaptor,
                          const LLVMTypeConverter *typeConverter,
                          ConversionPatternRewriter &rewriter);

LogicalResult convertScaledWMMA(triton::DotScaledOp op,
                                triton::DotScaledOp::Adaptor adaptor,
                                const LLVMTypeConverter *typeConverter,
                                ConversionPatternRewriter &rewriter);
} // namespace mlir::triton::AMD

namespace {
struct DotOpConversion : public ConvertOpToLLVMPattern<triton::DotOp> {
  DotOpConversion(LLVMTypeConverter &typeConverter, PatternBenefit benefit,
                  bool restrictToMFMA)
      : ConvertOpToLLVMPattern(typeConverter, benefit),
        restrictToMFMA(restrictToMFMA) {}

  bool restrictToMFMA;

  LogicalResult
  matchAndRewrite(triton::DotOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // D = A * B + C
    auto dType = op.getD().getType();
    auto dEncoding = dType.getEncoding();

    // WMMA is the only path that has been validated against non-permutation
    // (e.g. swizzled-warp) encodings, so handle it up front and then enforce
    // the permutation-matrix invariant for all other paths.
    if (isa<AMDWmmaEncodingAttr>(dEncoding))
      return AMD::convertWMMA(op, adaptor, getTypeConverter(), rewriter);

    if (!isPermutationMatrixLayout(toLinearLayout(dType.getShape(), dEncoding)))
      return rewriter.notifyMatchFailure(op,
                                         "Non-WMMA DotOp result encoding must "
                                         "have a permutation-matrix linear "
                                         "layout");

    if (auto mfma = dyn_cast<AMDMfmaEncodingAttr>(dEncoding)) {
      // HCU patterns validate the instruction's layout capabilities.
      if (restrictToMFMA && mfma.isHCUMmac())
        return failure();
      return AMD::convertMFMA(op, adaptor, getTypeConverter(), rewriter);
    }

    if (isa<BlockedEncodingAttr>(dEncoding))
      return AMD::convertAMDFMADot(op, adaptor, getTypeConverter(), rewriter);

    llvm::report_fatal_error(
        "Unsupported DotOp found when converting TritonGPU to LLVM.");
  }
};

struct ScaledDotOpConversion
    : public ConvertOpToLLVMPattern<triton::DotScaledOp> {
  ScaledDotOpConversion(LLVMTypeConverter &typeConverter, PatternBenefit benefit,
                        bool restrictToMFMA)
      : ConvertOpToLLVMPattern(typeConverter, benefit),
        restrictToMFMA(restrictToMFMA) {}

  bool restrictToMFMA;

  LogicalResult
  matchAndRewrite(triton::DotScaledOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto dType = op.getD().getType();
    auto dEncoding = dType.getEncoding();

    if (isa<AMDWmmaEncodingAttr>(dEncoding))
      return AMD::convertScaledWMMA(op, adaptor, getTypeConverter(), rewriter);

    if (!isPermutationMatrixLayout(toLinearLayout(dType.getShape(), dEncoding)))
      return rewriter.notifyMatchFailure(
          op, "non-WMMA dot encoding must have a permutation-matrix linear "
              "layout");

    if (auto mfma = dyn_cast<AMDMfmaEncodingAttr>(dEncoding)) {
      if (restrictToMFMA && mfma.isHCUMmac())
        return failure();
      return AMD::convertScaledMFMA(op, adaptor, getTypeConverter(), rewriter);
    }

    llvm::report_fatal_error(
        "Unsupported DotScaleOp found when converting TritonGPU to LLVM.");
  }
};
} // namespace

namespace mlir::triton::AMD {
void populateDotOpToLLVMPatterns(LLVMTypeConverter &typeConverter,
                                 RewritePatternSet &patterns,
                                 ModuleAxisInfoAnalysis &axisInfoAnalysis,
                                 PatternBenefit benefit, bool restrictToMFMA) {
  patterns.add<DotOpConversion, ScaledDotOpConversion>(
      typeConverter, benefit, restrictToMFMA);
}
} // namespace mlir::triton::AMD
