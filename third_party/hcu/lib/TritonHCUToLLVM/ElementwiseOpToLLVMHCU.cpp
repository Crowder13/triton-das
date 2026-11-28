#include "TritonHCUToLLVM/PackedConversion.h"
#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "TritonAMDGPUToLLVM/GCNAsmFormat.h"
#include "TritonAMDGPUToLLVM/TargetUtils.h"
#include "third_party/amd/lib/TritonAMDGPUToLLVM/TargetInfo.h"
#include "third_party/amd/lib/TritonAMDGPUToLLVM/Utility.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinTypes.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Conversion/TritonGPUToLLVM/ElementwiseOpToLLVMBase.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

using namespace mlir;
using mlir::triton::HCU::convertFp32PairToPacked;
using mlir::triton::HCU::supportsPackedFp32Downcast;
using mlir::triton::GCNBuilder;

using mlir::triton::gpu::appendOrGetExternFuncOp;
using mlir::triton::gpu::ElementwiseOpConversion;
using mlir::triton::gpu::ElementwiseOpConversionBase;
using mlir::getElementTypeOrSelf;
using mlir::triton::gpu::getFunctionType;
using mlir::triton::gpu::MultipleOperandsRange;

using ConverterT = std::function<SmallVector<Value>(
    Location, ConversionPatternRewriter &, const SmallVector<Value> &)>;

namespace {
struct PackedScaleFmaConversion
    : ConvertOpToLLVMPattern<triton::amdgpu::HCUPackedScaleFmaOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::amdgpu::HCUPackedScaleFmaOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto dot = unpackLLElements(loc, adaptor.getDot(), rewriter);
    auto scale = unpackLLElements(loc, adaptor.getAScale(), rewriter);
    auto accumulator =
        unpackLLElements(loc, adaptor.getAccumulator(), rewriter);
    if (dot.empty() || dot.size() % 2 || dot.size() > 64)
      return op.emitOpError(
          "requires an even number of FP32 elements per thread, at most 64");
    unsigned count = dot.size() / 2;
    auto pair = [&](Value low, Value high) -> Value {
      Value v = b.undef(vec_ty(rewriter.getF32Type(), 2));
      v = b.insert_element(v, low, b.i32_val(0));
      if (high)
        v = b.insert_element(v, high, b.i32_val(1));
      return LLVM::BitcastOp::create(rewriter, loc, rewriter.getI64Type(), v);
    };
    Value bScale = pair(adaptor.getBScale(), {});
    SmallVector<Value> inputs;
    for (unsigned i = 0; i < count; ++i)
      inputs.push_back(pair(scale[2 * i], scale[2 * i + 1]));
    inputs.append(count, bScale);
    for (unsigned i = 0; i < count; ++i)
      inputs.push_back(pair(accumulator[2 * i], accumulator[2 * i + 1]));
    for (unsigned i = 0; i < count; ++i)
      inputs.push_back(pair(dot[2 * i], dot[2 * i + 1]));

    std::string code, constraints;
    for (unsigned i = 0; i < 2 * count; ++i)
      constraints += i ? ",=&v" : "=&v";
    for (unsigned i = 0; i < 2 * count; ++i)
      constraints += ",v";
    for (unsigned i = 0; i < 2 * count; ++i)
      constraints += "," + std::to_string(i);
    for (unsigned i = 0; i < count; ++i)
      code += "v_pk_mul_f32 $" + std::to_string(count + i) + ", $" +
              std::to_string(count + i) + ", $" +
              std::to_string(2 * count + i) + "\n\t";
    for (unsigned i = 0; i < count; ++i)
      code += "v_pk_fma_f32 $" + std::to_string(i) + ", $" +
              std::to_string(count + i) + ", $" +
              std::to_string(3 * count + i) + ", $" + std::to_string(i) +
              " op_sel_hi:[1,0,1]\n\t";
    SmallVector<Type> types(2 * count, rewriter.getI64Type());
    Value packed = LLVM::InlineAsmOp::create(
                       rewriter, loc,
                       LLVM::LLVMStructType::getLiteral(op.getContext(), types),
                       inputs, code, constraints, false, false,
                       LLVM::TailCallKind::None,
                       LLVM::AsmDialectAttr::get(op.getContext(),
                                                 LLVM::AsmDialect::AD_ATT),
                       ArrayAttr())
                       ->getResult(0);
    SmallVector<Value> values;
    for (unsigned i = 0; i < count; ++i) {
      Value v = LLVM::BitcastOp::create(
          rewriter, loc, vec_ty(rewriter.getF32Type(), 2),
          b.extract_val(packed, i));
      values.push_back(b.extract_element(v, b.i32_val(0)));
      values.push_back(b.extract_element(v, b.i32_val(1)));
    }
    rewriter.replaceOp(op, packLLElements(loc, getTypeConverter(), values,
                                          rewriter, op.getResult().getType()));
    return success();
  }
};

// ---------------------------------------------------------------------------
// HCU

//===----------------------------------------------------------------------===//
// Data type conversion utility functions
//===----------------------------------------------------------------------===//
template <typename FPType> struct FPTypeInfo {
  FPTypeInfo(Location loc, ConversionPatternRewriter &rewriter,
             TritonLLVMOpBuilder &builder)
      : loc(loc), rewriter(rewriter), b(builder) {}
  constexpr IntegerType getIntType() {
    if constexpr (std::is_same_v<FPType, Float32Type>) {
      return i32_ty;
    }
    if constexpr (std::is_same_v<FPType, Float16Type> ||
                  std::is_same_v<FPType, BFloat16Type>) {
      return i16_ty;
    }
    if constexpr (std::is_same_v<FPType, Float8E4M3FNType> ||
                  std::is_same_v<FPType, Float8E5M2Type> ||
                  std::is_same_v<FPType, Float8E4M3FNUZType> ||
                  std::is_same_v<FPType, Float8E5M2FNUZType>) {
      return i8_ty;
    }
    return nullptr;
  }

  auto getHalfwayPointsForDstType(TypeID dstTyID) {
    using VecType =
        std::conditional_t<std::is_same_v<FPType, Float32Type>,
                           SmallVector<int32_t>, SmallVector<int16_t>>;
    if constexpr (std::is_same_v<FPType, Float32Type>) {
      if (dstTyID == TypeID::get<Float8E4M3FNType>())
        return VecType{0x3a800000,  // halfway between [0/8 * 2^-6, 1/8 * 2^-6]
                       0x3b400000,  // halfway between [1/8 * 2^-6, 2/8 * 2^-6]
                       0x3ba00000,  // halfway between [2/8 * 2^-6, 3/8 * 2^-6]
                       0x3be00000,  // halfway between [3/8 * 2^-6, 4/8 * 2^-6]
                       0x3c100000,  // halfway between [4/8 * 2^-6, 5/8 * 2^-6]
                       0x3c300000,  // halfway between [5/8 * 2^-6, 6/8 * 2^-6]
                       0x3c500000,  // halfway between [6/8 * 2^-6, 7/8 * 2^-6]
                       0x3c700000}; // halfway between [7/8 * 2^-6, 8/8 * 2^-6]
      if (dstTyID == TypeID::get<Float8E5M2Type>())
        return VecType{
            0x37000000,  // halfway between [0/4 * 2^(-14), 1/4 * 2^(-14)]
            0x37c00000,  // halfway between [1/4 * 2^(-14), 2/4 * 2^(-14)]
            0x38200000,  // halfway between [2/4 * 2^(-14), 3/4 * 2^(-14)]
            0x38600000}; // halfway between [3/4 * 2^(-14), 4/4 * 2^(-14)]
      if (dstTyID == TypeID::get<Float8E4M3FNUZType>())
        // We divide the range of subnormals in 2^3 subranges.
        // Each i entry in the LUT corresponds to the midpoint of the ith
        // subrange represented in the src format (here float32)
        return VecType{0x3a000000,  // halfway between [0/8 * 2^-7, 1/8 * 2^-7]
                       0x3ac00000,  // halfway between [1/8 * 2^-7, 2/8 * 2^-7]
                       0x3b200000,  // halfway between [2/8 * 2^-7, 3/8 * 2^-7]
                       0x3b600000,  // halfway between [3/8 * 2^-7, 4/8 * 2^-7]
                       0x3b900000,  // halfway between [4/8 * 2^-7, 5/8 * 2^-7]
                       0x3bb00000,  // halfway between [5/8 * 2^-7, 6/8 * 2^-7]
                       0x3bd00000,  // halfway between [6/8 * 2^-7, 7/8 * 2^-7]
                       0x3bf00000}; // halfway between [7/8 * 2^-7, 8/8 * 2^-7]
      if (dstTyID == TypeID::get<Float8E5M2FNUZType>())
        // Minimum normal for E5M2FNUZ is 0x38000000 (2^-15)
        // We divide the range of subnormals in 2^2 subranges.
        // Each i entry in the LUT corresponds to the midpoint of the ith
        // subrange represented in the src format (here float32)
        return VecType{
            0x36800000,  // halfway between [0/4 * 2^-15, 1/4 * 2^-15]
            0x37400000,  // halfway between [1/4 * 2^-15, 2/4 * 2^-15]
            0x37a00000,  // halfway between [2/4 * 2^-15, 3/4 * 2^-15]
            0x37e00000}; // halfway between [3/4 * 2^-15, 4/4 * 2^-15]
    }
    if constexpr (std::is_same_v<FPType, Float16Type>) {
      if (dstTyID == TypeID::get<Float8E4M3FNType>())
        return VecType{0x1400, 0x1A00, 0x1D00, 0x1F00,
                       0x2080, 0x2180, 0x2280, 0x2380};
      if (dstTyID == TypeID::get<Float8E5M2Type>())
        return VecType{0x0080, 0x0180, 0x0200, 0x0380};
      if (dstTyID == TypeID::get<Float8E4M3FNUZType>())
        // Minimum normal for E4M3FNUZ is 0x2000 (2^-7)
        // We divide the range of subnormals in 2^3 subranges.
        // Each i entry in the LUT corresponds to the midpoint of the ith
        // subrange represented in the src format (here float16)
        return VecType{0x1000,  // halfway between [0/8 * 2^-7, 1/8 * 2^-7]
                       0x1600,  // halfway between [1/8 * 2^-7, 2/8 * 2^-7]
                       0x1900,  // halfway between [2/8 * 2^-7, 3/8 * 2^-7]
                       0x1b00,  // halfway between [3/8 * 2^-7, 4/8 * 2^-7]
                       0x1c80,  // halfway between [4/8 * 2^-7, 5/8 * 2^-7]
                       0x1d80,  // halfway between [5/8 * 2^-7, 6/8 * 2^-7]
                       0x1e80,  // halfway between [6/8 * 2^-7, 7/8 * 2^-7]
                       0x1f80}; // halfway between [7/8 * 2^-7, 8/8 * 2^-7]
    }
    if constexpr (std::is_same_v<FPType, BFloat16Type>) {
      if (dstTyID == TypeID::get<Float8E4M3FNUZType>())
        // Minimum normal for E4M3FNUZ is 0x3c00 (2^-7)
        // We divide the range of subnormals in 2^3 subranges.
        // Each i entry in the LUT corresponds to the midpoint of the ith
        // subrange represented in the src format (here bfloat16)
        return VecType{0x3a00,  // halfway between [0/8 * 2^-7, 1/8 * 2^-7]
                       0x3ac0,  // halfway between [1/8 * 2^-7, 2/8 * 2^-7]
                       0x3b20,  // halfway between [2/8 * 2^-7, 3/8 * 2^-7]
                       0x3b60,  // halfway between [3/8 * 2^-7, 4/8 * 2^-7]
                       0x3b90,  // halfway between [4/8 * 2^-7, 5/8 * 2^-7]
                       0x3bb0,  // halfway between [5/8 * 2^-7, 6/8 * 2^-7]
                       0x3bd0,  // halfway between [6/8 * 2^-7, 7/8 * 2^-7]
                       0x3bf0}; // halfway between [7/8 * 2^-7, 8/8 * 2^-7]
      if (dstTyID == TypeID::get<Float8E5M2FNUZType>()) {
        // Minimum normal for E5M2FNUZ is 0x3800 (2^-15)
        // We divide the range of subnormals in 2^2 subranges.
        // Each i entry in the LUT corresponds to the midpoint of the ith
        // subrange represented in the src format (here bfloat16)
        // 2^-18 =
        return VecType{0x3680,  // halfway between [0/4 * 2^-15, 1/4 * 2^-15]
                       0x3740,  // halfway between [1/4 * 2^-15, 2/4 * 2^-15]
                       0x37a0,  // halfway between [2/4 * 2^-15, 3/4 * 2^-15]
                       0x37e0}; // halfway between [3/4 * 2^-15, 4/4 * 2^-15]
      }
      if (dstTyID == TypeID::get<Float8E4M3FNType>())
        return VecType{0x3a80, 0x3b40, 0x3ba0, 0x3be0,
                       0x3c10, 0x3c30, 0x3c50, 0x3c70};
      if (dstTyID == TypeID::get<Float8E5M2Type>())
        return VecType{0x3700, 0x37c0, 0x3820, 0x3860};
    }
    return VecType{};
  }

  constexpr Value toLLVMIntValue(int32_t val) {
    if constexpr (std::is_same_v<FPType, Float32Type>) {
      return b.i32_val(val);
    }
    if constexpr (std::is_same_v<FPType, Float16Type> ||
                  std::is_same_v<FPType, BFloat16Type>) {
      return b.i16_val(val);
    }
    if constexpr (std::is_same_v<FPType, Float8E4M3FNType> ||
                  std::is_same_v<FPType, Float8E5M2Type> ||
                  std::is_same_v<FPType, Float8E4M3FNUZType> ||
                  std::is_same_v<FPType, Float8E5M2FNUZType>) {
      return b.i8_val(val);
    }
    return nullptr;
  }

  const llvm::fltSemantics &getFPSemantics() {
    if constexpr (std::is_same_v<FPType, Float32Type>) {
      return llvm::APFloat::IEEEsingle();
    }
    if constexpr (std::is_same_v<FPType, Float16Type>) {
      return llvm::APFloat::IEEEhalf();
    }
    if constexpr (std::is_same_v<FPType, BFloat16Type>) {
      return llvm::APFloat::BFloat();
    }
    if constexpr (std::is_same_v<FPType, Float8E4M3FNType>) {
      return llvm::APFloat::Float8E4M3FN();
    }
    if constexpr (std::is_same_v<FPType, Float8E4M3FNUZType>) {
      return llvm::APFloat::Float8E4M3FNUZ();
    }
    if constexpr (std::is_same_v<FPType, Float8E5M2FNUZType>) {
      return llvm::APFloat::Float8E5M2FNUZ();
    }

    return llvm::APFloat::Bogus();
  }

  Location loc;
  ConversionPatternRewriter &rewriter;
  TritonLLVMOpBuilder &b;
};


// Convert Ocp Fp8/Bf8 to Fp32 on HCU
template <typename convertOp>
static SmallVector<Value>
HCU_cvtPkUpcastFromFp8(Location loc, ConversionPatternRewriter &rewriter,
                        Value v0, Value v1) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto fp8x4VecTy = vec_ty(i8_ty, 4);
  Value fp8x4Vec = b.undef(fp8x4VecTy);
  auto idx0 = b.i32_val(0);
  auto idx1 = b.i32_val(1);
  fp8x4Vec = b.insert_element(fp8x4VecTy, fp8x4Vec, v0, idx0);
  fp8x4Vec = b.insert_element(fp8x4VecTy, fp8x4Vec, v1, idx1);
  auto i32v = b.bitcast(fp8x4Vec, i32_ty);

  auto resType = i32_ty;
  auto dstType = f32_ty;
  if constexpr (std::is_same_v<convertOp, ROCDL::HCUCvtPkF32Fp8Op> ||
                std::is_same_v<convertOp, ROCDL::HCUCvtPkF32Bf8Op>) {
    resType = i64_ty;
    dstType = f32_ty;
  } else {
    assert(false && "Unsupported conversion from fp16|bf16 to fp8/bf8");
    resType = i32_ty;
    dstType = f16_ty;
  }
  Value select = b.false_val();
  auto result = convertOp::create(rewriter, loc, resType, i32v, select);
  auto retVecTy = vec_ty(dstType, 2);
  auto retVec = b.bitcast(result, retVecTy);
  SmallVector<Value> ret(2);


  ret[0] = b.extract_element(dstType, retVec, idx0);
  ret[1] = b.extract_element(dstType, retVec, idx1);
  return ret;
}

// Convert Fp32 to OCP Fp8/Bf8 on HCU
template <typename convertOp>
static SmallVector<Value>
HCU_cvtPkDowncastToFp8(Location loc, ConversionPatternRewriter &rewriter,
                        Value v0, Value v1) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Value i32Old = b.undef(i32_ty);
  Value select = b.false_val();

  Value result;
  if constexpr (std::is_same_v<convertOp, ROCDL::HCUCvtPkFp8F32Op> ||
                std::is_same_v<convertOp, ROCDL::HCUCvtPkBf8F32Op>) {
    result = convertOp::create(rewriter, loc, i32_ty, v0, v1, i32Old, select);
  } else {
    assert(false && "Unsupported conversion from fp16|bf16 -> fp8/bf8");
  }
  auto fp8x4VecTy = vec_ty(i8_ty, 4);
  auto fp8x4Vec = b.bitcast(result, fp8x4VecTy);
  SmallVector<Value> ret(2);
  auto idx0 = b.i32_val(0);
  auto idx1 = b.i32_val(1);
  ret[0] = b.extract_element(i8_ty, fp8x4Vec, idx0);
  ret[1] = b.extract_element(i8_ty, fp8x4Vec, idx1);
  return ret;
}




// // Convert Ocp Fp8/Bf8 to Fp16/Bf16/Fp32 on CDNA4
// template <typename ConvertOp>
// static SmallVector<Value>
// cvtScalePkUpcastFromFp8(Location loc, ConversionPatternRewriter &rewriter,
//                         const SmallVector<Value> &v) {
//   assert(v.size() == 4);
//   auto b = TritonLLVMOpBuilder(loc, rewriter);
//   auto fp8x4VecTy = vec_ty(i8_ty, 4);
//   Value fp8x4Vec = b.undef(fp8x4VecTy);
//   SmallVector<Value, 4> idx;
//   for (size_t i = 0; i < 4; i++) {
//     idx.push_back(b.i32_val(i));
//     fp8x4Vec = b.insert_element(fp8x4VecTy, fp8x4Vec, v[i], idx[i]);
//   }
//   auto i32v = b.bitcast(fp8x4Vec, i32_ty);

//   Type resElemType;
//   if constexpr (std::is_same_v<ConvertOp, ROCDL::CvtScaleF32PkF32Fp8Op> ||
//                 std::is_same_v<ConvertOp, ROCDL::CvtScaleF32PkF32Bf8Op>) {
//     resElemType = f32_ty;
//   } else if constexpr (std::is_same_v<ConvertOp,
//                                       ROCDL::CvtScaleF32PkF16Fp8Op> ||
//                        std::is_same_v<ConvertOp,
//                                       ROCDL::CvtScaleF32PkF16Bf8Op>) {
//     resElemType = f16_ty;
//   } else {
//     resElemType = bf16_ty;
//   }
//   Type resType = vec_ty(resElemType, 2);
//   Value scale = b.f32_val(1);
//   auto result1 = ConvertOp::create(rewriter, loc, resType, i32v, scale,
//                                    /*srcLoHiSel=*/false);
//   auto result2 = ConvertOp::create(rewriter, loc, resType, i32v, scale,
//                                    /*srcLoHiSel=*/true);
//   SmallVector<Value> ret(4);
//   ret[0] = b.extract_element(resElemType, result1, idx[0]);
//   ret[1] = b.extract_element(resElemType, result1, idx[1]);
//   ret[2] = b.extract_element(resElemType, result2, idx[0]);
//   ret[3] = b.extract_element(resElemType, result2, idx[1]);
//   return ret;
// }

// // Convert Fp16/Bf16/Fp32 to OCP Fp8/Bf8 on CDNA4
// template <typename ConvertOp>
// static SmallVector<Value>
// cvtScalePkDowncastToFp8(Location loc, ConversionPatternRewriter &rewriter,
//                         const SmallVector<Value> &v) {
//   assert(v.size() == 4);
//   auto b = TritonLLVMOpBuilder(loc, rewriter);

//   Type v2I16Ty = vec_ty(i16_ty, 2);
//   Value v2I16Vec = b.undef(v2I16Ty);
//   Value scale = b.f32_val(1);

//   Value result;
//   if constexpr (std::is_same_v<ConvertOp, ROCDL::CvtScaleF32PkFp8F32Op> ||
//                 std::is_same_v<ConvertOp, ROCDL::CvtScaleF32PkBf8F32Op>) {
//     v2I16Vec =
//         ConvertOp::create(rewriter, loc, v2I16Ty, v2I16Vec, v[0], v[1], scale,
//                           /*dstLoHiSel=*/false);
//     v2I16Vec =
//         ConvertOp::create(rewriter, loc, v2I16Ty, v2I16Vec, v[2], v[3], scale,
//                           /*dstLoHiSel=*/true);
//   } else {
//     Type v2F16Ty = vec_ty(v[0].getType(), 2);
//     Value srcVec = b.undef(v2F16Ty);
//     auto idx0 = b.i32_val(0);
//     auto idx1 = b.i32_val(1);
//     srcVec = b.insert_element(v2F16Ty, srcVec, v[0], idx0);
//     srcVec = b.insert_element(v2F16Ty, srcVec, v[1], idx1);
//     v2I16Vec =
//         ConvertOp::create(rewriter, loc, v2I16Ty, v2I16Vec, srcVec, scale,
//                           /*dstLoHiSel=*/false);
//     srcVec = b.insert_element(v2F16Ty, srcVec, v[2], idx0);
//     srcVec = b.insert_element(v2F16Ty, srcVec, v[3], idx1);
//     v2I16Vec =
//         ConvertOp::create(rewriter, loc, v2I16Ty, v2I16Vec, srcVec, scale,
//                           /*dstLoHiSel=*/true);
//   }

//   auto fp8x4VecTy = vec_ty(i8_ty, 4);
//   auto fp8x4Vec = b.bitcast(v2I16Vec, fp8x4VecTy);
//   SmallVector<Value> ret(4);
//   for (size_t i = 0; i < 4; i++) {
//     auto idx = b.i32_val(i);
//     ret[i] = b.extract_element(i8_ty, fp8x4Vec, idx);
//   }
//   return ret;
// }

// Convert Ocp Fp8/Bf8 <-> Fp16/Bf16/Fp32 via gfx946 V_CVT_SCALE_PK_* (E8M0 scale=1).
// Guarded by HCUISAFeature::CVT_SCALE_PK. Prefer over non-scale CVT_FP8F32 when both exist.
static Value hcuIdentityE8M0Scale(TritonLLVMOpBuilder &b) {
  // E8M0: value = 2^(E-127); E=127 => scale 1.0. scale_sel picks byte 0.
  return b.i32_val(0x7F);
}

// Pack up to 4 i8 fp8 values into one i32 (unused lanes zeroed).
static Value packFp8BytesToI32(Location loc, ConversionPatternRewriter &rewriter,
                               const SmallVector<Value> &v) {
  assert(v.size() == 2 || v.size() == 4);
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto fp8x4VecTy = vec_ty(i8_ty, 4);
  Value fp8x4Vec = b.undef(fp8x4VecTy);
  for (size_t i = 0; i < v.size(); ++i)
    fp8x4Vec = b.insert_element(fp8x4VecTy, fp8x4Vec, v[i], b.i32_val(i));
  for (size_t i = v.size(); i < 4; ++i)
    fp8x4Vec =
        b.insert_element(fp8x4VecTy, fp8x4Vec, b.i8_val(0), b.i32_val(i));
  return b.bitcast(fp8x4Vec, i32_ty);
}

// ROCDL::HCUCvtScalePk{F16,Bf16,F32}{Fp8,Bf8}Op — fp8/bf8 -> f16/bf16/f32
template <typename ConvertOp>
static SmallVector<Value>
hcuCvtScalePkUpcastFromFp8(Location loc, ConversionPatternRewriter &rewriter,
                           const SmallVector<Value> &v, Type resElemTy,
                           bool resAsI16) {
  assert(v.size() == 2 || v.size() == 4);
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Value i32v = packFp8BytesToI32(loc, rewriter, v);
  Value scale = hcuIdentityE8M0Scale(b);
  Type laneTy = resAsI16 ? Type(i16_ty) : resElemTy;
  Type resVecTy = vec_ty(laneTy, 2);

  auto emitPair = [&](bool hiSel) {
    // AMD-style ImmAttr selectors: srcLoHiSel, clamp, scaleSel
    Value resVec = ConvertOp::create(
        rewriter, loc, resVecTy, i32v, scale,
        /*srcLoHiSel=*/hiSel, /*clamp=*/false, /*scaleSel=*/0);
    Value e0 = b.extract_element(laneTy, resVec, b.i32_val(0));
    Value e1 = b.extract_element(laneTy, resVec, b.i32_val(1));
    if (resAsI16) {
      e0 = b.bitcast(e0, resElemTy);
      e1 = b.bitcast(e1, resElemTy);
    }
    return std::pair<Value, Value>{e0, e1};
  };

  SmallVector<Value> ret;
  auto lo = emitPair(/*hiSel=*/false);
  ret.push_back(lo.first);
  ret.push_back(lo.second);
  if (v.size() == 4) {
    auto hi = emitPair(/*hiSel=*/true);
    ret.push_back(hi.first);
    ret.push_back(hi.second);
  }
  return ret;
}

// ROCDL::HCUCvtScalePk{Fp8,Bf8}{F16,Bf16}Op — f16/bf16 -> fp8/bf8
template <typename ConvertOp>
static SmallVector<Value>
hcuCvtScalePkDowncastToFp8FromF16(Location loc,
                                  ConversionPatternRewriter &rewriter,
                                  const SmallVector<Value> &v, bool srcIsBf16) {
  assert(v.size() == 2 || v.size() == 4);
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Type srcLaneTy = srcIsBf16 ? Type(i16_ty) : Type(f16_ty);
  Type v2Ty = vec_ty(srcLaneTy, 2);
  Value scale = hcuIdentityE8M0Scale(b);

  auto packSrc = [&](Value a, Value c) {
    Value ea = srcIsBf16 ? b.bitcast(a, i16_ty) : a;
    Value ec = srcIsBf16 ? b.bitcast(c, i16_ty) : c;
    Value srcVec = b.undef(v2Ty);
    srcVec = b.insert_element(v2Ty, srcVec, ea, b.i32_val(0));
    srcVec = b.insert_element(v2Ty, srcVec, ec, b.i32_val(1));
    return srcVec;
  };

  Value dst = b.i32_val(0);
  dst = ConvertOp::create(rewriter, loc, i32_ty, packSrc(v[0], v[1]), scale,
                          dst, /*dstLoHiSel=*/false, /*scaleSel=*/0);
  if (v.size() == 4) {
    dst = ConvertOp::create(rewriter, loc, i32_ty, packSrc(v[2], v[3]), scale,
                            dst, /*dstLoHiSel=*/true, /*scaleSel=*/0);
  }

  auto fp8x4VecTy = vec_ty(i8_ty, 4);
  auto fp8x4Vec = b.bitcast(dst, fp8x4VecTy);
  SmallVector<Value> ret(v.size());
  for (size_t i = 0; i < v.size(); ++i)
    ret[i] = b.extract_element(i8_ty, fp8x4Vec, b.i32_val(i));
  return ret;
}

// ROCDL::HCUCvtScalePk{Fp8,Bf8}F32Op — f32 -> fp8/bf8. The intrinsic's tied
// `old` operand preserves the half not selected by OPSEL[3].
template <typename ConvertOp>
static SmallVector<Value>
hcuCvtScalePkDowncastToFp8FromF32(Location loc,
                                  ConversionPatternRewriter &rewriter,
                                  const SmallVector<Value> &v) {
  assert(v.size() == 2 || v.size() == 4);
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Value scale = hcuIdentityE8M0Scale(b);

  Value dst = ConvertOp::create(rewriter, loc, i32_ty, v[0], v[1], scale,
                                b.i32_val(0), /*dstLoHiSel=*/false,
                                /*scaleSel=*/0);
  if (v.size() == 4) {
    dst = ConvertOp::create(rewriter, loc, i32_ty, v[2], v[3], scale, dst,
                            /*dstLoHiSel=*/true, /*scaleSel=*/0);
  }

  auto fp8x4VecTy = vec_ty(i8_ty, 4);
  auto fp8x4Vec = b.bitcast(dst, fp8x4VecTy);
  SmallVector<Value> ret(v.size());
  for (size_t i = 0; i < v.size(); ++i)
    ret[i] = b.extract_element(i8_ty, fp8x4Vec, b.i32_val(i));
  return ret;
}

// Fp16 -> OCP Bf8 (RTNE)

static SmallVector<Value>
Fp16_to_Fp8E5M2_RTNE_SW(Location loc, ConversionPatternRewriter &rewriter,
                     const SmallVector<Value> &v) {

  assert(v.size() == 4);
  auto b = TritonLLVMOpBuilder(loc, rewriter);

  SmallVector<Value> result(4);
  for (size_t i = 0; i < 4; ++i) {
    Value fp16 = v[i];
    Value i16 = b.bitcast(fp16, i16_ty);

    Value s = b.and_(i16_ty, i16, b.i16_val(0x8000));
    Value exp =
        b.and_(i16_ty, b.lshr(i16_ty, i16, b.i16_val(10)), b.i16_val(0x1F));
    Value man = b.and_(i16_ty, i16, b.i16_val(0x03FF));
    Value sig = b.and_(i16_ty, i16, b.i16_val(0x7FFF));

    // Round 10-bit mantissa to 2-bit nearest, ties to even
    Value bias = b.add(
        i16_ty,
        b.lshr(i16_ty, b.and_(i16_ty, sig, b.i16_val(0x0100)), b.i16_val(8)),
        b.i16_val(0x007F));
    i16 = b.add(i16_ty, sig, bias);

    // Handle overflow using saturation mode, by setting sig to be the max.
    // Any number equal or larger than 0x7B80 after rounding (including
    // infinite 0x7C00) will cause overflow
    i16 = b.select(b.icmp_uge(sig, b.i16_val(0x7B80)), b.i16_val(0x7B00), i16);

    // Handle NaN value by keeping it Nan
    i16 = b.select(
        b.and_(b.icmp_eq(exp, b.i16_val(0x1F)), b.icmp_ne(man, b.i16_val(0x0))),
        b.i16_val(0x7E00), i16);

    // Add sign bit
    i16 = b.or_(i16_ty, s, i16);

    // Truncate to 8-bit
    result[i] = b.trunc(i8_ty, b.lshr(i16_ty, i16, b.i16_val(8)));
  }

  return result;
}

static SmallVector<Value>
Fp16_to_Fp8E5M2_RTNE_HW(Location loc, ConversionPatternRewriter &rewriter,
                        const SmallVector<Value> &v) {
  assert(v.size() == 2 || v.size() == 4);
  return hcuCvtScalePkDowncastToFp8FromF16<ROCDL::HCUCvtScalePkBf8F16Op>(
      loc, rewriter, v, /*srcIsBf16=*/false);
}

ConverterT Fp16_to_Fp8E5M2_RTNE(AMD::HCUISAFeature features) {
  return features & AMD::HCUISAFeature::CVT_SCALE_PK
             ? Fp16_to_Fp8E5M2_RTNE_HW
             : Fp16_to_Fp8E5M2_RTNE_SW;
}

// Fp16 -> OCP Bf8 (RTZ)
static SmallVector<Value>
Fp16_to_Fp8E5M2_RTZ(Location loc, ConversionPatternRewriter &rewriter,
                    const SmallVector<Value> &v) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto fp16x2VecTy = vec_ty(f16_ty, 2);
  Value fp16x2Vec0 = b.undef(fp16x2VecTy);
  Value fp16x2Vec1 = b.undef(fp16x2VecTy);
  fp16x2Vec0 = b.insert_element(fp16x2VecTy, fp16x2Vec0, v[0], b.i32_val(0));
  fp16x2Vec0 = b.insert_element(fp16x2VecTy, fp16x2Vec0, v[1], b.i32_val(1));
  fp16x2Vec1 = b.insert_element(fp16x2VecTy, fp16x2Vec1, v[2], b.i32_val(0));
  fp16x2Vec1 = b.insert_element(fp16x2VecTy, fp16x2Vec1, v[3], b.i32_val(1));

  Value a0 = b.bitcast(fp16x2Vec0, i32_ty);
  Value a1 = b.bitcast(fp16x2Vec1, i32_ty);

  auto fp8x4VecTy = vec_ty(i8_ty, 4);
  a0 = b.bitcast(a0, fp8x4VecTy);
  a1 = b.bitcast(a1, fp8x4VecTy);

  return {b.extract_element(i8_ty, a0, b.i32_val(1)),
          b.extract_element(i8_ty, a0, b.i32_val(3)),
          b.extract_element(i8_ty, a1, b.i32_val(1)),
          b.extract_element(i8_ty, a1, b.i32_val(3))};
}

static Value checkIsNan(ConversionPatternRewriter &rewriter, Value v, Location loc) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  StringRef intrinsic = "llvm.is.fpclass";
  // bits 0 and 1 indicate signaling Nan and quiet Nan, respectively
  Value nanBits = b.i32_val(3);

  return LLVM::createLLVMIntrinsicCallOp(rewriter, loc, intrinsic, i1_ty,
                                         ValueRange{v, nanBits})
      ->getResult(0);
}

// Fp16 -> OCP Fp8 (RTNZ)

// Cast FP16 to FP8E4M3FN in saturation and round-to-nearest-even mode.
// According to
// https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-0-2023-12-01-pdf-1,
// In saturation mode, inf and out-of-range numbers are converted to the largest
// normal number, i.e. ±448. NaNs are converted to NaNs.
static Value
Fp16_to_Fp8E4M3FN_RTNE_oneValue(Location loc,
                                ConversionPatternRewriter &rewriter, Value v) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Value isNaN = checkIsNan(rewriter, v, loc);
  // Get sign and absolute value
  Value vi16 = b.bitcast(v, i16_ty);
  Value sign =
      b.trunc(i8_ty, b.lshr(b.and_(vi16, b.i16_val(0x8000)), b.i16_val(8)));
  vi16 = b.and_(vi16, b.i16_val(0x7FFF));

  // Rounding to nearest even
  constexpr uint16_t baseRoundingBias = 0x003F; // 1 << (10 - 3 - 1) - 1

  // S.EEEEE.MMMMMMMMMM => 0.00000.00M0000000 => 0.00000.000000000M
  Value remainingMantissaLSB =
      b.lshr(b.and_(vi16, b.i16_val(0x0080)), b.i16_val(7));
  Value roundingBias = b.add(i16_ty, remainingMantissaLSB, b.i16_val(baseRoundingBias));
  Value vFp8 = b.add(i16_ty, vi16, roundingBias);

  // Reduce mantissa to 3 bits
  vFp8 = b.and_(i16_ty, vFp8, b.i16_val(0xFF80)); // 0xFF80 == 1.11111.1110000000

  // 0x2400 is the FP16 representation of 2^{-6}, which is the smallest normal
  // number in FP8E4M3FN. We round numbers smaller than that to 0x2400 to make
  // it easier to handle subnormals
  vFp8 = b.umax(i16_ty, vFp8, b.i16_val(0x2400));

  // Adjust exponent bias
  vFp8 = b.sub(i16_ty, vFp8, b.i16_val(0x2000)); // (15 - 7) << 10

  // Shift right and truncate
  vFp8 = b.trunc(i8_ty, b.lshr(i16_ty, vFp8, b.i16_val(7))); // 10 - 3

  // 0x5F7F == 0.10111.1101111111 is the largest possible normal
  // number(including infinity) after rounding in FP8
  //
  // In saturation mode, numbers larger than the max normal number(including
  // infinity) in FP8 after rounding will be replaced with max_E4M3, i.e. 0x7E
  // === 0.1111.110
  Value isOverflowOrInf = b.icmp_ugt(vi16, b.i16_val(0x5F7F));
  vFp8 = b.select(i8_ty, isOverflowOrInf, b.i8_val(0x7E), vFp8);

  // Round subnormals to nearest even. Ref:
  // https://githucom/openxla/xla/blob/f20c6fe2/xla/service/elemental_ir_emitter.cc#L272
  constexpr size_t lutSize = 8;
  constexpr float halfwayPointsLUT[lutSize] = {0x1400, 0x1A00, 0x1D00, 0x1F00,
                                               0x2080, 0x2180, 0x2280, 0x2380};

  for (int i = lutSize - 1; i >= 0; i--) {
    Value cmp;
    if (i % 2 == 0) {
      cmp = b.icmp_ule(vi16, b.i16_val(halfwayPointsLUT[i]));
    } else {
      cmp = b.icmp_ult(vi16, b.i16_val(halfwayPointsLUT[i]));
  }

    vFp8 = b.select(i8_ty, cmp, b.i8_val(i), vFp8);
  }

  // NaN remains NaN after conversion
  vFp8 = b.select(i8_ty, isNaN, b.i8_val(0x7F), vFp8);

  // Set sign bit
  vFp8 = b.or_(i8_ty, vFp8, sign);

  return vFp8;
}

static Value checkIsNan(TritonLLVMOpBuilder &builder, Value v) {
  StringRef intrinsic = "llvm.is.fpclass";
  // bits 0 and 1 indicate signaling Nan and quiet Nan, respectively
  Location loc = builder.loc;
  OpBuilder &rewriter = *builder.builder;
  Value nanBits = builder.i32_val(3);

  return LLVM::createLLVMIntrinsicCallOp(rewriter, loc, intrinsic, i1_ty,
                                         ValueRange{v, nanBits})
      ->getResult(0);
}

// Downcast from Fp32, FP16 or BFloat16 to FP8 formats in saturation and
// round-to-nearest-even mode. According to
// https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-0-2023-12-01-pdf-1,
// In saturation mode, inf and out-of-range numbers are converted to the largest
// normal number, i.e. ±448. NaNs are converted to NaNs.
// For UZ formats please check: https://onnx.ai/onnx/technical/float8.html
template <typename SrcFPType, typename DstFPType>
static Value downcastToFp8_RTNE_oneValue(Location loc,
                                         ConversionPatternRewriter &rewriter,
                                         Value v) {
  static_assert((std::is_same_v<SrcFPType, Float32Type>) ||
                (std::is_same_v<SrcFPType, Float16Type>) ||
                (std::is_same_v<SrcFPType, BFloat16Type>));
  static_assert((std::is_same_v<DstFPType, Float8E4M3FNType> ||
                 std::is_same_v<DstFPType, Float8E4M3FNUZType> ||
                 std::is_same_v<DstFPType, Float8E5M2FNUZType>));
  constexpr bool isFp8UZ = (std::is_same_v<DstFPType, Float8E4M3FNUZType> ||
                            std::is_same_v<DstFPType, Float8E5M2FNUZType>);
  auto b = TritonLLVMOpBuilder(loc, rewriter);

  FPTypeInfo<SrcFPType> srcFpInfo(loc, rewriter, b);
  FPTypeInfo<DstFPType> dstFpInfo(loc, rewriter, b);

  const llvm::fltSemantics &srcSemantic = srcFpInfo.getFPSemantics();
  auto srcWidth = llvm::APFloat::getSizeInBits(srcSemantic);
  auto srcMantissaBits = llvm::APFloat::semanticsPrecision(srcSemantic) - 1;
  auto srcExponentBits = srcWidth - srcMantissaBits - 1;
  auto srcBias = (1 << (srcExponentBits - 1)) - 1;

  const llvm::fltSemantics &dstSemantic = dstFpInfo.getFPSemantics();
  auto dstWidth = llvm::APFloat::getSizeInBits(dstSemantic);
  auto dstMantissaBits = llvm::APFloat::semanticsPrecision(dstSemantic) - 1;
  auto dstExponentBits = dstWidth - dstMantissaBits - 1;
  auto dstBias = (1 << (dstExponentBits - 1)) - 1;
  if (isFp8UZ) {
    dstBias++;
  }

  auto srcIntType = srcFpInfo.getIntType();
  Value isNaN = checkIsNan(b, v);

  uint32_t reducedMantissaBits = srcMantissaBits - dstMantissaBits;
  Value reducedMantissaValue = srcFpInfo.toLLVMIntValue(reducedMantissaBits);

  // Get sign and absolute value
  Value intVal = b.bitcast(v, srcIntType);
  uint32_t signMask = 1 << (srcWidth - 1);
  Value sign =
      b.trunc(i8_ty, b.lshr(b.and_(intVal, srcFpInfo.toLLVMIntValue(signMask)),
                            srcFpInfo.toLLVMIntValue(srcWidth - 8)));

  uint32_t absoluteMask = signMask - 1;
  intVal = b.and_(intVal, srcFpInfo.toLLVMIntValue(absoluteMask));

  // Rounding to nearest even
  uint32_t baseRoundingBias = (1 << (reducedMantissaBits - 1)) - 1;

  // For Fp16, S.EEEEE.MMMMMMMMMM => 0.00000.00M0000000 => 0.00000.000000000M
  uint32_t mantissaLSB = 1 << reducedMantissaBits;
  Value mantissaLSBValue = srcFpInfo.toLLVMIntValue(mantissaLSB);
  Value remainingMantissaLSB =
      b.lshr(b.and_(intVal, mantissaLSBValue), reducedMantissaValue);
  Value roundingBias =
      b.add(remainingMantissaLSB, srcFpInfo.toLLVMIntValue(baseRoundingBias));
  Value vFp8 = b.add(intVal, roundingBias);

  // Reduce mantissa to number of bits of the destination format
  // Example: For Fp16 to FP8E4M3FN, reduceMantissaMask == 1.11111.1110000000
  uint32_t reduceMantissaMask =
      ((1 << (1 + srcExponentBits + dstMantissaBits + 1)) - 1)
      << reducedMantissaBits;
  Value reduceMantissa = srcFpInfo.toLLVMIntValue(reduceMantissaMask);
  vFp8 = b.and_(vFp8, reduceMantissa);

  // We round numbers smaller than the minimal normal number in Fp8 to make
  // it easier to handle subnormals
  auto dstSmallest = llvm::APFloat::getSmallestNormalized(dstSemantic);
  // Get the srcFpType representation of the minimal normal number in Fp8
  bool losesInfo;
  dstSmallest.convert(srcSemantic, APFloat::rmNearestTiesToEven, &losesInfo);
  uint32_t dstMinimal =
      static_cast<uint32_t>(dstSmallest.bitcastToAPInt().getZExtValue());
  vFp8 = b.umax(vFp8, srcFpInfo.toLLVMIntValue(dstMinimal));

  // Adjust exponent bias
  uint32_t expBias = (srcBias - dstBias) << srcMantissaBits;
  vFp8 = b.sub(vFp8, srcFpInfo.toLLVMIntValue(expBias));

  // Shift right and truncate
  vFp8 = b.trunc(i8_ty, b.lshr(vFp8, reducedMantissaValue));

  // Any numbers larger than the max normal number(including infinity) in FP8
  // after rounding will cause overflow
  auto dstLargest = llvm::APFloat::getLargest(dstSemantic);
  uint32_t dstMaxPositive =
      static_cast<uint32_t>(dstLargest.bitcastToAPInt().getZExtValue());
  // Get the srcFpType representation of the maximal normal number in Fp8
  dstLargest.convert(srcSemantic, APFloat::rmNearestTiesToEven, &losesInfo);
  uint32_t dstMaxOfSrcType =
      static_cast<uint32_t>(dstLargest.bitcastToAPInt().getZExtValue());

  // For Fp16, 0x5F7F == 0.10111.1101111111 is the largest possible normal
  // number(including infinity) after rounding in FP8E4M3
  // For Fp8 UZ types, conversion with saturation converts infinity to NaN
  if constexpr (!isFp8UZ) {
    // Include infinity
    if constexpr (std::is_same_v<SrcFPType, Float32Type>)
      dstMaxOfSrcType |= 0x7ffff;
    else if constexpr (std::is_same_v<SrcFPType, Float16Type>)
      dstMaxOfSrcType |= 0x7f;
    else
      dstMaxOfSrcType |= 0x7;
  } else {
    uint32_t expFullMask = ((1U << srcExponentBits) - 1U) << srcMantissaBits;
    // In case the exponent is full (all ones), then we have either a NaN or Inf
    Value isNaNOrInf =
        b.icmp_eq(b.and_(intVal, srcFpInfo.toLLVMIntValue(expFullMask)),
                  srcFpInfo.toLLVMIntValue(expFullMask));
    isNaN = isNaNOrInf;
  }

  Value isOverflow =
      b.icmp_ugt(intVal, srcFpInfo.toLLVMIntValue(dstMaxOfSrcType));
  vFp8 = b.select(isOverflow, dstFpInfo.toLLVMIntValue(dstMaxPositive), vFp8);

  // Round subnormals to nearest even. Ref:
  // https://github.com/openxla/xla/blob/f20c6fe2/xla/service/elemental_ir_emitter.cc#L272
  auto dstTyID = TypeID::get<DstFPType>();
  auto halfwayPointsLUT = srcFpInfo.getHalfwayPointsForDstType(dstTyID);
  size_t lutSize = halfwayPointsLUT.size();

  for (int i = lutSize - 1; i >= 0; i--) {
    Value cmp;
    if (i % 2 == 0) {
      cmp = b.icmp_ule(intVal, srcFpInfo.toLLVMIntValue(halfwayPointsLUT[i]));
    } else {
      cmp = b.icmp_ult(intVal, srcFpInfo.toLLVMIntValue(halfwayPointsLUT[i]));
    }

    vFp8 = b.select(cmp, b.i8_val(i), vFp8);
  }

  int32_t positiveNan = 0;
  if constexpr (isFp8UZ) {
    // Only one NaN value which is represented with sign = 1
    positiveNan = (1 << (dstExponentBits + dstMantissaBits));
  } else {
    positiveNan = (1 << (dstExponentBits + dstMantissaBits)) - 1;
  }

  // NaN remains NaN after conversion
  vFp8 = b.select(isNaN, dstFpInfo.toLLVMIntValue(positiveNan), vFp8);

  // Set sign bit
  vFp8 = b.or_(vFp8, sign);
  // In UZ formats there is only 1 zero (positive zero)
  // Correct negative zero to 0
  if constexpr (isFp8UZ) {
    Value isNegativeZero =
        b.and_(b.icmp_eq(vFp8, b.i8_val(0x80)), b.icmp_eq(isNaN, b.i1_val(0)));
    vFp8 = b.select(isNegativeZero, b.i8_val(0), vFp8);
  }

  return vFp8;
}

// Fp16 -> OCP Fp8 (RTNZ)
static SmallVector<Value>
Fp16_to_Fp8E4M3FN_RTNE_SW(Location loc, ConversionPatternRewriter &rewriter,
                          const SmallVector<Value> &v) {
  SmallVector<Value> result(2);



  for (size_t i = 0; i < 2; i++)
    result[i] = downcastToFp8_RTNE_oneValue<Float16Type, Float8E4M3FNType>(
        loc, rewriter, v[i]);
  return result;
}

static SmallVector<Value>
Fp16_to_Fp8E4M3FN_RTNE_HW(Location loc, ConversionPatternRewriter &rewriter,
                          const SmallVector<Value> &v) {
  assert(v.size() == 2 || v.size() == 4);
  return hcuCvtScalePkDowncastToFp8FromF16<ROCDL::HCUCvtScalePkFp8F16Op>(
      loc, rewriter, v, /*srcIsBf16=*/false);
}

ConverterT Fp16_to_Fp8E4M3FN_RTNE(AMD::HCUISAFeature features) {
  return features & AMD::HCUISAFeature::CVT_SCALE_PK
             ? Fp16_to_Fp8E4M3FN_RTNE_HW
             : Fp16_to_Fp8E4M3FN_RTNE_SW;
}

// Fp16 -> Fp32
static Value cvtFp16ToFp32(Location loc, ConversionPatternRewriter &rewriter,
                           const Value &v) {

  TritonLLVMOpBuilder b(loc, rewriter);
  return b.fpext(f32_ty, v);
}

// FP32 -> Fp16
static Value cvtFp32ToFp16(Location loc, ConversionPatternRewriter &rewriter,
                           const Value &v, const RoundingMode rounding) {
  GCNBuilder builder;

  auto &cvt = *builder.create("v_cvt_f16_f32");
  auto res = builder.newOperand("=v");
  auto operand = builder.newOperand(v, "v");
  if (rounding == RoundingMode::RTZ) {
    auto &setRTZ = *builder.create("s_setreg_imm32_b32 0x1801, 0xc");
    setRTZ();
  }
  cvt(res, operand);
  if (rounding == RoundingMode::RTZ) {
    auto &resetRTZ = *builder.create("s_setreg_imm32_b32 0x1801, 0x0");
    resetRTZ();
  }
  return builder.launch(rewriter, loc, f16_ty, false);
}

// Convert Fp8 to Fp32 on CDNA3
static SmallVector<Value> cvtFp8ToFp32(Location loc,
                                       ConversionPatternRewriter &rewriter,
                                       Value v0, Value v1,
                                       const std::string &fp8_format) {
  assert(fp8_format == "fp8" || fp8_format == "bf8");
  std::string ins_str = "v_cvt_pk_f32_" + fp8_format;

  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto fp8x4VecTy = vec_ty(i8_ty, 4);
  Value fp8x4Vec = b.undef(fp8x4VecTy);
  auto idx0 = b.i32_val(0);
  auto idx1 = b.i32_val(1);
  fp8x4Vec = b.insert_element(fp8x4VecTy, fp8x4Vec, v0, idx0);
  fp8x4Vec = b.insert_element(fp8x4VecTy, fp8x4Vec, v1, idx1);
  auto i32v = b.bitcast(fp8x4Vec, i32_ty);

  GCNBuilder builder1;
  auto &cvt = *builder1.create(ins_str);
  auto res = builder1.newOperand("=v");
  auto operand = builder1.newOperand(i32v, "v");
  cvt(res, operand);
  auto i64v = builder1.launch(rewriter, loc, i64_ty, false);
  auto fp32x2VecTy = vec_ty(f32_ty, 2);
  auto fp32x2Vec = b.bitcast(i64v, fp32x2VecTy);

  SmallVector<Value> ret(2);
  ret[0] = b.extract_element(f32_ty, fp32x2Vec, idx0);
  ret[1] = b.extract_element(f32_ty, fp32x2Vec, idx1);

  return ret;
}

// Convert Fp32 to Bf8/Fp8 on CDNA3
static SmallVector<Value> cvtFp32ToFp8(Location loc,
                                       ConversionPatternRewriter &rewriter,
                                       Value v0, Value v1,
                                       const std::string &fp8_format) {
  assert(fp8_format == "fp8" || fp8_format == "bf8");
  std::string ins_str = "v_cvt_pk_" + fp8_format + "_f32";

  GCNBuilder builder;
  auto &cvt = *builder.create(ins_str);
  auto res = builder.newOperand("=v");
  auto operand0 = builder.newOperand(v0, "v");
  auto operand1 = builder.newOperand(v1, "v");
  cvt(res, operand0, operand1);
  auto fp8x4Vec = builder.launch(rewriter, loc, i32_ty, false);

  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto fp8x4VecTy = vec_ty(i8_ty, 4);
  auto a1 = b.bitcast(fp8x4Vec, fp8x4VecTy);

  SmallVector<Value> ret(2);
  ret[0] = b.extract_element(i8_ty, a1, b.i32_val(0));
  ret[1] = b.extract_element(i8_ty, a1, b.i32_val(1));

  return ret;
}

// Convert OCP Fp8 to Fp32 on CDNA4
static SmallVector<Value>
Fp8E4M3FN_to_Fp32_ScalePk(Location loc, ConversionPatternRewriter &rewriter,
                          const SmallVector<Value> &v) {
  assert(v.size() == 2 || v.size() == 4);
  return hcuCvtScalePkUpcastFromFp8<ROCDL::HCUCvtScalePkF32Fp8Op>(
      loc, rewriter, v, f32_ty, /*resAsI16=*/false);
}

static SmallVector<Value> Fp8E4M3FN_to_Fp32_Pk(Location loc,
                                               ConversionPatternRewriter &rewriter,
                                               const SmallVector<Value> &v) {
  assert(v.size() == 2);
  return HCU_cvtPkUpcastFromFp8<ROCDL::HCUCvtPkF32Fp8Op>(loc, rewriter, v[0],
                                                         v[1]);
}

static ConverterT Fp8E4M3FN_to_Fp32(AMD::HCUISAFeature features) {
  // Prefer CVT_SCALE_PK; else non-scale CVT_FP8F32 pk.
  // Neither: createDestOps uses an fp16 intermediate and must not call this.
  // Assert only when the converter is invoked — getConversionFunc builds the
  // full map eagerly (including unused entries), so a factory-time assert
  // would abort gfx936 SW downcasts like f32->fp8e5 that never need this path.
  if (features & AMD::HCUISAFeature::CVT_SCALE_PK)
    return Fp8E4M3FN_to_Fp32_ScalePk;
  if (features & AMD::HCUISAFeature::CVT_FP8F32)
    return Fp8E4M3FN_to_Fp32_Pk;
  return [](Location, ConversionPatternRewriter &,
            const SmallVector<Value> &) -> SmallVector<Value> {
    assert(false &&
           "fp8e4m3fn->f32 without CVT_SCALE_PK/CVT_FP8F32 must use fp16 "
           "intermediate");
    return {};
  };
}

// Convert OCP Bf8 to Fp32 on CDNA4
static SmallVector<Value>
Fp8E5M2_to_Fp32_ScalePk(Location loc, ConversionPatternRewriter &rewriter,
                        const SmallVector<Value> &v) {
  assert(v.size() == 2 || v.size() == 4);
  return hcuCvtScalePkUpcastFromFp8<ROCDL::HCUCvtScalePkF32Bf8Op>(
      loc, rewriter, v, f32_ty, /*resAsI16=*/false);
}

static SmallVector<Value> Fp8E5M2_to_Fp32_Pk(Location loc,
                                             ConversionPatternRewriter &rewriter,
                                             const SmallVector<Value> &v) {
  assert(v.size() == 2);
  return HCU_cvtPkUpcastFromFp8<ROCDL::HCUCvtPkF32Bf8Op>(loc, rewriter, v[0],
                                                         v[1]);
}

static ConverterT Fp8E5M2_to_Fp32(AMD::HCUISAFeature features) {
  if (features & AMD::HCUISAFeature::CVT_SCALE_PK)
    return Fp8E5M2_to_Fp32_ScalePk;
  if (features & AMD::HCUISAFeature::CVT_FP8F32)
    return Fp8E5M2_to_Fp32_Pk;
  return [](Location, ConversionPatternRewriter &,
            const SmallVector<Value> &) -> SmallVector<Value> {
    assert(false &&
           "fp8e5m2->f32 without CVT_SCALE_PK/CVT_FP8F32 must use fp16 "
           "intermediate");
    return {};
  };
}

// Fp32 -> OCP Fp8 (RTNZ)
static SmallVector<Value>
Fp32_to_Fp8E4M3FN_RTNE_SW(Location loc, ConversionPatternRewriter &rewriter,
                          const SmallVector<Value> &v) {
  SmallVector<Value> result(2);
  for (size_t i = 0; i < 2; i++)
    result[i] = downcastToFp8_RTNE_oneValue<Float32Type, Float8E4M3FNType>(
        loc, rewriter, v[i]);
  return result;
}

// Convert Fp32 to OCP Fp8 on CDNA4
static SmallVector<Value>
Fp32_to_Fp8E4M3FN_RTNE_HW_ScalePk(Location loc,
                                  ConversionPatternRewriter &rewriter,
                                  const SmallVector<Value> &v) {
  assert(v.size() == 2 || v.size() == 4);
  return hcuCvtScalePkDowncastToFp8FromF32<ROCDL::HCUCvtScalePkFp8F32Op>(
      loc, rewriter, v);
}

static SmallVector<Value>
Fp32_to_Fp8E4M3FN_RTNE_HW_Pk(Location loc, ConversionPatternRewriter &rewriter,
                             const SmallVector<Value> &v) {
  assert(v.size() == 2);
  return HCU_cvtPkDowncastToFp8<ROCDL::HCUCvtPkFp8F32Op>(loc, rewriter, v[0],
                                                         v[1]);
}

static ConverterT Fp32_to_Fp8E4M3FN_RTNE(AMD::HCUISAFeature features) {
  if (features & AMD::HCUISAFeature::CVT_SCALE_PK)
    return Fp32_to_Fp8E4M3FN_RTNE_HW_ScalePk;
  return features & AMD::HCUISAFeature::CVT_FP8F32
             ? Fp32_to_Fp8E4M3FN_RTNE_HW_Pk
             : Fp32_to_Fp8E4M3FN_RTNE_SW;
}


// Convert Fp32 to OCP Bf8 on CDNA4
static SmallVector<Value>
Fp32_to_Fp8E5M2_RTNE_SW(Location loc, ConversionPatternRewriter &rewriter,
                        const SmallVector<Value> &v) {
  assert(v.size() == 4);
  auto b = TritonLLVMOpBuilder(loc, rewriter);

  SmallVector<Value> result(4);
  for (size_t i = 0; i < 4; ++i) {
    Value fp32 = v[i];
    Value i32 = b.bitcast(fp32, i32_ty);

    Value s = b.and_(i32_ty, i32, b.i32_val(0x80000000));
    Value exp =
        b.and_(i32_ty, b.lshr(i32_ty, i32, b.i32_val(23)), b.i32_val(0xFF));
    Value man = b.and_(i32_ty, i32, b.i32_val(0x007FFFFF));

    // Convert 8-bit exponent to 5-bit
    Value exp5 = b.select(b.icmp_ult(exp, b.i32_val(0x71)), b.i32_val(0),
                          b.sub(i32_ty, exp, b.i32_val(0x70)));

    // Handle subnormal values (exp5 = 0)
    // - exp <  0x6e: mantissa = 0x00000000 (0)
    // - exp == 0x6e: mantissa = 0x00000000 (0),
    //                           0x00200000 (1/4)
    // - exp == 0x6f: mantissa = 0x00200000 (1/4),
    //                           0x00400000 (1/2)
    // - exp == 0x70: mantissa = 0x00400000 (1/2),
    //                           0x00600000 (3/4),
    //                           0x00800000 (1)
    man = b.select(b.icmp_ult(exp, b.i32_val(0x6e)), b.i32_val(0), man);
    man = b.select(b.icmp_eq(exp, b.i32_val(0x6e)),
                   b.select(b.icmp_ne(man, b.i32_val(0)), b.i32_val(0x00200000),
                            b.i32_val(0)),
                   man);
    man = b.select(b.icmp_eq(exp, b.i32_val(0x6f)),
                   b.select(b.icmp_uge(man, b.i32_val(0x00400000)),
                            b.i32_val(0x00400000), b.i32_val(0x00200000)),
                   man);
    man = b.select(
        b.icmp_eq(exp, b.i32_val(0x70)),
        b.select(b.icmp_ugt(man, b.i32_val(0x00200000)),
                 b.select(b.icmp_uge(man, b.i32_val(0x00600000)),
                          b.i32_val(0x00800000), b.i32_val(0x00600000)),
                 b.i32_val(0x00400000)),
        man);

    // Round 23-bit mantissa to 2-bit nearest, ties to even
    Value sig = b.or_(i32_ty, b.shl(i32_ty, exp5, b.i32_val(23)), man);
    Value bias =
        b.add(i32_ty,
              b.lshr(i32_ty, b.and_(i32_ty, sig, b.i32_val(0x00200000)),
                     b.i32_val(21)),
              b.i32_val(0x000FFFFF));
    i32 = b.add(i32_ty, sig, bias);

    // Handle overflow using saturation mode, by setting sig to be the max.
    // Overflow will happe for the following cases:
    // - Any number equal or larger than 0x0F700000 after rounding
    // - Exponent larged than 0x8E (including infinite 0xFF)
    i32 = b.select(b.or_(b.icmp_ugt(exp, b.i32_val(0x8E)),
                         b.icmp_uge(sig, b.i32_val(0x0F700000))),
                   b.i32_val(0x0F7FFFFF), i32);

    // Handle NaN value by keeping it Nan
    i32 = b.select(
        b.and_(b.icmp_eq(exp, b.i32_val(0xFF)), b.icmp_ne(man, b.i32_val(0x0))),
        b.i32_val(0x0FC00000), i32);

    // Add sign bit
    i32 = b.or_(i32_ty, b.lshr(i32_ty, s, b.i32_val(3)), i32);

    // Truncate to 8-bit
    result[i] = b.trunc(i8_ty, b.lshr(i32_ty, i32, b.i32_val(21)));
  }
  return result;
}

static SmallVector<Value>
Fp32_to_Fp8E5M2_RTNE_HW_ScalePk(Location loc,
                                ConversionPatternRewriter &rewriter,
                                const SmallVector<Value> &v) {
  assert(v.size() == 2 || v.size() == 4);
  return hcuCvtScalePkDowncastToFp8FromF32<ROCDL::HCUCvtScalePkBf8F32Op>(
      loc, rewriter, v);
}

static SmallVector<Value>
Fp32_to_Fp8E5M2_RTNE_HW_Pk(Location loc, ConversionPatternRewriter &rewriter,
                           const SmallVector<Value> &v) {
  assert(v.size() == 2);
  return HCU_cvtPkDowncastToFp8<ROCDL::HCUCvtPkBf8F32Op>(loc, rewriter, v[0],
                                                         v[1]);
}

static ConverterT Fp32_to_Fp8E5M2_RTNE(AMD::HCUISAFeature features) {
  if (features & AMD::HCUISAFeature::CVT_SCALE_PK)
    return Fp32_to_Fp8E5M2_RTNE_HW_ScalePk;
  return features & AMD::HCUISAFeature::CVT_FP8F32
             ? Fp32_to_Fp8E5M2_RTNE_HW_Pk
             : Fp32_to_Fp8E5M2_RTNE_SW;
}

// // Fp32 -> Nanoo Bf8 on CDNA3
// static SmallVector<Value>
// Fp32_to_Fp8E5M2FNUZ_HW(Location loc, ConversionPatternRewriter &rewriter,
//                        const SmallVector<Value> &v) {
//   assert(v.size() == 4);
//   return cvtPkFp32ToF8<ROCDL::CvtPkBf8F32Op>(loc, rewriter, v);
// }

// static SmallVector<Value>
// Fp32_to_Fp8E5M2FNUZ_SW(Location loc, ConversionPatternRewriter &rewriter,
//                        const SmallVector<Value> &v) {
//   assert(v.size() == 2);
//   SmallVector<Value> result(2);
//   result[0] = downcastToFp8_RTNE_oneValue<Float32Type, Float8E5M2FNUZType>(
//       loc, rewriter, v[0]);
//   result[1] = downcastToFp8_RTNE_oneValue<Float32Type, Float8E5M2FNUZType>(
//       loc, rewriter, v[1]);
//   return result;
// }

// ConverterT Fp32_to_Fp8E5M2FNUZ(amdgpu::ISAFamily isaFamily) {
//   return isaFamily == amdgpu::ISAFamily::CDNA3 ? Fp32_to_Fp8E5M2FNUZ_HW
//                                             : Fp32_to_Fp8E5M2FNUZ_SW;
// }

// // Fp32 -> Nanoo Fp8 on CDNA3
// static SmallVector<Value>
// Fp32_to_Fp8E4M3FNUZ_HW(Location loc, ConversionPatternRewriter &rewriter,
//                        const SmallVector<Value> &v) {
//   assert(v.size() == 4);
//   return cvtPkFp32ToF8<ROCDL::CvtPkFp8F32Op>(loc, rewriter, v);
// }

// static SmallVector<Value>
// Fp32_to_Fp8E4M3FNUZ_SW(Location loc, ConversionPatternRewriter &rewriter,
//                        const SmallVector<Value> &v) {
//   assert(v.size() == 2);
//   SmallVector<Value> result(2);
//   result[0] = downcastToFp8_RTNE_oneValue<Float32Type, Float8E4M3FNUZType>(
//       loc, rewriter, v[0]);
//   result[1] = downcastToFp8_RTNE_oneValue<Float32Type, Float8E4M3FNUZType>(
//       loc, rewriter, v[1]);
//   return result;
// }

// static ConverterT Fp32_to_Fp8E4M3FNUZ(amdgpu::ISAFamily isaFamily) {
//   return isaFamily == amdgpu::ISAFamily::CDNA4 ? Fp32_to_Fp8E4M3FNUZ_SW
//                                             : Fp32_to_Fp8E4M3FNUZ_HW;
// }

// // Nanoo Bf8 -> Fp32 on CDNA3
// static SmallVector<Value>
// Fp8E5M2FNUZ_to_Fp32(Location loc, ConversionPatternRewriter &rewriter,
//                     const SmallVector<Value> &v) {
//   assert(v.size() == 4);
//   return cvtPkF8ToFp32<ROCDL::CvtPkF32Bf8Op>(loc, rewriter, v);
// }

// // Nanoo Fp8 -> Fp32 on CDNA3
// static SmallVector<Value>
// Fp8E4M3FNUZ_to_Fp32(Location loc, ConversionPatternRewriter &rewriter,
//                     const SmallVector<Value> &v) {
//   assert(v.size() == 4);
//   return cvtPkF8ToFp32<ROCDL::CvtPkF32Fp8Op>(loc, rewriter, v);
// }

// static SmallVector<Value>
// Fp16_to_Fp8E5M2FNUZ_SW(Location loc, ConversionPatternRewriter &rewriter,
//                        const SmallVector<Value> &v) {
//   assert(v.size() == 2);
//   SmallVector<Value> vFp32 = {cvtFp16ToFp32(loc, rewriter, v[0]),
//                               cvtFp16ToFp32(loc, rewriter, v[1])};
//   return Fp32_to_Fp8E5M2FNUZ_SW(loc, rewriter, vFp32);
// }

// static SmallVector<Value>
// Fp16_to_Fp8E5M2FNUZ_HW(Location loc, ConversionPatternRewriter &rewriter,
//                        const SmallVector<Value> &v) {
//   SmallVector<Value> f32Vec(4);
//   for (size_t i = 0; i < 4; i++)
//     f32Vec[i] = cvtFp16ToFp32(loc, rewriter, v[i]);

//   // Convert fp32 to bf8
//   return cvtPkFp32ToF8<ROCDL::CvtPkBf8F32Op>(loc, rewriter, f32Vec);
// }

// ConverterT Fp16_to_Fp8E5M2FNUZ(amdgpu::ISAFamily isaFamily) {
//   return isaFamily == amdgpu::ISAFamily::CDNA3 ? Fp16_to_Fp8E5M2FNUZ_HW
//                                             : Fp16_to_Fp8E5M2FNUZ_SW;
// }

static Value Fp8E4M3FN_to_Fp16_oneValue(Location loc,
                                          ConversionPatternRewriter &rewriter,
                                        Value v) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto fp8x2VecTy = vec_ty(i8_ty, 2);
  Value a = b.undef(fp8x2VecTy);
  a = b.insert_element(fp8x2VecTy, a, b.i8_val(0), b.i32_val(0));
  a = b.insert_element(fp8x2VecTy, a, v, b.i32_val(1));
  a = b.bitcast(a, i16_ty);

  // Get sign and absolute value
  Value sign = b.and_(a, b.i16_val(0x8000));
  a = b.and_(a, b.i16_val(0x7FFF));

  // Right shift 1 bit to adjust the positions of exponent and mantissa
  a = b.lshr(a, b.i16_val(1));

  // Adjust exponent, (15 - 7) << 10 === 0x2000
  a = b.add(a, b.i16_val(0x2000));

  // Check NaN
  Value vAbs = b.and_(b.bitcast(v, i8_ty), b.i8_val(0x7F));
  a = b.select(b.icmp_eq(vAbs, b.i8_val(0x7F)), b.i16_val(0x7E00), a);

  // Check denorms and zero
  // Here we use a LUT to map S.0000.000 ~ S.0000.111 to its corresponding fp16
  // value
  constexpr size_t lutSize = 8;
  static constexpr int denormsAndZeroLut[lutSize] = {
      0x0000, 0x1800, 0x1C00, 0x1E00, 0x2000, 0x2100, 0x2200, 0x2300};

  for (int i = 0; i < lutSize; i++) {
    a = b.select(b.icmp_eq(vAbs, b.i8_val(i)), b.i16_val(denormsAndZeroLut[i]),
                 a);
  }

  // Set sign
  a = b.or_(a, sign);
  a = b.bitcast(a, f16_ty);

  return a;
}

// Ocp Fp8->Fp16
static SmallVector<Value>
Fp8E4M3FN_to_Fp16_SW(Location loc, ConversionPatternRewriter &rewriter,
                     const SmallVector<Value> &values) {
  SmallVector<Value> results(2);
  results[0] = Fp8E4M3FN_to_Fp16_oneValue(loc, rewriter, values[0]);
  results[1] = Fp8E4M3FN_to_Fp16_oneValue(loc, rewriter, values[1]);
  return results;
}

static SmallVector<Value>
Fp8E4M3FN_to_Fp16_HW(Location loc, ConversionPatternRewriter &rewriter,
                     const SmallVector<Value> &v) {
  assert(v.size() == 2 || v.size() == 4);
  return hcuCvtScalePkUpcastFromFp8<ROCDL::HCUCvtScalePkF16Fp8Op>(
      loc, rewriter, v, f16_ty, /*resAsI16=*/false);
}

ConverterT Fp8E4M3FN_to_Fp16(AMD::HCUISAFeature features) {
  return features & AMD::HCUISAFeature::CVT_SCALE_PK
             ? Fp8E4M3FN_to_Fp16_HW
             : Fp8E4M3FN_to_Fp16_SW;
}

// Ocp Bf8->Fp16
static SmallVector<Value>
Fp8E5M2_to_Fp16_SW(Location loc, ConversionPatternRewriter &rewriter,
                   const SmallVector<Value> &v) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto fp8x4VecTy = vec_ty(i8_ty, 4);
  Value a0 = b.undef(fp8x4VecTy);
  a0 = b.insert_element(fp8x4VecTy, a0, b.int_val(8, 0), b.i32_val(0));
  a0 = b.insert_element(fp8x4VecTy, a0, v[0], b.i32_val(1));
  a0 = b.insert_element(fp8x4VecTy, a0, b.int_val(8, 0), b.i32_val(2));
  a0 = b.insert_element(fp8x4VecTy, a0, v[1], b.i32_val(3));
  a0 = b.bitcast(a0, i32_ty);
  Value a1 = b.undef(fp8x4VecTy);
  a1 = b.insert_element(fp8x4VecTy, a1, b.int_val(8, 0), b.i32_val(0));
  a1 = b.insert_element(fp8x4VecTy, a1, v[2], b.i32_val(1));
  a1 = b.insert_element(fp8x4VecTy, a1, b.int_val(8, 0), b.i32_val(2));
  a1 = b.insert_element(fp8x4VecTy, a1, v[3], b.i32_val(3));
  a1 = b.bitcast(a1, i32_ty);

  auto fp16x2VecTy = vec_ty(f16_ty, 2);
  auto fp16x2Vec0 = b.bitcast(a0, fp16x2VecTy);
  auto fp16x2Vec1 = b.bitcast(a1, fp16x2VecTy);

  return {b.extract_element(f16_ty, fp16x2Vec0, b.i32_val(0)),
          b.extract_element(f16_ty, fp16x2Vec0, b.i32_val(1)),
          b.extract_element(f16_ty, fp16x2Vec1, b.i32_val(0)),
          b.extract_element(f16_ty, fp16x2Vec1, b.i32_val(1))};
}

static SmallVector<Value>
Fp8E5M2_to_Fp16_HW(Location loc, ConversionPatternRewriter &rewriter,
                   const SmallVector<Value> &v) {
  assert(v.size() == 2 || v.size() == 4);
  return hcuCvtScalePkUpcastFromFp8<ROCDL::HCUCvtScalePkF16Bf8Op>(
      loc, rewriter, v, f16_ty, /*resAsI16=*/false);
}

ConverterT Fp8E5M2_to_Fp16(AMD::HCUISAFeature features) {
  return features & AMD::HCUISAFeature::CVT_SCALE_PK
             ? Fp8E5M2_to_Fp16_HW
             : Fp8E5M2_to_Fp16_SW;
}

static SmallVector<Value>
convertFp32ToFp16RTZ(Location loc, ConversionPatternRewriter &rewriter,
                     const SmallVector<Value> &v) {
  assert(v.size() == 2);

  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Type v2f16Ty = vec_ty(f16_ty, 2);

  Value result;
  result = ROCDL::CvtPkRtz::create(rewriter, loc, v2f16Ty, v[0], v[1]);
  SmallVector<Value> ret(2);
  auto idx0 = b.i32_val(0);
  auto idx1 = b.i32_val(1);
  ret[0] = b.extract_element(f16_ty, result, idx0);
  ret[1] = b.extract_element(f16_ty, result, idx1);
  return ret;
}

// Fp32->Fp16/Bf16 (RTNE) in GFX950
static SmallVector<Value>
convertFp32ToFp16RTNE(Location loc, ConversionPatternRewriter &rewriter,
                      ArrayRef<Value> v, Type outElemTy) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  if (v.size() == 1)
    return {b.fptrunc(outElemTy, v.front())};

  assert(v.size() == 2);
  auto inVecTy = vec_ty(f32_ty, 2);
  auto retVecTy = vec_ty(outElemTy, 2);
  Value inVec = b.undef(inVecTy);
  auto idx0 = b.i32_val(0);
  auto idx1 = b.i32_val(1);
  inVec = b.insert_element(inVecTy, inVec, v[0], idx0);
  inVec = b.insert_element(inVecTy, inVec, v[1], idx1);
  Value retVec = b.fptrunc(retVecTy, inVec);
  SmallVector<Value> ret(2);
  ret[0] = b.extract_element(outElemTy, retVec, idx0);
  ret[1] = b.extract_element(outElemTy, retVec, idx1);
  return ret;
}

static SmallVector<Value>
Fp32_to_Fp8E5M2_RTZ(Location loc, ConversionPatternRewriter &rewriter,
                    const SmallVector<Value> &v) {
  assert(v.size() == 4);
  SmallVector<Value> inVals(2);
  inVals[0] = v[0];
  inVals[1] = v[1];
  auto f16Vec = convertFp32ToFp16RTZ(loc, rewriter, inVals);
  SmallVector<Value> vec(4);
  vec[0] = f16Vec[0];
  vec[1] = f16Vec[1];
  inVals[0] = v[2];
  inVals[1] = v[3];
  f16Vec = convertFp32ToFp16RTZ(loc, rewriter, inVals);
  vec[2] = f16Vec[0];
  vec[3] = f16Vec[1];
  return Fp16_to_Fp8E5M2_RTZ(loc, rewriter, vec);
}

static SmallVector<Value>
convertFp32ToBf16PairRTNE(Location loc, ConversionPatternRewriter &rewriter,
                          Value v0, Value v1) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  // Match the scalar software RTNE and canonical NaN (0x7fff), but retain
  // the rounded bits in the upper half for direct pair packing.
  auto roundToBf16Bits = [&](Value v) {
    Value bits = b.bitcast(v, i32_ty);
    Value lsb = b.and_(i32_ty, b.lshr(i32_ty, bits, b.i32_val(16)), b.i32_val(1));
    Value rounded = b.add(b.add(bits, lsb), b.i32_val(0x7FFF));
    return b.select(checkIsNan(b, v), b.i32_val(0x7FFF0000), rounded);
  };
  Value lo = roundToBf16Bits(v0);
  Value hi = roundToBf16Bits(v1);
  // Extract bytes 2/3 from each rounded value directly, rather than shifting
  // each value by 16 and then packing its low half. No lane exchange is needed.
  // permute expands the nibble selector 0x7632 to byte selector 0x07060302.
  Value packed = LLVM::AMD::permute(loc, rewriter, hi, lo, b.i32_val(0x7632));
  Value pair = b.bitcast(packed, vec_ty(bf16_ty, 2));
  return {b.extract_element(bf16_ty, pair, b.i32_val(0)),
          b.extract_element(bf16_ty, pair, b.i32_val(1))};
}

static Value convertBf16ToFp32(Location loc,
                               ConversionPatternRewriter &rewriter,
                               const Value &v, bool capBF16F32) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  if (capBF16F32) {
    auto as_int16 = b.bitcast(v, i16_ty);
    auto as_int32 = b.zext(i32_ty, as_int16);
    return ROCDL::HCUCvtF32Bf16Op::create(
        rewriter, loc, f32_ty, as_int32, b.false_val(), b.i32_val(0),
        b.false_val());
  }

  auto as_int16 = b.bitcast(v, i16_ty);
  auto as_int32 = b.zext(i32_ty, as_int16);
  auto shifted = b.shl(i32_ty, as_int32, b.i32_val(16));
  return b.bitcast(shifted, f32_ty);
}

static Value convertFp32ToBf16(Location loc,
                               ConversionPatternRewriter &rewriter,
                               const Value &v, const RoundingMode rounding,
                               bool capBF16F32) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  // TODO: switch back to the inline-asm path after the backend can insert
  // hazard snoops automatically for this conversion sequence.
  if (capBF16F32 && rounding == RoundingMode::RTNE) {
    auto val = ROCDL::HCUCvtBf16F32Op::create(rewriter, loc, i16_ty, v,
                                              b.false_val(), b.false_val());
    return b.bitcast(val, bf16_ty);
  }

  auto as_int32 = b.bitcast(v, i32_ty);
  if (rounding == RoundingMode::RTZ) {
    auto shifted = b.lshr(i32_ty, as_int32, b.i32_val(16));
    auto truncated = b.trunc(i16_ty, shifted);
    return b.bitcast(truncated, bf16_ty);
  }

  // This implementation is a faster version for fp32 to bf16 type conversion
  // It is from CK:
  // https://github.com/cgmillette/composable_kernel/commit/24e75bef6aa5
  // It uses less VGPR and less number of instructions compared to the
  // previous implementation
  Value isNan = checkIsNan(b, v);
  Value v16 = b.i32_val(16);
  Value tmp = b.and_(i32_ty, b.lshr(i32_ty, as_int32, v16), b.i32_val(1));

  Value v7FFF = b.i32_val(0x7FFF);
  Value s1 = b.add(as_int32, tmp);
  Value s2 = b.add(s1, v7FFF);

  Value vNan = b.i32_val(0x7FFF0000);
  Value res = b.select(isNan, vNan, s2);

  Value shifted = b.lshr(i32_ty, res, v16);
  Value truncated = b.trunc(i16_ty, shifted);
  return b.bitcast(truncated, bf16_ty);
}

// Fp32_to_F16/Bf16 RTNE
static SmallVector<Value> Fp32_to_F16_RTNE(Location loc,
                                           ConversionPatternRewriter &rewriter,
                                           Type inElemTy, Type outElemTy,
                                           MultipleOperandsRange operands,
                                           amdgpu::ISAFamily isaFamily,
                                           bool capBF16F32) {
  // For CDNA4 we can potentially use packed v_cvt_pk_[b]f16_f32 instructions.
  if (isaFamily == amdgpu::ISAFamily::CDNA4) {
    SmallVector<Value> inVals;
    size_t numElem = std::min(size_t(2), operands.size());
    inVals.reserve(numElem);
    for (unsigned i = 0; i < numElem; i++) {
      inVals.push_back(operands[i][0]);
    }
    return convertFp32ToFp16RTNE(loc, rewriter, inVals, outElemTy);
  }

  if (outElemTy.isBF16()) {
    assert(inElemTy.isF32() && "unsupported conversion");
    return {convertFp32ToBf16(loc, rewriter, operands[0][0],
                               RoundingMode::RTNE, capBF16F32)};
  }
  return {LLVM::FPTruncOp::create(rewriter, loc, outElemTy, operands[0][0])};
}

// static Value Fp8E5M2FNUZ_to_Fp16_oneValue(Location loc,
//                                           ConversionPatternRewriter &rewriter,
//                                           Value v) {
//   auto b = TritonLLVMOpBuilder(loc, rewriter);
//   auto fp8x2VecTy = vec_ty(i8_ty, 2);
//   Value a = b.undef(fp8x2VecTy);
//   a = b.insert_element(fp8x2VecTy, a, b.int_val(8, 0), b.i32_val(0));
//   a = b.insert_element(fp8x2VecTy, a, v, b.i32_val(1));
//   a = b.bitcast(a, i16_ty);

//   auto e = b.and_(i16_ty, a, b.int_val(16, 0x7C00));
//   auto m = b.and_(i16_ty, a, b.int_val(16, 0x0300));
//   auto sign = b.and_(i16_ty, a, b.int_val(16, 0x8000));

//   // check whether all exponents are zeros
//   auto e_is_zero = b.icmp_eq(e, b.int_val(16, 0x0));

//   // case 1, e is zero, need to move m right by 1 bit
//   auto m1 = b.lshr(i16_ty, m, b.int_val(16, 1));
//   auto o0 = b.or_(i16_ty, sign, m1);

//   // case 2, e is nonzero, sub exponent by 1
//   auto e1 = b.sub(i16_ty, e, b.int_val(16, 0x0400));

//   auto e_is_one = b.icmp_eq(e, b.int_val(16, 0x0400));
//   auto m2 = b.add(i16_ty, m1, b.int_val(16, 0x0200));

//   auto o1 = b.or_(i16_ty, sign, b.or_(i16_ty, m, e1));
//   auto o2 = b.or_(i16_ty, sign, m2);

//   auto o12 = b.select(e_is_one, o2, o1);
//   auto o = b.select(e_is_zero, o0, o12);

//   return b.bitcast(o, f16_ty);
// }

// static SmallVector<Value>
// Fp8E5M2FNUZ_to_Fp16_SW(Location loc, ConversionPatternRewriter &rewriter,
//                        const SmallVector<Value> &v) {
//   assert(v.size() == 4);
//   SmallVector<Value> result(4);
//   for (size_t i = 0; i < 4; i++)
//     result[i] = Fp8E5M2FNUZ_to_Fp16_oneValue(loc, rewriter, v[i]);
//   return result;
// }

// static SmallVector<Value>
// Fp8E5M2FNUZ_to_Fp16_HW(Location loc, ConversionPatternRewriter &rewriter,
//                        const SmallVector<Value> &v) {
//   assert(v.size() == 4);
//   // Convert Bf8 to fp32
//   SmallVector<Value> ret =
//       cvtPkF8ToFp32<ROCDL::CvtPkF32Bf8Op>(loc, rewriter, v);

//   // Convert fp32 to fp16
//   for (size_t i = 0; i < 4; i++)
//     ret[i] = LLVM::AMD::cvtFp32ToFp16RTNE_oneValue(loc, rewriter, ret[i]);

//   return ret;
// }

// ConverterT Fp8E5M2FNUZ_to_Fp16(amdgpu::ISAFamily isaFamily) {
//   return isaFamily == amdgpu::ISAFamily::CDNA3 ? Fp8E5M2FNUZ_to_Fp16_HW
//                                             : Fp8E5M2FNUZ_to_Fp16_SW;
// }

// OCP Bf8/Fp8 -> Bf16
template <typename SrcFPType>
static SmallVector<Value> OcpF8_to_Bf16_SW(Location loc,
                                          ConversionPatternRewriter &rewriter,
                                          const SmallVector<Value> &v) {
  static_assert(std::is_same_v<SrcFPType, Float8E4M3FNType> ||
                std::is_same_v<SrcFPType, Float8E5M2Type>);
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto fp8x4VecTy = vec_ty(i8_ty, 4);
  Value a0 = b.undef(fp8x4VecTy);
  a0 = b.insert_element(fp8x4VecTy, a0, b.int_val(8, 0), b.i32_val(0));
  a0 = b.insert_element(fp8x4VecTy, a0, v[0], b.i32_val(1));
  a0 = b.insert_element(fp8x4VecTy, a0, b.int_val(8, 0), b.i32_val(2));
  a0 = b.insert_element(fp8x4VecTy, a0, v[1], b.i32_val(3));
  a0 = b.bitcast(a0, i32_ty);

  Value a1 = b.undef(fp8x4VecTy);
  a1 = b.insert_element(fp8x4VecTy, a1, b.int_val(8, 0), b.i32_val(0));
  a1 = b.insert_element(fp8x4VecTy, a1, v[2], b.i32_val(1));
  a1 = b.insert_element(fp8x4VecTy, a1, b.int_val(8, 0), b.i32_val(2));
  a1 = b.insert_element(fp8x4VecTy, a1, v[3], b.i32_val(3));
  a1 = b.bitcast(a1, i32_ty);

  Value b0 = b.and_(i32_ty, a0, b.i32_val(0x7fff7fff));
  Value b1 = b.and_(i32_ty, a1, b.i32_val(0x7fff7fff));
  uint32_t reducedMantissaBits;
  float upcastBias;
  if constexpr (std::is_same_v<SrcFPType, Float8E4M3FNType>) {
    reducedMantissaBits = 4; // 3 + 8 - 7
    upcastBias = 0x1p+120;   // 2^(127-7)
  } else {
    reducedMantissaBits = 3; // 2 + 8 - 7
    upcastBias = 0x1p+112;   // 2^(127-15)
  }
  b0 = b.lshr(i32_ty, b0, b.i32_val(reducedMantissaBits));
  b1 = b.lshr(i32_ty, b1, b.i32_val(reducedMantissaBits));

  Value c0 = b.shl(i32_ty, b0, b.i32_val(16));
  Value c1 = b.and_(i32_ty, b0, b.i32_val(0xFFFF0000));
  Value c2 = b.shl(i32_ty, b1, b.i32_val(16));
  Value c3 = b.and_(i32_ty, b1, b.i32_val(0xFFFF0000));

  c0 = b.bitcast(c0, f32_ty);
  c1 = b.bitcast(c1, f32_ty);
  c2 = b.bitcast(c2, f32_ty);
  c3 = b.bitcast(c3, f32_ty);

  Value d0 = b.fmul(f32_ty, c0, b.f32_val(upcastBias));
  Value d1 = b.fmul(f32_ty, c1, b.f32_val(upcastBias));
  Value d2 = b.fmul(f32_ty, c2, b.f32_val(upcastBias));
  Value d3 = b.fmul(f32_ty, c3, b.f32_val(upcastBias));

  d0 = b.bitcast(d0, i32_ty);
  d1 = b.bitcast(d1, i32_ty);
  d2 = b.bitcast(d2, i32_ty);
  d3 = b.bitcast(d3, i32_ty);

  Value out0 = b.or_(i32_ty, b.lshr(i32_ty, d0, b.i32_val(16)), d1);
  Value out1 = b.or_(i32_ty, b.lshr(i32_ty, d2, b.i32_val(16)), d3);

  Value sign0 = b.and_(i32_ty, a0, b.i32_val(0x80008000));
  Value sign1 = b.and_(i32_ty, a1, b.i32_val(0x80008000));

  out0 = b.or_(i32_ty, out0, sign0);
  out1 = b.or_(i32_ty, out1, sign1);

  auto bf16x2VecTy = vec_ty(bf16_ty, 2);
  out0 = b.bitcast(out0, bf16x2VecTy);
  out1 = b.bitcast(out1, bf16x2VecTy);

  return {b.extract_element(bf16_ty, out0, b.i32_val(0)),
          b.extract_element(bf16_ty, out0, b.i32_val(1)),
          b.extract_element(bf16_ty, out1, b.i32_val(0)),
          b.extract_element(bf16_ty, out1, b.i32_val(1))};
}

static SmallVector<Value>
Fp8E5M2_to_Bf16_SW(Location loc, ConversionPatternRewriter &rewriter,
                   const SmallVector<Value> &v) {
  return OcpF8_to_Bf16_SW<Float8E5M2Type>(loc, rewriter, v);
}

static SmallVector<Value>
Fp8E5M2_to_Bf16_HW(Location loc, ConversionPatternRewriter &rewriter,
                   const SmallVector<Value> &v) {
  assert(v.size() == 2 || v.size() == 4);
  return hcuCvtScalePkUpcastFromFp8<ROCDL::HCUCvtScalePkBf16Bf8Op>(
      loc, rewriter, v, bf16_ty, /*resAsI16=*/true);
}

ConverterT Fp8E5M2_to_Bf16(AMD::HCUISAFeature features) {
  // gfx946 maps to CDNA4 family but must not take AMD CDNA4 HW stubs.
  return features & AMD::HCUISAFeature::CVT_SCALE_PK
             ? Fp8E5M2_to_Bf16_HW
             : Fp8E5M2_to_Bf16_SW;
}

// Bf16 -> OCP Bf8
static SmallVector<Value>
Bf16_to_Fp8E5M2_SW(Location loc, ConversionPatternRewriter &rewriter,
                   const SmallVector<Value> &v) {
  assert(v.size() == 4);
  auto b = TritonLLVMOpBuilder(loc, rewriter);

  SmallVector<Value> result(4);
  for (size_t i = 0; i < 4; ++i) {
    Value fp16 = v[i];
    Value i16 = b.bitcast(fp16, i16_ty);

    Value s = b.and_(i16_ty, i16, b.i16_val(0x8000));
    Value exp =
        b.and_(i16_ty, b.lshr(i16_ty, i16, b.i16_val(7)), b.i16_val(0xFF));
    Value man = b.and_(i16_ty, i16, b.i16_val(0x7F));

    // Convert 8-bit exponent to 5-bit exponent
    Value exp5 = b.select(b.icmp_ult(exp, b.i16_val(0x71)), b.i16_val(0),
                          b.sub(i16_ty, exp, b.i16_val(0x70)));

    // Handle subnormal values (exp5 = 0)
    // - exp <  0x6e: mantissa = 0x0000 (0)
    // - exp == 0x6e: mantissa = 0x0000 (0),
    //                           0x0020 (1/4)
    // - exp == 0x6f: mantissa = 0x0020 (1/4),
    //                           0x0040 (1/2)
    // - exp == 0x70: mantissa = 0x0040 (1/2),
    //                           0x0060 (3/4),
    //                           0x0080 (1)
    man = b.select(b.icmp_ult(exp, b.i16_val(0x6e)), b.i16_val(0), man);
    man = b.select(
        b.icmp_eq(exp, b.i16_val(0x6e)),
        b.select(b.icmp_ne(man, b.i16_val(0)), b.i16_val(0x0020), b.i16_val(0)),
        man);
    man = b.select(b.icmp_eq(exp, b.i16_val(0x6f)),
                   b.select(b.icmp_uge(man, b.i16_val(0x0040)),
                            b.i16_val(0x0040), b.i16_val(0x0020)),
                   man);
    man = b.select(b.icmp_eq(exp, b.i16_val(0x70)),
                   b.select(b.icmp_ugt(man, b.i16_val(0x0020)),
                            b.select(b.icmp_uge(man, b.i16_val(0x0060)),
                                     b.i16_val(0x0080), b.i16_val(0x0060)),
                            b.i16_val(0x0040)),
                   man);

    // Round 7-bit mantissa to 2-bit
    Value sig = b.or_(i16_ty, b.shl(i16_ty, exp5, b.i16_val(7)), man);
    Value bias = b.add(
        i16_ty,
        b.lshr(i16_ty, b.and_(i16_ty, sig, b.i16_val(0x0020)), b.i16_val(5)),
        b.i16_val(0x000F));
    i16 = b.add(i16_ty, sig, bias);

    // Handle overflow using saturation mode, by setting sig to be the max.
    // Overflow will happe for the following cases:
    // - Any number equal or larger than 0x0F70 after rounding
    // - Exponent larged than 0x8E (including infinite 0xFF)
    i16 = b.select(b.or_(b.icmp_ugt(exp, b.i16_val(0x8E)),
                         b.icmp_uge(sig, b.i16_val(0x0F70))),
                   b.i16_val(0x0F7F), i16);

    // Handle NaN value by keeping it Nan
    i16 = b.select(
        b.and_(b.icmp_eq(exp, b.i16_val(0xFF)), b.icmp_ne(man, b.i16_val(0x0))),
        b.i16_val(0x0FC0), i16);

    // Add sign bit
    i16 = b.or_(i16_ty, b.lshr(i16_ty, s, b.i16_val(3)), i16);

    // Truncate to 8-bit
    result[i] = b.trunc(i8_ty, b.lshr(i16_ty, i16, b.i16_val(5)));
  }

  return result;
}

static SmallVector<Value>
Bf16_to_Fp8E5M2_HW(Location loc, ConversionPatternRewriter &rewriter,
                   const SmallVector<Value> &v) {
  assert(v.size() == 2 || v.size() == 4);
  return hcuCvtScalePkDowncastToFp8FromF16<ROCDL::HCUCvtScalePkBf8Bf16Op>(
      loc, rewriter, v, /*srcIsBf16=*/true);
}

static ConverterT Bf16_to_Fp8E5M2(AMD::HCUISAFeature features) {
  return features & AMD::HCUISAFeature::CVT_SCALE_PK
             ? Bf16_to_Fp8E5M2_HW
             : Bf16_to_Fp8E5M2_SW;
}

// Bf16 -> OCP Fp8 using RTNE
static SmallVector<Value>
Bf16_to_Fp8E4M3FN_RTNE_SW(Location loc, ConversionPatternRewriter &rewriter,
                          const SmallVector<Value> &v) {

  assert(v.size() == 2);
  SmallVector<Value> result(2);
  for (size_t i = 0; i < 2; ++i)
    result[i] = downcastToFp8_RTNE_oneValue<BFloat16Type, Float8E4M3FNType>(
        loc, rewriter, v[i]);
  return result;
}

static SmallVector<Value>
Bf16_to_Fp8E4M3FN_RTNE_HW(Location loc, ConversionPatternRewriter &rewriter,
                          const SmallVector<Value> &v) {
  assert(v.size() == 2 || v.size() == 4);
  return hcuCvtScalePkDowncastToFp8FromF16<ROCDL::HCUCvtScalePkFp8Bf16Op>(
      loc, rewriter, v, /*srcIsBf16=*/true);
}

ConverterT Bf16_to_Fp8E4M3FN(AMD::HCUISAFeature features) {
  return features & AMD::HCUISAFeature::CVT_SCALE_PK
             ? Bf16_to_Fp8E4M3FN_RTNE_HW
             : Bf16_to_Fp8E4M3FN_RTNE_SW;
}

// fp8e4m3fn to bf16
static SmallVector<Value>
Fp8E4M3FN_to_Bf16_SW(Location loc, ConversionPatternRewriter &rewriter,
                     const SmallVector<Value> &v) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto fp8x4VecTy = vec_ty(i8_ty, 4);
  Value a0 = b.undef(fp8x4VecTy);
  a0 = b.insert_element(fp8x4VecTy, a0, b.int_val(8, 0), b.i32_val(0));
  a0 = b.insert_element(fp8x4VecTy, a0, v[0], b.i32_val(1));
  a0 = b.insert_element(fp8x4VecTy, a0, b.int_val(8, 0), b.i32_val(2));
  a0 = b.insert_element(fp8x4VecTy, a0, v[1], b.i32_val(3));
  a0 = b.bitcast(a0, i32_ty);

  Value b0 = b.and_(i32_ty, a0, b.i32_val(0x7fff7fff));
  b0 = b.lshr(i32_ty, b0, b.i32_val(4));

  Value c0 = b.shl(i32_ty, b0, b.i32_val(16));
  Value c1 = b.and_(i32_ty, b0, b.i32_val(0xFFFF0000));
  c0 = b.bitcast(c0, f32_ty);
  c1 = b.bitcast(c1, f32_ty);

  Value d0 = b.fmul(f32_ty, c0, b.f32_val(0x1p+120)); // bias 2**(127-7)
  Value d1 = b.fmul(f32_ty, c1, b.f32_val(0x1p+120));
  d0 = b.bitcast(d0, i32_ty);
  d1 = b.bitcast(d1, i32_ty);

  Value out0 = b.or_(i32_ty, b.lshr(i32_ty, d0, b.i32_val(16)), d1);
  Value sign0 = b.and_(i32_ty, a0, b.i32_val(0x80008000));
  out0 = b.or_(i32_ty, out0, sign0);

  auto bf16x2VecTy = vec_ty(bf16_ty, 2);
  out0 = b.bitcast(out0, bf16x2VecTy);
  return {b.extract_element(bf16_ty, out0, b.i32_val(0)),
          b.extract_element(bf16_ty, out0, b.i32_val(1))};
}

static SmallVector<Value>
Fp8E4M3FN_to_Bf16_HW(Location loc, ConversionPatternRewriter &rewriter,
                     const SmallVector<Value> &v) {
  assert(v.size() == 2 || v.size() == 4);
  return hcuCvtScalePkUpcastFromFp8<ROCDL::HCUCvtScalePkBf16Fp8Op>(
      loc, rewriter, v, bf16_ty, /*resAsI16=*/true);
}

ConverterT Fp8E4M3FN_to_Bf16(AMD::HCUISAFeature features) {
  return features & AMD::HCUISAFeature::CVT_SCALE_PK
             ? Fp8E4M3FN_to_Bf16_HW
             : Fp8E4M3FN_to_Bf16_SW;
}

// static ConverterT Fp8E4M3FNUZ_to_Bf16(amdgpu::ISAFamily isaFamily) {
//   return isaFamily == amdgpu::ISAFamily::CDNA4 ? Fp8E4M3FNUZ_to_Bf16_SW
//                                             : Fp8E4M3FNUZ_to_Bf16_HW;
// }

// // bf16 to fp8e4m3fnuz
// static SmallVector<Value>
// Bf16_to_Fp8E4M3FNUZ_HW(Location loc, ConversionPatternRewriter &rewriter,
//                        const SmallVector<Value> &v) {
//   assert(v.size() == 4);
//   SmallVector<Value> fp32Vec(4);
//   for (size_t i = 0; i < 4; i++)
//     fp32Vec[i] = convertBf16ToFp32(loc, rewriter, v[i]);
//   return cvtPkFp32ToF8<ROCDL::CvtPkFp8F32Op>(loc, rewriter, fp32Vec);
// }

// static SmallVector<Value>
// Bf16_to_Fp8E4M3FNUZ_SW(Location loc, ConversionPatternRewriter &rewriter,
//                        const SmallVector<Value> &v) {
//   assert(v.size() == 4);
//   SmallVector<Value> result(4);
//   for (size_t i = 0; i < 4; i++)
//     result[i] = downcastToFp8_RTNE_oneValue<BFloat16Type, Float8E4M3FNUZType>(
//         loc, rewriter, v[i]);
//   return result;
// }

// static ConverterT Bf16_to_Fp8E4M3FNUZ(amdgpu::ISAFamily isaFamily) {
//   return isaFamily == amdgpu::ISAFamily::CDNA4 ? Bf16_to_Fp8E4M3FNUZ_SW
//                                             : Bf16_to_Fp8E4M3FNUZ_HW;
// }

// // fp8e5m2fnuz to bf16
// static SmallVector<Value>
// Fp8E5M2FNUZ_to_Bf16(Location loc, ConversionPatternRewriter &rewriter,
//                     const SmallVector<Value> &v) {
//   assert(v.size() == 4);
//   auto ret = cvtPkF8ToFp32<ROCDL::CvtPkF32Bf8Op>(loc, rewriter, v);
//   for (size_t i = 0; i < 4; i++)
//     ret[i] = convertFp32ToBf16(loc, rewriter, ret[i], RoundingMode::RTZ);
//   return ret;
// }

// // bf16 to fp8e5m2fnuz
// static SmallVector<Value>
// Bf16_to_Fp8E5M2FNUZ_HW(Location loc, ConversionPatternRewriter &rewriter,
//                        const SmallVector<Value> &v) {
//   assert(v.size() == 4);
//   SmallVector<Value> f32Vec(4);
//   for (size_t i = 0; i < 4; i++)
//     f32Vec[i] = convertBf16ToFp32(loc, rewriter, v[i]);
//   return cvtPkFp32ToF8<ROCDL::CvtPkBf8F32Op>(loc, rewriter, f32Vec);
// }

// static SmallVector<Value>
// Bf16_to_Fp8E5M2FNUZ_SW(Location loc, ConversionPatternRewriter &rewriter,
//                        const SmallVector<Value> &v) {
//   assert(v.size() == 4);
//   SmallVector<Value> result(4);
//   for (size_t i = 0; i < 4; i++)
//     result[i] = downcastToFp8_RTNE_oneValue<BFloat16Type, Float8E5M2FNUZType>(
//         loc, rewriter, v[i]);
//   return result;
// }

// static ConverterT Bf16_to_Fp8E5M2FNUZ(amdgpu::ISAFamily isaFamily) {
//   return isaFamily == amdgpu::ISAFamily::CDNA4 ? Bf16_to_Fp8E5M2FNUZ_SW
//                                             : Bf16_to_Fp8E5M2FNUZ_HW;
// }

// static Value Fp8E4M3FNUZ_to_Fp16_oneValue(Location loc,
//                                           ConversionPatternRewriter &rewriter,
//                                           Value v) {
//   auto b = TritonLLVMOpBuilder(loc, rewriter);
//   auto fp8x2VecTy = vec_ty(i8_ty, 2);
//   Value a = b.undef(fp8x2VecTy);
//   a = b.insert_element(fp8x2VecTy, a, b.i8_val(0), b.i32_val(0));
//   a = b.insert_element(fp8x2VecTy, a, v, b.i32_val(1));
//   a = b.bitcast(a, i16_ty);

//   // Get sign and absolute value
//   Value sign = b.and_(a, b.i16_val(0x8000));
//   a = b.and_(a, b.i16_val(0x7FFF));

//   // Right shift 1 bit to adjust the positions of exponent and mantissa
//   a = b.lshr(a, b.i16_val(1));

//   // Adjust exponent, (15 - 8) << 10 === 0x1C00
//   a = b.add(a, b.i16_val(0x1C00));

//   Value v8 = b.bitcast(v, i8_ty);
//   Value vAbs = b.and_(v8, b.i8_val(0x7F));
//   // Check NaN (1.0000.000 in E4M3FNUZ)
//   // Pick an arbitrary number which represents NaN in fp16 (exp=11111 and mant
//   // != 0)
//   a = b.select(b.icmp_eq(v8, b.i8_val(0x80)), b.i16_val(0x7E00), a);

//   // Check denorms and zero
//   // Here we use a LUT to map S.0000.000 ~ S.0000.111 to its corresponding fp16
//   // value
//   // Minimum subnormal value in E4M3FNUZ is 2^-10
//   constexpr size_t lutSize = 8;
//   static constexpr int denormsAndZeroLut[lutSize] = {0x0000,  // 0 * 2^-10
//                                                      0x1400,  // 1 * 2^-10
//                                                      0x1800,  // 2 * 2^-10
//                                                      0x1a00,  // 3 * 2^-10
//                                                      0x1c00,  // 4 * 2^-10
//                                                      0x1d00,  // 5 * 2^-10
//                                                      0x1e00,  // 6 * 2^-10
//                                                      0x1f00}; // 7 * 2^-10

//   for (int i = 0; i < lutSize; i++) {
//     a = b.select(b.icmp_eq(vAbs, b.i8_val(i)), b.i16_val(denormsAndZeroLut[i]),
//                  a);
//   }

//   // Set sign
//   a = b.or_(a, sign);
//   a = b.bitcast(a, f16_ty);

//   return a;
// }

// static SmallVector<Value>
// Fp8E4M3FNUZ_to_Fp16_SW(Location loc, ConversionPatternRewriter &rewriter,
//                        const SmallVector<Value> &v) {
// assert(v.size() == 4);
//   SmallVector<Value> result(4);
//   for (size_t i = 0; i < 4; i++)
//   result[i] = Fp8E4M3FNUZ_to_Fp16_oneValue(loc, rewriter, v[i]);
//   return result;
// }

// static SmallVector<Value>
// Fp8E4M3FNUZ_to_Fp16_HW(Location loc, ConversionPatternRewriter &rewriter,
//                        const SmallVector<Value> &v) {
//   assert(v.size() == 4);
//   // Convert fp8 to fp32
//   SmallVector<Value> ret =
//       cvtPkF8ToFp32<ROCDL::CvtPkF32Fp8Op>(loc, rewriter, v);

//   // Convert fp32 to fp16
//   for (size_t i = 0; i < 4; i++)
//     ret[i] = LLVM::AMD::cvtFp32ToFp16RTNE_oneValue(loc, rewriter, ret[i]);

//   return ret;
// }

// static ConverterT Fp8E4M3FNUZ_to_Fp16(amdgpu::ISAFamily isaFamily) {
//   return isaFamily == amdgpu::ISAFamily::CDNA3 ? Fp8E4M3FNUZ_to_Fp16_HW
//                                             : Fp8E4M3FNUZ_to_Fp16_SW;
// }


// static SmallVector<Value>
// Fp16_to_Fp8E4M3FNUZ_SW(Location loc, ConversionPatternRewriter &rewriter,
//                        const SmallVector<Value> &v) {
//   assert(v.size() == 2);
//   SmallVector<Value> result(2);
//   result[0] = downcastToFp8_RTNE_oneValue<Float16Type, Float8E4M3FNUZType>(
//       loc, rewriter, v[0]);
//   result[1] = downcastToFp8_RTNE_oneValue<Float16Type, Float8E4M3FNUZType>(
//       loc, rewriter, v[1]);
//   return result;
// }

// static SmallVector<Value>
// Fp16_to_Fp8E4M3FNUZ_HW(Location loc, ConversionPatternRewriter &rewriter,
//                        const SmallVector<Value> &v) {
//   assert(v.size() == 4);
//   SmallVector<Value> f32Vec(4);
//   for (size_t i = 0; i < 4; i++)
//     f32Vec[i] = cvtFp16ToFp32(loc, rewriter, v[i]);

//   // Convert fp32 to fp8
//   return cvtPkFp32ToF8<ROCDL::CvtPkFp8F32Op>(loc, rewriter, f32Vec);
// }

// static ConverterT Fp16_to_Fp8E4M3FNUZ(amdgpu::ISAFamily isaFamily) {
//   return isaFamily == amdgpu::ISAFamily::CDNA3 ? Fp16_to_Fp8E4M3FNUZ_HW
//                                             : Fp16_to_Fp8E4M3FNUZ_SW;
// }

//===----------------------------------------------------------------------===//
// Data type conversion patterns
//===----------------------------------------------------------------------===//

template <typename SourceOp, typename DestOp>
struct ElementwiseOpConversion
    : public ElementwiseOpConversionBase<
          SourceOp, ElementwiseOpConversion<SourceOp, DestOp>> {
  using Base =
      ElementwiseOpConversionBase<SourceOp,
                                  ElementwiseOpConversion<SourceOp, DestOp>>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;

  // An interface to support variant DestOp builder.
  SmallVector<DestOp> createDestOps(SourceOp op, OpAdaptor adaptor,
                                    ConversionPatternRewriter &rewriter,
                                    Type elemTy, MultipleOperandsRange operands,
                                    Location loc) const {
    return {DestOp::create(rewriter, loc, elemTy, operands[0],
                           adaptor.getAttributes().getValue())};
  }
};

template <typename SourceOp, typename Derived>
struct ElementwiseOpConversionWithTargetInfoBase
    : public ElementwiseOpConversionBase<SourceOp, Derived> {
  using Base = ElementwiseOpConversionBase<SourceOp, Derived>;

  ElementwiseOpConversionWithTargetInfoBase(
      LLVMTypeConverter &typeConverter,
      ModuleAxisInfoAnalysis &axisAnalysisPass, amdgpu::ISAFamily isaFamily,
      llvm::AMDGPU::GPUKind gpuKind,
      PatternBenefit benefit = patternBenefitDefault)
      : Base(typeConverter, axisAnalysisPass, benefit), isaFamily(isaFamily),
        gpuKind(gpuKind) {
    features = AMD::HCUISAFeature::NONE;
    switch (gpuKind) {
    case llvm::AMDGPU::GPUKind::GK_GFX938:
      features = AMD::deduceHCUISAFeature("gfx938");
      break;
    case llvm::AMDGPU::GPUKind::GK_GFX92A:
      features = AMD::deduceHCUISAFeature("gfx92a");
      break;
    case llvm::AMDGPU::GPUKind::GK_GFX946:
    case llvm::AMDGPU::GPUKind::GK_GFX948:
      features = AMD::deduceHCUISAFeature("gfx946");
      break;
    default:
      break;
    }
    capBF16F32 = gpuKind == llvm::AMDGPU::GPUKind::GK_GFX938 ||
                 gpuKind == llvm::AMDGPU::GPUKind::GK_GFX92A ||
                 gpuKind == llvm::AMDGPU::GPUKind::GK_GFX946 ||
                 gpuKind == llvm::AMDGPU::GPUKind::GK_GFX948;
  }

  // Packed F32 arithmetic on supported HCU targets.
  bool supportsPkF32() const {
    return llvm::is_contained(
        {llvm::AMDGPU::GPUKind::GK_GFX936, llvm::AMDGPU::GPUKind::GK_GFX938,
         llvm::AMDGPU::GPUKind::GK_GFX92A, llvm::AMDGPU::GPUKind::GK_GFX946,
         llvm::AMDGPU::GPUKind::GK_GFX948},
        gpuKind);
  }

  // Packed BF16 arithmetic on supported HCU targets.
  bool supportsPkBF16() const {
    return llvm::is_contained({llvm::AMDGPU::GPUKind::GK_GFX938,
                               llvm::AMDGPU::GPUKind::GK_GFX946,
                               llvm::AMDGPU::GPUKind::GK_GFX948},
                              gpuKind);
  }

  // Packed BF16 minimum/maximum also supports gfx936.
  bool supportsPkBF16MinMax() const {
    return supportsPkBF16() || gpuKind == llvm::AMDGPU::GPUKind::GK_GFX936;
  }

  bool canUsePackedElementwise(Type elemTy, size_t numOperands) const {
    return numOperands >= 2 &&
           ((elemTy.isF32() && supportsPkF32()) || elemTy.isF16() ||
            (elemTy.isBF16() && supportsPkBF16()));
  }

protected:
  amdgpu::ISAFamily isaFamily;
  llvm::AMDGPU::GPUKind gpuKind;

  // gfx946 uses scale-pk conversions; gfx938 retains the non-scale pk path.
  AMD::HCUISAFeature features;
  bool capBF16F32;
};

// Attempts to use vectorized conversions via inline PTX when possible.
struct FpToFpOpConversion
    : public ElementwiseOpConversionWithTargetInfoBase<triton::FpToFpOp,
                                                       FpToFpOpConversion> {
  using Base = ElementwiseOpConversionWithTargetInfoBase<triton::FpToFpOp,
                                                         FpToFpOpConversion>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;

  static Value convertFp16ToFp32(Location loc,
                                 ConversionPatternRewriter &rewriter,
                                 const Value &v) {
    return cvtFp16ToFp32(loc, rewriter, v);
  }

  mlir::FailureOr<ConverterT>
  getConversionFunc(Type srcTy, Type dstTy,
                    std::optional<RoundingMode> roundingMode) const {
    auto F8E4M3B15TyID = TypeID::get<Float8E4M3B11FNUZType>();
    auto F8E4M3FNUZTyID = TypeID::get<Float8E4M3FNUZType>();
    auto F8E5M2FNUZTyID = TypeID::get<Float8E5M2FNUZType>();
    auto F8E5M2TyID = TypeID::get<Float8E5M2Type>();
    auto F8E4M3FNTyID = TypeID::get<Float8E4M3FNType>();
    auto F16TyID = TypeID::get<Float16Type>();
    auto BF16TyID = TypeID::get<BFloat16Type>();
    auto F32TyID = TypeID::get<Float32Type>();
    auto F64TyID = TypeID::get<Float64Type>();

    auto undefRounding = static_cast<RoundingMode>(-1);

    // Not static: converters depend on per-instance HCU ISA features and
    // isaFamily. A static map would freeze the first call's features and also
    // force-evaluate every factory up front.
    DenseMap<std::tuple<TypeID, TypeID, RoundingMode>, ConverterT> srcMap = {
            // F8 -> F16
            // {{F8E4M3FNUZTyID, F16TyID, undefRounding},
            //  Fp8E4M3FNUZ_to_Fp16(isaFamily)},
            {{F8E4M3FNTyID, F16TyID, undefRounding},
             Fp8E4M3FN_to_Fp16(features)},
            // {{F8E5M2FNUZTyID, F16TyID, undefRounding},
            //  Fp8E5M2FNUZ_to_Fp16(isaFamily)},
            {{F8E5M2TyID, F16TyID, undefRounding}, Fp8E5M2_to_Fp16(features)},
            // F16 -> F8
            {{F16TyID, F8E4M3FNTyID, RoundingMode::RTNE},
             Fp16_to_Fp8E4M3FN_RTNE(features)},
            // {{F16TyID, F8E5M2FNUZTyID, RoundingMode::RTNE},
            //  Fp16_to_Fp8E5M2FNUZ(isaFamily)},
            // {{F16TyID, F8E4M3FNUZTyID, RoundingMode::RTNE},
            //  Fp16_to_Fp8E4M3FNUZ(isaFamily)},
            {{F16TyID, F8E5M2TyID, RoundingMode::RTNE},
             Fp16_to_Fp8E5M2_RTNE(features)},
            {{F16TyID, F8E5M2TyID, RoundingMode::RTZ}, Fp16_to_Fp8E5M2_RTZ},
            // F8 -> BF16
            {{F8E5M2TyID, BF16TyID, undefRounding},
             Fp8E5M2_to_Bf16(features)},
            // {{F8E5M2FNUZTyID, BF16TyID, undefRounding}, Fp8E5M2FNUZ_to_Bf16},
            {{F8E4M3FNTyID, BF16TyID, undefRounding},
             Fp8E4M3FN_to_Bf16(features)},
            // {{F8E4M3FNUZTyID, BF16TyID, undefRounding},
            //  Fp8E4M3FNUZ_to_Bf16(isaFamily)},
            // BF16 -> F8
            {{BF16TyID, F8E5M2TyID, RoundingMode::RTNE},
             Bf16_to_Fp8E5M2(features)},
            {{BF16TyID, F8E4M3FNTyID, RoundingMode::RTNE},
             Bf16_to_Fp8E4M3FN(features)},
            // {{BF16TyID, F8E5M2FNUZTyID, RoundingMode::RTNE},
            //  Bf16_to_Fp8E5M2FNUZ},
            // {{BF16TyID, F8E4M3FNUZTyID, RoundingMode::RTNE},
            //  Bf16_to_Fp8E4M3FNUZ},
            // F32 <-> F8
            // {{F32TyID, F8E4M3FNUZTyID, RoundingMode::RTNE},
            //  Fp32_to_Fp8E4M3FNUZ},
            // {{F32TyID, F8E5M2FNUZTyID, RoundingMode::RTNE},
            //  Fp32_to_Fp8E5M2FNUZ},
            {{F32TyID, F8E4M3FNTyID, RoundingMode::RTNE},
             Fp32_to_Fp8E4M3FN_RTNE(features)},
            {{F32TyID, F8E5M2TyID, RoundingMode::RTNE},
             Fp32_to_Fp8E5M2_RTNE(features)},
            {{F32TyID, F8E5M2TyID, RoundingMode::RTZ}, Fp32_to_Fp8E5M2_RTZ},
            // {{F8E4M3FNUZTyID, F32TyID, undefRounding}, Fp8E4M3FNUZ_to_Fp32},
            // {{F8E5M2FNUZTyID, F32TyID, undefRounding}, Fp8E5M2FNUZ_to_Fp32},
            {{F8E4M3FNTyID, F32TyID, undefRounding},
             Fp8E4M3FN_to_Fp32(features)},
            // Triton tags the fp8->f32 upcast with RTNE (e.g. promoting an fp8
            // dot result before `o * scale`), while the entry above is keyed
            // rounding-agnostic. The upcast is exact, so the same converter
            // serves both keys; without the explicit RTNE entry the lookup
            // misses and legalization fails with "Unsupported conversion from
            // 'f8E4M3FN' to 'f32' with rounding mode rtne".
            {{F8E4M3FNTyID, F32TyID, RoundingMode::RTNE},
             Fp8E4M3FN_to_Fp32(features)},
            {{F8E5M2TyID, F32TyID, undefRounding},
             Fp8E5M2_to_Fp32(features)},
            {{F8E5M2TyID, F32TyID, RoundingMode::RTNE},
             Fp8E5M2_to_Fp32(features)},
            // F32 -> F16 with RTZ
            {{F32TyID, F16TyID, RoundingMode::RTZ}, convertFp32ToFp16RTZ},
        };
    std::tuple<TypeID, TypeID, RoundingMode> key = {
        srcTy.getTypeID(), dstTy.getTypeID(),
        roundingMode.value_or(undefRounding)};
    if (srcMap.count(key) == 0) {
      return failure();
    }
    return srcMap.lookup(key);
  }

  SmallVector<Value> createDestOps(triton::FpToFpOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    auto srcElementType = getElementTypeOrSelf(op.getSrc());
    auto dstElementType = getElementTypeOrSelf(op.getResult());

    auto roundingMode = op.getRounding();
    if (srcElementType.isF32() &&
        (dstElementType.isF16() || dstElementType.isBF16()) &&
        roundingMode == RoundingMode::RTNE &&
        supportsPackedFp32Downcast(gpuKind) && operands.size() >= 2)
      return convertFp32PairToPacked(loc, rewriter, dstElementType,
                                    operands[0][0], operands[1][0]);
    if (srcElementType.isF32() && dstElementType.isF16()) {
      assert(roundingMode.has_value() &&
             "rounding mode must be specified for fp32->fp16 conversion");
      SmallVector<Value> outVals;
      outVals.reserve(operands[0].size());
      for (Value v : operands[0]) {
        outVals.push_back(
            cvtFp32ToFp16(loc, rewriter, v, roundingMode.value()));
      }
      return outVals;
    }

    if (srcElementType.isF32() && dstElementType.isBF16()) {
      assert(roundingMode.has_value() &&
             "rounding mode must be specified for fp32->bf16 conversion");
      if (!capBF16F32 && roundingMode == RoundingMode::RTNE &&
          operands.size() >= 2)
        return convertFp32ToBf16PairRTNE(loc, rewriter, operands[0][0],
                                         operands[1][0]);
      SmallVector<Value> outVals;
      outVals.reserve(operands[0].size());
      for (Value v : operands[0]) {
        outVals.push_back(convertFp32ToBf16(loc, rewriter, v,
                                            roundingMode.value(),
                                            capBF16F32));
      }
      return outVals;
    }

    // Official 3.9 emits a direct fp16<->bf16 tt.fp_to_fp (RTNE). HCU has no
    // native conversion; match AMD by going through fp32.
    if ((srcElementType.isF16() && dstElementType.isBF16()) ||
        (srcElementType.isBF16() && dstElementType.isF16())) {
      auto rounding = roundingMode.value_or(RoundingMode::RTNE);
      SmallVector<Value> outVals;
      outVals.reserve(operands[0].size());
      for (Value v : operands[0]) {
        Value f32 = srcElementType.isBF16()
                        ? convertBf16ToFp32(loc, rewriter, v, capBF16F32)
                        : convertFp16ToFp32(loc, rewriter, v);
        outVals.push_back(dstElementType.isBF16()
                              ? convertFp32ToBf16(loc, rewriter, f32, rounding,
                                                  capBF16F32)
                              : cvtFp32ToFp16(loc, rewriter, f32, rounding));
      }
      return outVals;
    }

    // numElements = 4 for conversions:
    // ocp bf8->bf16, or
    // ocp bf8->fp32/fp16 on non-CDNA4, or
    // === ocp bf8 -> fp16 and non-scalePkCvt,  bf8 ->fp32 and neither f32 HW, or
    // fp32/bf16/fp16->ocp bf8 on non-CDNA4
    // === fp32->ocp bf8 without f32 HW, bf16|fp16->ocp bf8 and without scalePkCvt, or
    // fp32/bf16/fp16->ocp bf8 (RTZ) on CDNA4
    size_t numElements = 2;
    const bool hasCvtScalePk =
        features & AMD::HCUISAFeature::CVT_SCALE_PK;
    const bool hasFp8F32HW =
        features & (AMD::HCUISAFeature::CVT_FP8F32 |
                    AMD::HCUISAFeature::CVT_SCALE_PK);
    if (hasCvtScalePk &&
        (dstElementType.isF32() || dstElementType.isF16() ||
         dstElementType.isBF16()) &&
        llvm::isa<Float8E4M3FNType, Float8E5M2Type>(srcElementType)) {
      numElements = 4;
    }
    if ((llvm::isa<Float8E5M2Type>(srcElementType) && llvm::isa<BFloat16Type>(dstElementType)) ||
        (llvm::isa<Float8E5M2Type>(srcElementType) && llvm::isa<Float16Type>(dstElementType) && !hasCvtScalePk) ||
        (llvm::isa<Float8E5M2Type>(srcElementType) && llvm::isa<Float32Type>(dstElementType) && !hasFp8F32HW)  ||
        (llvm::isa<Float8E5M2Type>(dstElementType) && llvm::isa<Float32Type>(srcElementType) && !hasFp8F32HW)  ||
        (llvm::isa<Float8E5M2Type>(dstElementType) &&
         llvm::isa<Float16Type, BFloat16Type>(srcElementType) && !hasCvtScalePk) ||
        (llvm::isa<Float8E5M2Type>(dstElementType) && roundingMode != RoundingMode::RTNE &&
         hasFp8F32HW)) {
      numElements = 4;
    }

    // gfx946 CVT_SCALE_PK writes one 16-bit half at a time and preserves the
    // other half through its tied `old` operand. Group f32 downcasts by four
    // so the second conversion can consume the first conversion's result.
    if (hasCvtScalePk && srcElementType.isF32() &&
        llvm::isa<Float8E4M3FNType, Float8E5M2Type>(dstElementType) &&
        roundingMode == RoundingMode::RTNE) {
      numElements = 4;
    }

    // f32->fp8/bf8, if not nanoo fp8/bf8 on CDNA3 or ocp fp8/bf8 with HCU HW,
    // is done in two steps: f32->fp16 with rtne and fp16->fp8/bf8 with rtne
    bool useFP16IntermediateSrc =
        srcElementType.isF32() &&
        !(hasFp8F32HW &&
          (llvm::isa<Float8E4M3FNType, Float8E5M2Type>(dstElementType)) &&
          roundingMode == RoundingMode::RTNE) &&
        !(false/* isaFamily == amdgpu::ISAFamily::CDNA3 */ &&
          (llvm::isa<Float8E4M3FNUZType, Float8E5M2FNUZType>(dstElementType)))  &&
        !(isaFamily != amdgpu::ISAFamily::CDNA4 &&
          (llvm::isa<Float8E5M2Type, Float8E4M3FNType>(dstElementType)));

    // fp8/bf8->f32, if not nanoo fp8/bf8 on CDNA3 or ocp fp8/bf8 on HCU with
    // CVT_FP8F32 / CVT_SCALE_PK, is done in two steps: fp8/bf8->fp16 and fp16->fp32
    bool isDstFP32 = dstElementType.isF32();
    bool useFP16IntermediateDst =
        (isDstFP32 &&
         !(hasFp8F32HW &&
           (llvm::isa<Float8E4M3FNType, Float8E5M2Type>(srcElementType))) &&
         !(false/* isaFamily == amdgpu::ISAFamily::CDNA3 */ &&
           (llvm::isa<Float8E4M3FNUZType, Float8E5M2FNUZType>(
               srcElementType))));

    Type srcType = useFP16IntermediateSrc ? f16_ty : srcElementType;
    Type dstType = useFP16IntermediateDst ? f16_ty : dstElementType;

    // HCU Extension: without CVT_SCALE_PK, fp16|bf16 -> fp8|bf8 goes through
    // f32 (HW pk or SW). With CVT_SCALE_PK (gfx946), use direct scale_pk HW.
    bool hcuUseF32IntermediateSrc =
        (features & AMD::HCUISAFeature::CVT_FP8F32) && !hasCvtScalePk &&
        llvm::isa<Float16Type, BFloat16Type>(srcElementType) &&
        llvm::isa<Float8E4M3FNType, Float8E5M2Type>(dstElementType) &&
        roundingMode == RoundingMode::RTNE;
    if (hcuUseF32IntermediateSrc) {
      numElements = 2;
      srcType = f32_ty;
      dstType = dstElementType;
    }

    SmallVector<Value> inVals;
    inVals.reserve(std::min(numElements, operands.size()));
    for (unsigned i = 0; i < std::min(numElements, operands.size()); i++) {
      inVals.push_back(operands[i][0]);
    }
    bool isSrcFP16 = srcElementType.isF16();
    bool isSrcBF16 = srcElementType.isBF16();

    if ((isSrcFP16 || isSrcBF16) && isDstFP32) {
      SmallVector<Value> outVals;
      for (Value &v : inVals) {
        if (isSrcFP16)
          outVals.push_back(convertFp16ToFp32(loc, rewriter, v));
        else
          outVals.push_back(convertBf16ToFp32(loc, rewriter, v,
                                              capBF16F32));
      }
      return outVals;
    }
    if (useFP16IntermediateSrc)
      for (Value &v : inVals)
        v = cvtFp32ToFp16(loc, rewriter, v,
                          roundingMode.value_or(RoundingMode::RTNE));
    if (hcuUseF32IntermediateSrc)
      for (Value &v : inVals)
        v = isSrcBF16 ? convertBf16ToFp32(loc, rewriter, v, capBF16F32)
                      : convertFp16ToFp32(loc, rewriter, v);

    if (dstType.isFloat() && (dstType.getIntOrFloatBitWidth() == 8)) {
      auto func = op->getParentOfType<LLVM::LLVMFuncOp>();
      if (func) {
        using attrType = triton::amdgpu::SetFP8ClampingAttr;
        auto attrName = attrType::getMnemonic();
        if (!func->hasAttrOfType<attrType>(attrName))
          func->setAttr(attrName, attrType::get(op->getContext()));
      }
    }

    TritonLLVMOpBuilder b(loc, rewriter);
    inVals.resize(numElements, b.undef(typeConverter->convertType(srcType)));
    SmallVector<Value> outVals;
    if (srcType != dstType) {
      auto getCvtFunc = getConversionFunc(srcType, dstType, roundingMode);
      if (failed(getCvtFunc)) {
        std::string rmError;
        if (roundingMode.has_value())
          rmError = std::string(" with rounding mode ") +
                    stringifyRoundingMode(roundingMode.value()).str();
        op->emitError("Unsupported conversion from ")
            << srcType << " to " << dstType << rmError;
        return outVals;
      } else {
        auto cvtFunc = getCvtFunc.value();
        outVals = cvtFunc(loc, rewriter, inVals);
      }
    } else {
      outVals = inVals;
    }

    assert(outVals.size() == inVals.size());
    outVals.resize(std::min(numElements, operands.size()));
    if (useFP16IntermediateDst)
      for (Value &v : outVals)
        v = convertFp16ToFp32(loc, rewriter, v);
    // Pack values
    return outVals;
  }
};

// HCU code end
// ---------------------------------------------------------------------------

// Pair adjacent per-thread elements, exposing packed ALU to instruction
// selection. BF16 and F16 use one 32-bit register; F32 uses a 64-bit register
// pair.
template <typename OP>
static SmallVector<Value> EmitPackedDualFloatElementwiseOp(
    Location loc, ConversionPatternRewriter &rewriter,
    MultipleOperandsRange operands, Type elemTy, bool negateRhs = false) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Type pairTy = vec_ty(elemTy, 2);
  Value va = b.undef(pairTy);
  va = b.insert_element(pairTy, va, operands[0][0], b.i32_val(0));
  va = b.insert_element(pairTy, va, operands[1][0], b.i32_val(1));
  Value vc = b.undef(pairTy);
  vc = b.insert_element(pairTy, vc, operands[0][1], b.i32_val(0));
  vc = b.insert_element(pairTy, vc, operands[1][1], b.i32_val(1));
  if (negateRhs)
    vc = LLVM::FNegOp::create(rewriter, loc, pairTy, vc);
  Value res = OP::create(rewriter, loc, pairTy, va, vc);
  return {b.extract_element(elemTy, res, b.i32_val(0)),
          b.extract_element(elemTy, res, b.i32_val(1))};
}

template <typename OP>
Value EmitDualBF16ElementwiseOp(Location loc,
                                ConversionPatternRewriter &rewriter,
                                MultipleOperandsRange operands,
                                bool capBF16F32) {
  auto v0 = convertBf16ToFp32(loc, rewriter, operands[0][0], capBF16F32);
  auto v1 = convertBf16ToFp32(loc, rewriter, operands[0][1], capBF16F32);
  auto result = OP::create(rewriter, loc, f32_ty, v0, v1);
  return convertFp32ToBf16(loc, rewriter, result, RoundingMode::RTNE,
                           capBF16F32);
}

struct FDivOpConversion
    : ElementwiseOpConversionWithTargetInfoBase<arith::DivFOp,
                                                FDivOpConversion> {
  using Base = ElementwiseOpConversionWithTargetInfoBase<arith::DivFOp,
                                                         FDivOpConversion>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(arith::DivFOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {

    return {LLVM::FDivOp::create(rewriter, loc, elemTy, operands[0][0],
                                 operands[0][1])};
  }
};

struct FMulOpConversion
    : ElementwiseOpConversionWithTargetInfoBase<arith::MulFOp,
                                                FMulOpConversion> {
  using Base = ElementwiseOpConversionWithTargetInfoBase<arith::MulFOp,
                                                         FMulOpConversion>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(arith::MulFOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    auto lhsElemTy = getElementTypeOrSelf(op.getLhs());
    auto rhsElemTy = getElementTypeOrSelf(op.getRhs());
    const bool isBf16Op = lhsElemTy.isBF16() && rhsElemTy.isBF16();
    if (isBf16Op && !(supportsPkBF16() && operands.size() >= 2)) {
      return {EmitDualBF16ElementwiseOp<LLVM::FMulOp>(loc, rewriter, operands,
                                                      capBF16F32)};
    }
    if (canUsePackedElementwise(elemTy, operands.size())) {
      return EmitPackedDualFloatElementwiseOp<LLVM::FMulOp>(loc, rewriter,
                                                            operands, elemTy);
    }
    return {LLVM::FMulOp::create(rewriter, loc, elemTy, operands[0][0],
                                 operands[0][1])};
  }
};

struct FAddOpConversion
    : ElementwiseOpConversionWithTargetInfoBase<arith::AddFOp,
                                                FAddOpConversion> {
  using Base = ElementwiseOpConversionWithTargetInfoBase<arith::AddFOp,
                                                         FAddOpConversion>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(arith::AddFOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    auto lhsElemTy = getElementTypeOrSelf(op.getLhs());
    auto rhsElemTy = getElementTypeOrSelf(op.getRhs());
    const bool isBf16Op = lhsElemTy.isBF16() && rhsElemTy.isBF16();
    if (isBf16Op && !(supportsPkBF16() && operands.size() >= 2)) {
      return {EmitDualBF16ElementwiseOp<LLVM::FAddOp>(loc, rewriter, operands,
                                                      capBF16F32)};
    }
    if (canUsePackedElementwise(elemTy, operands.size())) {
      return EmitPackedDualFloatElementwiseOp<LLVM::FAddOp>(loc, rewriter,
                                                            operands, elemTy);
    }
    return {LLVM::FAddOp::create(rewriter, loc, elemTy, operands[0][0],
                                 operands[0][1])};
  }
};

struct FSubOpConversion
    : ElementwiseOpConversionWithTargetInfoBase<arith::SubFOp,
                                                FSubOpConversion> {
  using Base = ElementwiseOpConversionWithTargetInfoBase<arith::SubFOp,
                                                         FSubOpConversion>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(arith::SubFOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    auto lhsElemTy = getElementTypeOrSelf(op.getLhs());
    auto rhsElemTy = getElementTypeOrSelf(op.getRhs());
    const bool isBf16Op = lhsElemTy.isBF16() && rhsElemTy.isBF16();
    if (isBf16Op && !(supportsPkBF16() && operands.size() >= 2)) {
      return {EmitDualBF16ElementwiseOp<LLVM::FSubOp>(loc, rewriter, operands,
                                                      capBF16F32)};
    }
    if (isBf16Op) {
      // gfx938/gfx946 have packed BF16 add but no packed BF16 sub opcode.
      // Negating the packed RHS preserves exact a - b behavior.
      return EmitPackedDualFloatElementwiseOp<LLVM::FAddOp>(
          loc, rewriter, operands, elemTy, /*negateRhs=*/true);
    }
    if (canUsePackedElementwise(elemTy, operands.size())) {
      return EmitPackedDualFloatElementwiseOp<LLVM::FSubOp>(loc, rewriter,
                                                            operands, elemTy);
    }
    return {LLVM::FSubOp::create(rewriter, loc, elemTy, operands[0][0],
                                 operands[0][1])};
  }
};

// Destination LLVM op for the packed/scalar min/max conversions.
template <typename OpTy> struct MinMaxDestOp;
template <> struct MinMaxDestOp<arith::MinimumFOp> {
  using Type = LLVM::MinimumOp;
};
template <> struct MinMaxDestOp<arith::MaximumFOp> {
  using Type = LLVM::MaximumOp;
};
template <> struct MinMaxDestOp<arith::MinNumFOp> {
  using Type = LLVM::MinNumOp;
};
template <> struct MinMaxDestOp<arith::MaxNumFOp> {
  using Type = LLVM::MaxNumOp;
};

template <typename OpTy>
struct MinMaxOpConversion
    : ElementwiseOpConversionWithTargetInfoBase<OpTy,
                                                MinMaxOpConversion<OpTy>> {
  using Base =
      ElementwiseOpConversionWithTargetInfoBase<OpTy, MinMaxOpConversion<OpTy>>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;

  using DestOp = typename MinMaxDestOp<OpTy>::Type;

  bool canUsePackedMinMax(Type elemTy, size_t numOperands) const {
    return numOperands >= 2 &&
           ((elemTy.isF32() && this->supportsPkF32()) || elemTy.isF16() ||
            (elemTy.isBF16() && this->supportsPkBF16MinMax()));
  }

  SmallVector<Value> createDestOps(OpTy op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    // Pair adjacent per-thread elements and let instruction selection pick the
    // packed op (v_pk_min/max_*). The destination op preserves the NaN
    // semantics: fminimum/fmaximum propagate NaN, fminnum/fmaxnum do not.
    if (canUsePackedMinMax(elemTy, operands.size())) {
      return EmitPackedDualFloatElementwiseOp<DestOp>(loc, rewriter, operands,
                                                      elemTy);
    }
    return {
        DestOp::create(rewriter, loc, elemTy, operands[0][0], operands[0][1])};
  }
};

struct FmaOpConversion
    : ElementwiseOpConversionWithTargetInfoBase<math::FmaOp, FmaOpConversion> {
  using Base =
      ElementwiseOpConversionWithTargetInfoBase<math::FmaOp, FmaOpConversion>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(math::FmaOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    auto aTy = getElementTypeOrSelf(op.getA());
    auto bTy = getElementTypeOrSelf(op.getB());
    auto cTy = getElementTypeOrSelf(op.getC());
    if (aTy == bTy && aTy == cTy &&
        canUsePackedElementwise(aTy, operands.size())) {
      // Select packed FMA while preserving a single rounding per lane.
      auto b = TritonLLVMOpBuilder(loc, rewriter);
      Type pairTy = vec_ty(elemTy, 2);
      auto pack2 = [&](int opIdx) {
        Value v = b.undef(pairTy);
        v = b.insert_element(pairTy, v, operands[0][opIdx], b.i32_val(0));
        v = b.insert_element(pairTy, v, operands[1][opIdx], b.i32_val(1));
        return v;
      };
      Value res = LLVM::FMAOp::create(rewriter, loc, pairTy, pack2(0), pack2(1),
                                      pack2(2));
      return {b.extract_element(elemTy, res, b.i32_val(0)),
              b.extract_element(elemTy, res, b.i32_val(1))};
    }
    return {};
  }
};

static SmallVector<Value> S8_to_Bf16(Location loc,
                                     ConversionPatternRewriter &rewriter,
                                     const SmallVector<Value> &v) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  SmallVector<Value> inValues = {v[0], v[1], v[2], v[3]};
  SmallVector<Value> outValues = {};
  for (Value inVal : inValues) {
    Value bf16Val = LLVM::SIToFPOp::create(rewriter, loc, bf16_ty, inVal);
    outValues.push_back(bf16Val);
  }
  return outValues;
}

struct SIToFPOpConversion
    : ElementwiseOpConversionWithTargetInfoBase<arith::SIToFPOp,
                                                SIToFPOpConversion> {
  using Base =
      ElementwiseOpConversionWithTargetInfoBase<arith::SIToFPOp,
                                                SIToFPOpConversion>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(arith::SIToFPOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    Type inElemTy = getElementTypeOrSelf(op.getIn());
    Type outElemTy = getElementTypeOrSelf(op.getOut());
    if (outElemTy.isBF16() && inElemTy.isInteger(8) && operands.size() >= 4) {
      SmallVector<Value> inVals = {operands[0][0], operands[1][0],
                                   operands[2][0], operands[3][0]};
      auto outVals = S8_to_Bf16(loc, rewriter, inVals);
      assert(outVals.size() == 4);
      return outVals;
    } else if (outElemTy.isBF16()) {
      auto value =
          LLVM::SIToFPOp::create(rewriter, loc, f32_ty, operands[0][0]);
      return {convertFp32ToBf16(loc, rewriter, value, RoundingMode::RTNE,
                                capBF16F32)};
    } else {
      return {LLVM::SIToFPOp::create(rewriter, loc, elemTy, operands[0][0])};
    }
  }
};

struct FPToSIOpConversion
    : ElementwiseOpConversionWithTargetInfoBase<arith::FPToSIOp,
                                                FPToSIOpConversion> {
  using Base =
      ElementwiseOpConversionWithTargetInfoBase<arith::FPToSIOp,
                                                FPToSIOpConversion>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(arith::FPToSIOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    auto inElemTy = getElementTypeOrSelf(op.getIn());
    if (inElemTy.isBF16()) {
      auto value = convertBf16ToFp32(loc, rewriter, operands[0][0],
                                     capBF16F32);
      return {LLVM::FPToSIOp::create(rewriter, loc, elemTy, value)};
    } else {
      return {LLVM::FPToSIOp::create(rewriter, loc, elemTy, operands[0][0])};
    }
  }
};

struct ExtFOpConversion
    : ElementwiseOpConversionWithTargetInfoBase<arith::ExtFOp,
                                                ExtFOpConversion> {
  using Base =
      ElementwiseOpConversionWithTargetInfoBase<arith::ExtFOp,
                                                ExtFOpConversion>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(arith::ExtFOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    auto inElemTy = getElementTypeOrSelf(op.getIn());
    if (inElemTy.isBF16()) {
      auto outElemTy = getElementTypeOrSelf(op.getOut());
      assert(outElemTy.isF32() && "unsupported conversion");
      return {convertBf16ToFp32(loc, rewriter, operands[0][0], capBF16F32)};
    } else {
      return {LLVM::FPExtOp::create(rewriter, loc, elemTy, operands[0][0])};
    }
  }
};

struct TruncFOpConversion
    : ElementwiseOpConversionWithTargetInfoBase<arith::TruncFOp,
                                                TruncFOpConversion> {
  using Base =
      ElementwiseOpConversionWithTargetInfoBase<arith::TruncFOp,
                                                TruncFOpConversion>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(arith::TruncFOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    auto outElemTy = getElementTypeOrSelf(op.getOut());
    if (getElementTypeOrSelf(op.getIn()).isF32() &&
        (outElemTy.isF16() || outElemTy.isBF16()) &&
        supportsPackedFp32Downcast(gpuKind) && operands.size() >= 2)
      return convertFp32PairToPacked(loc, rewriter, outElemTy, operands[0][0],
                                    operands[1][0]);
  #if 0 // TODO: AMD code, need full check
    auto inElemTy = getElementTypeOrSelf(op.getIn());
    if (inElemTy.isF32() && (outElemTy.isBF16() || outElemTy.isF16())) {
      return Fp32_to_F16_RTNE(loc, rewriter, inElemTy, outElemTy, operands,
                              isaFamily, capBF16F32);
    }
    return {LLVM::FPTruncOp::create(rewriter, loc, elemTy, operands[0][0])};
  #endif
    if (outElemTy.isBF16()) {
      auto inElemTy = getElementTypeOrSelf(op.getIn());
      if (inElemTy.isF32()) {
        if (!capBF16F32 && operands.size() >= 2)
          return convertFp32ToBf16PairRTNE(loc, rewriter, operands[0][0],
                                           operands[1][0]);
        return {convertFp32ToBf16(loc, rewriter, operands[0][0],
                                  RoundingMode::RTNE, capBF16F32)};
      }
      // HCU: will remove this in future due to aillvm clang-18 fixed the issue.
      if (inElemTy.isF64()) {
        Value f32 = LLVM::FPTruncOp::create(rewriter, loc, f32_ty, operands[0][0]);
        return {convertFp32ToBf16(loc, rewriter, f32, RoundingMode::RTNE,
                                  capBF16F32)};
      }
      assert(false && "unsupported conversion");
    }
    return {LLVM::FPTruncOp::create(rewriter, loc, elemTy, operands[0][0])};
  }
};

struct ExpOpConversionApprox
    : ElementwiseOpConversionBase<math::ExpOp, ExpOpConversionApprox> {
  using ElementwiseOpConversionBase::ElementwiseOpConversionBase;

  SmallVector<Value> createDestOps(math::ExpOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    // For non-FP32 input, call __ocml_exp_f64 for higher-precision calculation
    if (elemTy.getIntOrFloatBitWidth() != 32)
      return {};

    const double log2e = 1.4426950408889634;
    Value prod = b.fmul(f32_ty, operands[0][0], b.f32_val(log2e));

    // Here we use llvm.exp2.f32 instead of math::Exp2Op. The latter
    // flushes denorms by default, but we want to preserve denorms by default
    // for expOp.
    StringRef funcName = "llvm.exp2.f32";
    Type funcType = getFunctionType(elemTy, operands[0]);
    LLVM::LLVMFuncOp funcOp =
        appendOrGetExternFuncOp(rewriter, op, funcName, funcType);

    return {LLVM::createLLVMCallOp(rewriter, loc, funcOp, prod).getResult()};
  }
};

struct Exp2OpConversion
    : ElementwiseOpConversionBase<math::Exp2Op, Exp2OpConversion> {
  explicit Exp2OpConversion(LLVMTypeConverter &typeConverter,
                            ModuleAxisInfoAnalysis &axisInfoAnalysis, bool ftz,
                            PatternBenefit benefit)
      : ElementwiseOpConversionBase(typeConverter, axisInfoAnalysis, benefit),
        ftz(ftz) {}

  SmallVector<Value> createDestOps(math::Exp2Op op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    // For non-FP32 input, call __ocml_exp2_f64 for higher-precision calculation
    if (elemTy.getIntOrFloatBitWidth() != 32)
      return {};

    // On AMD backend, both intrinsics are lowered to v_exp_f32 instruction,
    // which flushes input and output denorms. `llvm.amdgcn.exp2.f32` provides
    // direct access to v_exp_f32. For `llvm.exp2.f32`, the LLVM backend inserts
    // instructions to handle denorms iff `allow_flush_denorm` is False.
    StringRef funcName = ftz ? "llvm.amdgcn.exp2.f32" : "llvm.exp2.f32";
    Type funcType = getFunctionType(elemTy, operands[0]);
    LLVM::LLVMFuncOp funcOp =
        appendOrGetExternFuncOp(rewriter, op, funcName, funcType);

    return {
        LLVM::createLLVMCallOp(rewriter, loc, funcOp, operands[0]).getResult()};
  }

private:
  bool ftz;
};

struct RsqrtOpConversion
    : ElementwiseOpConversionBase<math::RsqrtOp, RsqrtOpConversion> {
  explicit RsqrtOpConversion(LLVMTypeConverter &typeConverter,
                             ModuleAxisInfoAnalysis &axisInfoAnalysis, bool ftz,
                             PatternBenefit benefit)
      : ElementwiseOpConversionBase(typeConverter, axisInfoAnalysis, benefit),
        ftz(ftz) {}

  SmallVector<Value> createDestOps(math::RsqrtOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    // This pass only deals with FP32 input with ftz configuration. Other cases
    // are delegate to MLIR.
    //
    // For FP16/FP64 input, it's lowered to __ocml_rsqrt_f16/__ocml_rsqrt_f64.
    //
    // For FP32 input with non-ftz configuration, it's lowered to
    // __ocml_rsqrt_f32, which will check the ftz/daz settings in the backend
    // dynamically to decide to preserve/flush denorms.
    if (elemTy.getIntOrFloatBitWidth() != 32 || !ftz)
      return {};

    // `llvm.amdgcn.rsq.f32` provides direct access to v_rsq_f32_e32.
    StringRef funcName = "llvm.amdgcn.rsq.f32";

    Type funcType = getFunctionType(elemTy, operands[0]);
    LLVM::LLVMFuncOp funcOp =
        appendOrGetExternFuncOp(rewriter, op, funcName, funcType);

    return {
        LLVM::createLLVMCallOp(rewriter, loc, funcOp, operands[0]).getResult()};
  }

private:
  bool ftz;
};

static inline std::pair<Value, Value>
scaleUpIfDenorm(ConversionPatternRewriter &rewriter, Location loc,
                const Value &src, float scaleThreshold, float scaleFactor) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Value needScale = b.fcmp_ogt(b.f32_val(scaleThreshold), src);
  Value scaledSrc = b.fmul(f32_ty, src, b.f32_val(scaleFactor));
  Value selectedSrc = b.select(needScale, scaledSrc, src);
  return {needScale, selectedSrc};
}

static inline Value scaleDownIfDenorm(ConversionPatternRewriter &rewriter,
                                      Location loc, const Value &src,
                                      Value needScale, float scaleFactor) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Value scaledSrc = b.fmul(f32_ty, src, b.f32_val(scaleFactor));
  return b.select(needScale, scaledSrc, src);
}

struct SqrtOpConversion
    : ElementwiseOpConversionBase<math::SqrtOp, SqrtOpConversion> {
  explicit SqrtOpConversion(LLVMTypeConverter &typeConverter,
                            ModuleAxisInfoAnalysis &axisInfoAnalysis, bool ftz,
                            PatternBenefit benefit)
      : ElementwiseOpConversionBase(typeConverter, axisInfoAnalysis, benefit),
        ftz(ftz) {}

  SmallVector<Value> createDestOps(math::SqrtOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    // This function only handles FP32 inputs. Other data types are lowered to
    // LLVM::SqrtOp by MLIR.
    //
    // On the AMDGPU backend, instructions legalized from LLVM::SqrtOp are
    // designed to produce IEEE-compliant results and always preserve denorms.
    // But what we actually need is an approximated SQRT. So we need to manually
    // lower the op.
    //
    // Differences in this approach are
    // 1. Refinement iterations following llvm.amdgcn.sqrt.f32 are removed to
    // improve performance.
    // 2. With ftz enabled, the scaling-up-and-down process is bypassed to
    // ensure denorms are flushed to zero.
    if (elemTy.getIntOrFloatBitWidth() != 32)
      return {};

    Value needScale = b.false_val();
    Value scaledSrc = operands[0][0];
    if (!ftz) {
      // For non-ftz cases, if the input value is below 2^{-96}, it needs to be
      // scaled up by a factor of 2^{32}, to prevent it from being flushed by
      // llvm.amdgcn.sqrt.f32.
      //
      // The result is then scaled down afterward to get the correct result.
      // Reference:
      // https://github.com/llvm/llvm-project/blob/0876c11c/llvm/lib/Target/AMDGPU/AMDGPULegalizerInfo.cpp#L5235-L5314.
      std::tie(needScale, scaledSrc) = scaleUpIfDenorm(
          rewriter, loc, operands[0][0], 0x1.0p-96f, 0x1.0p+32f);
    }

    // llvm.amdgcn.sqrt.f32 provides direct access to v_sqrt_f32, which provides
    // 1ULP accuracy and flushs denorms.
    StringRef funcName = "llvm.amdgcn.sqrt.f32";

    Type funcType = getFunctionType(elemTy, operands[0]);
    LLVM::LLVMFuncOp funcOp =
        appendOrGetExternFuncOp(rewriter, op, funcName, funcType);

    Value intrinsicsOutput =
        LLVM::createLLVMCallOp(rewriter, loc, funcOp, scaledSrc).getResult();

    if (!ftz) {
      // In case of non-ftz, we need to calibrate the results by scaling down by
      // a factor of 2^{-16}.
      return {scaleDownIfDenorm(rewriter, loc, intrinsicsOutput, needScale,
                                0x1.0p-16f)};
    } else {
      return {intrinsicsOutput};
    }
  }

private:
  bool ftz;
};

} // namespace

namespace mlir::triton::HCU {
void adjustModeRegister(ModuleOp mod, const AMD::TargetInfo &targetInfo) {
  MLIRContext *ctx = mod->getContext();
  Location loc = mod->getLoc();
  mlir::OpBuilder builder(ctx);
  auto auxBuilder = TritonLLVMOpBuilder(loc, builder);

  mod->walk([&](LLVM::LLVMFuncOp func) {
    using attrType = triton::amdgpu::SetFP8ClampingAttr;
    auto attrName = attrType::getMnemonic();
    if (!func->hasAttrOfType<attrType>(attrName))
      return;
    else
      func->removeAttr(attrName);

    if (func.getBody().empty())
      return;
    auto &body = func.getBody().front();
    builder.setInsertionPoint(&body.front());

    // AMD original logic:
    // This is the location of the fp16_ovfl flag in the Mode register. It's
    // calculated following this formula:
    //     (mode register ID = 1) | (Offset << 6) | ((Width - 1) << 11)
    // In this case, Offset = 23 and Width = 1.
    // When the bit is 0/1, the conversion from fp32/fp16/bf16 to fp8/bf8 is
    // in non-saturation/saturation mode.
    // Value fp16OVFLModeRegLoc = auxBuilder.i32_val(1473);
    // LLVM::createLLVMIntrinsicCallOp(
    //     builder, loc, "llvm.amdgcn.s.setreg", {},
    //     {fp16OVFLModeRegLoc, auxBuilder.i32_val(1)});

    // HCU adaption from image:
    //   hwreg(HW_REG_MODE2, 0, 3)
    //   encoded = 22 | (0 << 6) | ((3 - 1) << 11) = 0x1016
    //   llvm.amdgcn.s.setreg(i32 0x1016, i32 7)
    Value mode2RegLoc = auxBuilder.i32_val(0x1016);
    LLVM::createLLVMIntrinsicCallOp(builder, loc, "llvm.amdgcn.s.setreg", {},
                                    {mode2RegLoc, auxBuilder.i32_val(7)});
  });
}

void populateElementwiseOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns, bool ftz,
    ModuleAxisInfoAnalysis &axisInfoAnalysis, ModuleAllocation &allocation,
    const AMD::TargetInfo &targetInfo, PatternBenefit benefit) {

  patterns.add<PackedScaleFmaConversion>(
      typeConverter, PatternBenefit(benefit.getBenefit() + 1));

  // fmin (return NaN if either op is NaN)
  patterns.add<mlir::triton::gpu::ElementwiseOpConversion<arith::MinimumFOp,
                                                          LLVM::MinimumOp>>(
      typeConverter, axisInfoAnalysis, benefit);
  // fmax (return NaN if either op is NaN)
  patterns.add<mlir::triton::gpu::ElementwiseOpConversion<arith::MaximumFOp,
                                                          LLVM::MaximumOp>>(
      typeConverter, axisInfoAnalysis, benefit);
  patterns.add<mlir::triton::gpu::ElementwiseOpConversion<triton::PreciseDivFOp,
                                                          LLVM::FDivOp>>(
      typeConverter, axisInfoAnalysis, benefit);
  patterns.add<mlir::triton::gpu::ElementwiseToIntrinsicOpConversion<
      triton::ApproxDivFOp>>(typeConverter, axisInfoAnalysis,
                             "llvm.amdgcn.fdiv.fast", benefit);

  patterns.add<FDivOpConversion>(typeConverter, axisInfoAnalysis,
                                 targetInfo.getISAFamily(),
                                 targetInfo.getGPUKind(), benefit);
  patterns.add<FSubOpConversion>(typeConverter, axisInfoAnalysis,
                                 targetInfo.getISAFamily(),
                                 targetInfo.getGPUKind(), benefit);
  // Override the generic min/max patterns: pair adjacent per-thread lanes
  // to expose the packed ALU to instruction selection.
  patterns.add<MinMaxOpConversion<arith::MinimumFOp>>(
      typeConverter, axisInfoAnalysis, targetInfo.getISAFamily(),
      targetInfo.getGPUKind(), PatternBenefit(benefit.getBenefit() + 1));
  patterns.add<MinMaxOpConversion<arith::MaximumFOp>>(
      typeConverter, axisInfoAnalysis, targetInfo.getISAFamily(),
      targetInfo.getGPUKind(), PatternBenefit(benefit.getBenefit() + 1));
  patterns.add<MinMaxOpConversion<arith::MinNumFOp>>(
      typeConverter, axisInfoAnalysis, targetInfo.getISAFamily(),
      targetInfo.getGPUKind(), PatternBenefit(benefit.getBenefit() + 1));
  patterns.add<MinMaxOpConversion<arith::MaxNumFOp>>(
      typeConverter, axisInfoAnalysis, targetInfo.getISAFamily(),
      targetInfo.getGPUKind(), PatternBenefit(benefit.getBenefit() + 1));
  patterns.add<FAddOpConversion>(typeConverter, axisInfoAnalysis,
                                 targetInfo.getISAFamily(),
                                 targetInfo.getGPUKind(), benefit);
  patterns.add<FMulOpConversion>(typeConverter, axisInfoAnalysis,
                                 targetInfo.getISAFamily(),
                                 targetInfo.getGPUKind(), benefit);

  // Override the generic FMA pattern registered below.
  patterns.add<FmaOpConversion>(
      typeConverter, axisInfoAnalysis, targetInfo.getISAFamily(),
      targetInfo.getGPUKind(), PatternBenefit(benefit.getBenefit() + 1));

  patterns.add<ExtFOpConversion>(typeConverter, axisInfoAnalysis,
                                 targetInfo.getISAFamily(),
                                 targetInfo.getGPUKind(), benefit);
  patterns.add<TruncFOpConversion>(typeConverter, axisInfoAnalysis,
                                   targetInfo.getISAFamily(),
                                   targetInfo.getGPUKind(), benefit);
  patterns.add<FPToSIOpConversion>(typeConverter, axisInfoAnalysis,
                                   targetInfo.getISAFamily(),
                                   targetInfo.getGPUKind(), benefit);
  patterns.add<SIToFPOpConversion>(typeConverter, axisInfoAnalysis,
                                   targetInfo.getISAFamily(),
                                   targetInfo.getGPUKind(), benefit);
  patterns.add<FpToFpOpConversion>(typeConverter, axisInfoAnalysis,
                                   targetInfo.getISAFamily(),
                                   targetInfo.getGPUKind(), benefit);

  // ExpOpConversionApprox will try using __ocml_exp2_f32 if the input type is
  // FP32. For other input types, ExpOpConversionApprox will return failure and
  // later pass will call __ocml_exp_f64 for higher-precision calculation
  patterns.add<ExpOpConversionApprox>(typeConverter, axisInfoAnalysis, benefit);
  // Exp2OpConversion will use llvm.exp2.f32 or llvm.amdgcn.exp2.f32
  // based on the ftz flag if the input type is FP32. For FP64 input,
  // Exp2OpConversion will return failure and later pass will call
  // __ocml_exp2_f64 for higher-precision calculation
  patterns.add<Exp2OpConversion>(typeConverter, axisInfoAnalysis, ftz, benefit);
  patterns.add<RsqrtOpConversion>(typeConverter, axisInfoAnalysis, ftz,
                                  benefit);
  patterns.add<SqrtOpConversion>(typeConverter, axisInfoAnalysis, ftz, benefit);
  patterns.add<mlir::triton::gpu::ElementwiseOpConversion<
      triton::PreciseSqrtOp, LLVM::SqrtOp>>(
      typeConverter, axisInfoAnalysis, benefit);
  triton::populateElementwiseOpToLLVMPatterns(typeConverter, patterns,
                                              axisInfoAnalysis, benefit);
  bool hwNanPropagationSupported = targetInfo.supportMaximumMinimum();
  triton::populateMinMaxFOpToLLVMPattern(typeConverter, patterns,
                                         axisInfoAnalysis,
                                         hwNanPropagationSupported, benefit);
  triton::populateClampFOpToLLVMPattern(typeConverter, patterns,
                                        axisInfoAnalysis, targetInfo, benefit);
}
} // namespace mlir::triton::HCU
