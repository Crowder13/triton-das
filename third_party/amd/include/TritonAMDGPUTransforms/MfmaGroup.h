#ifndef TRITON_THIRD_PARTY_AMD_INCLUDE_TRITONAMDGPUTRANSFORMS_MFMAGROUP_H_
#define TRITON_THIRD_PARTY_AMD_INCLUDE_TRITONAMDGPUTRANSFORMS_MFMAGROUP_H_

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"
#include "llvm/ADT/StringRef.h"
#include "TritonAMDGPUToLLVM/TargetUtils.h"

namespace mlir {
using mlir::triton::AMD::HCUISAFeature;

// Returns true if the given type is an OCP FP8/FP6/FP6 type.
inline bool isF8F6F4(mlir::Type type) {
  return llvm::isa<Float8E4M3FNType, Float8E5M2Type, Float6E3M2FNType,
                   Float6E2M3FNType, Float4E2M1FNType>(type);
}

struct MfmaIntrinsic {
  // Chooses a suitable mfma instrinsic for the given input case.s.
  // The overload without HCUISAFeature is the upstream AMD version.
  // HCU queries return the selected hardware accumulator in cElementType.
  static FailureOr<MfmaIntrinsic> selectFor(Location loc, int version,
                                            unsigned mDim, unsigned nDim,
                                            unsigned inputKDim,
                                            Type aElemType, Type bElemType,
                                            bool withScale, bool useTF32);
  static FailureOr<MfmaIntrinsic> selectFor(Location loc, int version,
                                            unsigned mDim, unsigned nDim,
                                            unsigned inputKDim,
                                            Type aElemType, Type bElemType,
                                            Type cElemType,
                                            bool withScale, bool useTF32,
                                            HCUISAFeature features);
  // Gets the mfma intrinsic based on exact match of all parameters.
  static FailureOr<MfmaIntrinsic> get(Location loc, int version, unsigned mDim,
                                      unsigned nDim, unsigned kDim,
                                      Type aElemType, Type bElemType,
                                      bool withScale, bool useTF32);
  static FailureOr<MfmaIntrinsic> get(Location loc, int version, unsigned mDim,
                                      unsigned nDim, unsigned kDim,
                                      Type aElemType, Type bElemType,
                                      Type cElemType,
                                      bool withScale, bool useTF32,
                                      HCUISAFeature features);

  MfmaIntrinsic(StringRef symbol, unsigned m, unsigned n, unsigned k,
                unsigned kB, Type aET, Type bET, Type cET = {},
                bool supportsMmacLit = false, bool supportsMmacLts = false)
      : name(symbol), mDim(m), nDim(n), kDim(k), kBase(kB), aElementType(aET),
        bElementType(bET), cElementType(cET),
        supportsMmacLit(supportsMmacLit), supportsMmacLts(supportsMmacLts) {}

  MfmaIntrinsic(const MfmaIntrinsic &other) = default;
  MfmaIntrinsic(MfmaIntrinsic &&other) = default;
  MfmaIntrinsic() = default;
  MfmaIntrinsic &operator=(MfmaIntrinsic &&other) = default;

  llvm::StringRef name;

  // m, n, and k refer to the shapes of the two operands of an mfma intrinsic:
  // Operand A has shape [m]x[k]; operand B has shape [k]x[n].
  // For mfma32 and mfma16 intrinsics, they are encoded in the instruction
  // name, i.e. mfma_DType_[m]x[n]x[k]xABType.
  unsigned mDim;
  unsigned nDim;
  unsigned kDim;

  // kBase is the number of elements each thread holds.
  unsigned kBase;

  Type aElementType;
  Type bElementType;
  Type cElementType;

  // HCU instruction modifiers; AMD MFMA entries leave these false.
  bool supportsMmacLit = false;
  bool supportsMmacLts = false;
};
} // namespace mlir

#endif // TRITON_THIRD_PARTY_AMD_INCLUDE_TRITONAMDGPUTRANSFORMS_MFMAGROUP_H_
