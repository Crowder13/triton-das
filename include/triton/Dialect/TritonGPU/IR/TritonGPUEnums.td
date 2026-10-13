#ifndef TRITONGPU_ENUMS
#define TRITONGPU_ENUMS

include "mlir/IR/EnumAttr.td"
include "triton/Dialect/TritonGPU/IR/TritonGPUDialect.td"

def TTG_SharedKind : I32EnumAttr<
    "SharedKind", "shared-memory access kind",
    [
      I32EnumAttrCase<"Generic", 0, "generic">,
      I32EnumAttrCase<"Async", 1, "async">,
      I32EnumAttrCase<"Barrier", 2, "barrier">
    ]> {
  let cppNamespace = "::mlir::triton::gpu";
}

// Bitmask enum describing which memory domains a barrier/fence orders.
def TTG_AddrSpace : I32BitEnumAttr<
    "AddrSpace", "",
    [
      I32BitEnumAttrCase<"None", 0b0000, "none">,
      I32BitEnumAttrCase<"Local", 0b0001, "local">,
      I32BitEnumAttrCase<"GlobalRead", 0b0010, "global_read">,
      I32BitEnumAttrCase<"GlobalWrite", 0b0100, "global_write">,
      I32BitEnumAttrCase<"TensorRead", 0b1000, "tensor_read">,
      I32BitEnumAttrCase<"TensorWrite", 0b10000, "tensor_write">,
      I32BitEnumAttrCase<"All", 0b11111, "all">
    ]> {
  let cppNamespace = "::mlir::triton::gpu";
}

// HCU MLS / MMAC enums
def TTG_MlsElemBitTyKindEnum : I32EnumAttr<
    "MlsElemBitTyKind", "",
    [
        I32EnumAttrCase<"None", 0, "none">,
        I32EnumAttrCase<"B4", 1, "b4">,
        I32EnumAttrCase<"B4Mix", 2, "b4mix">,
        I32EnumAttrCase<"I4", 3, "i4">,
        I32EnumAttrCase<"U4", 4, "u4">,
        I32EnumAttrCase<"F4", 5, "f4">,
        I32EnumAttrCase<"F6", 6, "f6">,
    ]> {
  let cppNamespace = "::mlir::triton::gpu";
}

def TTG_MlsTileKindEnum : I32EnumAttr<
    "MlsTileKind", "",
    [
        I32EnumAttrCase<"Elems", 0, "elems">,
        I32EnumAttrCase<"Global", 1, "global">,
        I32EnumAttrCase<"Shared", 2, "shared">
    ]> {
  let cppNamespace = "::mlir::triton::gpu";
}

def TTG_MmacLayoutEnum : I32EnumAttr<
    "MmacLayout", "",
    [
        I32EnumAttrCase<"MFMA", 0, "mfma">,
        I32EnumAttrCase<"LEGACY", 1, "legacy">,
        I32EnumAttrCase<"INTERLEAVE", 2, "interleave">,
        I32EnumAttrCase<"TRANSPOSE", 3, "transpose">,
        I32EnumAttrCase<"INTERLEAVE_TRANSPOSE", 4, "interleave_transpose">
    ]> {
  let cppNamespace = "::mlir::triton::gpu";
}

#endif // TRITONGPU_ENUMS
