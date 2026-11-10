/*
 * Copyright (c) 2024, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files
 * (the "Software"), to deal in the Software without restriction,
 * including without limitation the rights to use, copy, modify, merge,
 * publish, distribute, sublicense, and/or sell copies of the Software,
 * and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#ifndef TRITON_AMDGPU_ATTRDEFS
#define TRITON_AMDGPU_ATTRDEFS

include "mlir/IR/AttrTypeBase.td"
include "triton/Dialect/Triton/IR/TritonInterfaces.td"
include "TritonAMDGPUDialect.td"

class TritonAMDGPU_Attr<string name, list<Trait> traits = [],
                     string baseCppClass = "::mlir::Attribute">
  : AttrDef<TritonAMDGPU_Dialect, name, traits, baseCppClass> {
}

def SetFP8Clamping : TritonAMDGPU_Attr<"SetFP8Clamping"> {
  let mnemonic = "amdgcn.set.fp8.clamping";
}

def TritonAMDGPU_MlsEncoding : TritonAMDGPU_Attr<"MlsEncoding"> {
  let cppNamespace = "::mlir::triton::amdgpu";
  let mnemonic = "MlsEncoding";
  let summary = "mls encoding attribute.";
  let description = [{
    The attribute holds some information about mls.matrix_load operation.
    it include two parts: mls info(to restore matrix_load info)  and warpsPerCTA info.
      opIdx       :  the operand index for dot operation.
      mlsTile     :  the mls tile shape. opIdx == 0 ? [nonKTile, kTile] : [kTile, nonKTile]
      elemBitWidth:  the share memory elem bit width, for bit 4|6, it is 8;
      elemBitTyKind: share memory elem type kind which need to distinguish. 0: no need, 1: b4, 2: b4mix, 3: i4, 4: u4, 5: f4, 6: f6;
      alt2Kind    :  the alt2 kind of the mls encoding attribute.
      version     :  the version of the mls encoding attribute.
      order       :  the order of the tensor, the fastest-changing axis first.
      warpsPerCTA :  the number of warps per CTA. warpOrder follow the order field to fit triton framework.
  }];

  let parameters = (ins "unsigned":$opIdx,
                        ArrayRefParameter<"unsigned">:$mlsTile,
                        "unsigned":$elemBitWidth,
                        "unsigned":$elemBitTyKind,
                        "unsigned":$alt2Kind,
                        "unsigned":$version,
                        ArrayRefParameter<"unsigned">:$order,
                        ArrayRefParameter<"unsigned">:$warpsPerCTA);
  let assemblyFormat = "`opIdx` `=` $opIdx `,` "
                       "`mlsTile` `=` `[` $mlsTile `]` `,` "
                       "`elemBitWidth` `=` $elemBitWidth `,` "
                       "`elemBitTyKind` `=` $elemBitTyKind `,` "
                       "`alt2Kind` `=` $alt2Kind `,` "
                       "`version` `=` $version `,` "
                       "`order` `=` `[` $order `]` `,` "
                       "`warpsPerCTA` `=` `[` $warpsPerCTA `]`";
}

def TritonAMDGPU_MlsStoreEncoding : TritonAMDGPU_Attr<"MlsStoreEncoding"> {
  let cppNamespace = "::mlir::triton::amdgpu";
  let mnemonic = "MlsStoreEncoding";
  let summary = "MLS register-to-global matrix-store encoding attribute.";
  let parameters = (ins ArrayRefParameter<"unsigned">:$storeTile,
                        "unsigned":$elemBitWidth,
                        "unsigned":$interleaveKind,
                        "unsigned":$version,
                        ArrayRefParameter<"unsigned">:$order,
                        ArrayRefParameter<"unsigned">:$warpsPerCTA);
  let assemblyFormat = "`storeTile` `=` `[` $storeTile `]` `,` "
                       "`elemBitWidth` `=` $elemBitWidth `,` "
                       "`interleaveKind` `=` $interleaveKind `,` "
                       "`version` `=` $version `,` "
                       "`order` `=` `[` $order `]` `,` "
                       "`warpsPerCTA` `=` `[` $warpsPerCTA `]`";
}

#endif
