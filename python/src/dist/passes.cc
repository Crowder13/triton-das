/*
 * Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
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
#include "mlir/Transforms/Passes.h"
#include "triton/Conversion/TritonDistributedToLLVM/Passes.h"
#include "triton/Conversion/TritonDistributedToTritonGPU/Passes.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "python/src/passes.h"
#include "triton/Conversion/TritonToTritonGPU/Passes.h"
#include "triton/Target/LLVMIR/Passes.h"
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/map.h>

namespace py = nanobind;

void init_triton_distributed_passes_ttgpuir_for_amd(py::module_ &m) {
  using namespace mlir::triton;
  ADD_PASS_WRAPPER_1("add_lib_device_to_llvmir",
                     createConvertLibDeviceToLLVMPass, bool);
  ADD_PASS_WRAPPER_2("add_distributed_to_llvm",
                     createConvertAMDDistributedToLLVMPass, const std::string &,
                     bool);
}

void init_triton_distributed_passes_ttir(py::module_ &m) {
  using namespace mlir::triton;
  ADD_PASS_WRAPPER_4("add_convert_to_ttgpuir_ext",
                     createConvertTritonDistributedToTritonGPUPass,
                     const std::string &, int, int, int);
}

void init_triton_distributed_passes(py::module_ &m) {
  auto ttir = m.def_submodule("ttir");
  init_triton_distributed_passes_ttir(ttir);
  auto ttgpuir = m.def_submodule("ttgpuir");
  auto amd = ttgpuir.def_submodule("amd");
  init_triton_distributed_passes_ttgpuir_for_amd(amd);
}
