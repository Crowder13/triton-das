import functools
import os
import subprocess
import triton
from pathlib import Path
from triton import knobs
from triton.backends.compiler import GPUTarget
from triton.backends.driver import GPUDriver, decompose_descriptor, expand_signature
from triton._utils import find_paths_if
from triton.runtime import _allocation
from triton.runtime.build import compile_module_from_src
from .xcd import XCDLaunchMetadata

# Editable: backends/hcu is a symlink; joining hcu/../amd walks into
# third_party/hcu/amd. Build backends/amd/include via the parent instead.
dirname = os.path.dirname(os.path.abspath(__file__))
include_dirs = [os.path.normpath(os.path.join(os.path.dirname(dirname), "amd", "include"))]
PyTDMDescriptor = None


def _find_already_mmapped_dylib_on_linux(lib_name):
    import platform
    if platform.system() != 'Linux':
        return None

    # Use dl_iterate_phdr to walk through the list of shared libraries at runtime.
    # See https://www.man7.org/linux/man-pages/man3/dl_iterate_phdr.3.html for details.

    import ctypes
    from ctypes import c_char, c_int, c_size_t, c_void_p, c_char_p, POINTER

    class DlPhdrInfo(ctypes.Structure):
        _fields_ = [
            ('dlpi_addr', c_void_p),
            ('dlpi_name', c_char_p),
            # We don't care about the remaining fields.
        ]

    # callback_t must use POINTER(c_char) to avoid copying.
    callback_t = ctypes.CFUNCTYPE(c_int, POINTER(DlPhdrInfo), POINTER(c_size_t), POINTER(c_char))

    # Load libc and get the dl_iterate_phdr symbol.
    try:
        dl_iterate_phdr = ctypes.CDLL('libc.so.6').dl_iterate_phdr
    except Exception:
        return None
    # argtypes must use c_char_p to accept create_string_buffer.
    dl_iterate_phdr.argtypes = [callback_t, c_char_p]
    dl_iterate_phdr.restype = c_int

    max_path_length = 4096
    path = ctypes.create_string_buffer(max_path_length + 1)

    # Define callback to get the loaded dylib path.
    def callback(info, size, data):
        dlpi_name = info.contents.dlpi_name
        p = Path(os.fsdecode(dlpi_name))
        if lib_name in p.name:
            # Found the dylib; get its path.
            ctypes.memmove(data, dlpi_name, min(max_path_length, len(dlpi_name)))
            return 1
        return 0

    if dl_iterate_phdr(callback_t(callback), path):
        return os.fsdecode(ctypes.string_at(path))
    return None


@functools.lru_cache()
def _is_dtk():
    """Check if running under DTK (vs vanilla ROCm)."""
    rocm_path = os.getenv("ROCM_PATH")
    if rocm_path is not None:
        return "dtk" in rocm_path.lower()
    return Path("/opt/dtk").is_dir()


@functools.lru_cache()
def _get_path_to_hip_runtime_dylib():
    # DTK uses libgalaxyhip.so as the primary HIP runtime library.
    lib_name = "libgalaxyhip.so" if _is_dtk() else "libamdhip64.so"

    # If we are told explicitly what HIP runtime dynamic library to use, obey that.
    if env_libhip_path := knobs.amd.libhip_path:
        if os.path.exists(env_libhip_path):
            return env_libhip_path
        raise RuntimeError(f"TRITON_LIBHIP_PATH '{env_libhip_path}' does not point to a valid {lib_name}")

    # If the shared object is already mmapped to address space, use it.
    mmapped_path = _find_already_mmapped_dylib_on_linux(lib_name)
    if mmapped_path:
        if os.path.exists(mmapped_path):
            return mmapped_path
        raise RuntimeError(f"memory mapped '{mmapped_path}' in process does not point to a valid {lib_name}")

    paths = []

    # Check backend
    local_lib = os.path.join(os.path.dirname(__file__), "lib", lib_name)
    if os.path.exists(local_lib):
        return local_lib
    paths.append(local_lib)

    import site
    # First search the HIP runtime dynamic library packaged with PyTorch. It's very likely
    # that we run Triton together with PyTorch. This makes sure we use the same dynamic
    # library to avoid version mismatch.
    site_packages = site.getsitepackages()
    user_site = site.getusersitepackages()
    if site.ENABLE_USER_SITE:  # ENABLE_USER_SITE is initialized in getusersitepackages()
        site_packages = [user_site] + site_packages
    for path in site_packages:
        path = os.path.join(path, "torch", "lib", lib_name)
        if os.path.exists(path):
            return path
        paths.append(path)

    # Then try to see if developer provides a HIP runtime dynamic library using LD_LIBARAY_PATH.
    env_ld_library_path = os.getenv("LD_LIBRARY_PATH")
    if env_ld_library_path:
        for d in env_ld_library_path.split(":"):
            f = os.path.join(d, lib_name)
            if os.path.exists(f):
                return f
            paths.append(f)

    # HIP_PATH should point to HIP SDK root if set
    env_hip_path = os.getenv("HIP_PATH")
    if env_hip_path:
        hip_lib_path = os.path.join(env_hip_path, "lib", lib_name)
        if os.path.exists(hip_lib_path):
            return hip_lib_path
        paths.append(hip_lib_path)

    # if available, `hipconfig --path` prints the HIP SDK root
    try:
        hip_root = subprocess.check_output(["hipconfig", "--path"]).decode().strip()
        if hip_root:
            hip_lib_path = os.path.join(hip_root, "lib", lib_name)
            if os.path.exists(hip_lib_path):
                return hip_lib_path
            paths.append(hip_lib_path)
    except (subprocess.CalledProcessError, FileNotFoundError):
        # hipconfig may not be available
        pass

    # ROCm lib dir based on env var
    env_rocm_path = os.getenv("ROCM_PATH")
    if env_rocm_path:
        rocm_lib_path = os.path.join(env_rocm_path, "lib", lib_name)
        if os.path.exists(rocm_lib_path):
            return rocm_lib_path
        paths.append(rocm_lib_path)

    # Afterwards try to search the loader dynamic library resolution paths.
    libs = subprocess.check_output(["/sbin/ldconfig", "-p"]).decode(errors="ignore")
    # each line looks like the following:
    # libamdhip64.so.6 (libc6,x86-64) => /opt/rocm-6.0.2/lib/libamdhip64.so.6
    # libamdhip64.so (libc6,x86-64) => /opt/rocm-6.0.2/lib/libamdhip64.so
    locs = [line.split()[-1] for line in libs.splitlines() if line.strip().endswith(lib_name)]
    for loc in locs:
        if os.path.exists(loc):
            return loc
        paths.append(loc)

    # As a last resort, guess if we have it in some common installation path.
    if _is_dtk():
        common_install_path = os.path.join('/opt/dtk/lib/', lib_name)
    else:
        common_install_path = os.path.join('/opt/rocm/lib/', lib_name)
    if os.path.exists(common_install_path):
        return common_install_path
    paths.append(common_install_path)

    raise RuntimeError(f"cannot locate {lib_name} after attempted paths {paths}")


class HCUUtils(object):

    def __new__(cls):
        if not hasattr(cls, "instance"):
            cls.instance = super(HCUUtils, cls).__new__(cls)
        return cls.instance

    def __init__(self):
        libhip_path = _get_path_to_hip_runtime_dylib()
        src = Path(os.path.join(dirname, "driver.c")).read_text()
        # Just do a simple search and replace here instead of templates or format strings.
        # This way we don't need to escape-quote C code curly brackets and we can replace
        # exactly once.
        src = src.replace('/*py_libhip_search_path*/', libhip_path, 1)
        # DTK uses hipGetDeviceProperties_v2, ROCm uses hipGetDevicePropertiesR0600.
        hip_dev_props_sym = "hipGetDeviceProperties_v2" if _is_dtk() else "hipGetDevicePropertiesR0600"
        src = src.replace('/*py_hip_get_device_properties_sym*/NULL', f'"{hip_dev_props_sym}"', 1)
        mod = compile_module_from_src(src=src, name="hip_utils", include_dirs=include_dirs)
        self.load_binary = mod.load_binary
        self.unload_module = mod.unload_module
        self.get_device_properties = mod.get_device_properties
        self.create_tdm_descriptor = mod.create_tdm_descriptor
        global PyTDMDescriptor
        PyTDMDescriptor = mod.PyTDMDescriptor


# -------------------- Launcher ----------------------------
def ty_to_cpp(ty):
    if ty.startswith('*'):
        return "hipDeviceptr_t"
    if ty.startswith("tensordesc"):
        return "TDMDescriptor"
    return {
        "i1": "int8_t",
        "i8": "int8_t",
        "i16": "int16_t",
        "i32": "int32_t",
        "i64": "int64_t",
        "u1": "uint8_t",
        "u8": "uint8_t",
        "u16": "uint16_t",
        "u32": "uint32_t",
        "u64": "uint64_t",
        "fp16": "double",
        "bf16": "double",
        "fp32": "double",
        "f32": "double",
        "fp64": "double",
    }[ty]


FLOAT_STORAGE_TYPE = {
    "fp16": "uint16_t",
    "bf16": "uint16_t",
    "fp32": "uint32_t",
    "f32": "uint32_t",
    "fp64": "uint64_t",
}
FLOAT_PACK_FUNCTION = {
    "fp16": "pack_fp16",
    "bf16": "pack_bf16",
    "fp32": "pack_fp32",
    "f32": "pack_fp32",
    "fp64": "pack_fp64",
}

_BASE_ARGS_FORMAT = "piiiKKOOOOOOO"

# Keep vendor constants/packing together and separate from generic launch code.
_XCD_MODE_BLOCK, _XCD_MODE_LINEAR, _XCD_MODE_FIXED = 0, 1, 2
_XCD_MAX_MASK = 0xf
_XCD_MAX_CHUNK = 0x7fffffff  # Vendor AQL field, not sizeof(unsigned int).
_XCD_MAX_BLOCK = 0x7ff


def _pack_xcd_metadata(config):
    """Check protocol bounds and encode one request; no device/model state."""
    if not isinstance(config, XCDLaunchMetadata):
        raise TypeError("xcd_metadata must be an XCDLaunchMetadata")
    if config.die_mask > _XCD_MAX_MASK:
        raise ValueError("die_mask exceeds the vendor ABI's four mask bits")
    if config.chunk_size > _XCD_MAX_CHUNK:
        raise ValueError("chunk_size exceeds the vendor AQL 31-bit field")
    if config.block_x > _XCD_MAX_BLOCK or config.block_y > _XCD_MAX_BLOCK:
        raise ValueError("block dimensions exceed the vendor AQL 11-bit fields")
    if config.mode == "block":
        return (_XCD_MODE_BLOCK, config.die_mask, config.block_x, config.block_y)
    if config.mode == "fixed":
        return (_XCD_MODE_FIXED, 0, 0, 0)
    return (_XCD_MODE_LINEAR, config.die_mask, config.chunk_size, 0)


def _flatten_signature(sig, output):
    """Flatten nested signature tuples without string-splitting on commas."""
    if isinstance(sig, tuple):
        for x in sig:
            _flatten_signature(x, output)
    else:
        output.append(sig)


def make_launcher(constants, signature, warp_size, tensordesc_meta):

    def _extracted_type(ty):
        if ty.startswith("*") or ty.startswith("tensordesc"):
            return "PyObject*"
        if ty == "constexpr":
            return "PyObject*"
        return ty_to_cpp(ty)

    def format_of(ty):
        # Keep nested tuples in the ParseTuple format (like AMD): e.g. (OO).
        # Flatten only afterward for C decls / hip launch params.
        if isinstance(ty, tuple):
            val = ''.join(map(format_of, ty))
            return f"({val})"
        if ty.startswith("*") or ty.startswith("tensordesc"):
            return "O"
        if ty == "constexpr":
            return "O"
        return {
            "double": "d",
            "long": "l",
            "int8_t": "b",
            "int16_t": "h",
            "int32_t": "i",
            "int64_t": "L",
            "uint8_t": "B",
            "uint16_t": "H",
            "uint32_t": "I",
            "uint64_t": "K",
        }[ty_to_cpp(ty)]

    # Align with AMD/common: recursively expand tensordesc (including nested tuples).
    # Build ParseTuple format from the nested expanded signature, then flatten for decls.
    expanded = expand_signature(signature.values(), tensordesc_meta, "tensordesc")
    args_format = ''.join([format_of(ty) for ty in expanded])
    format = _BASE_ARGS_FORMAT + args_format

    flat = []
    for s in expanded:
        _flatten_signature(s, flat)
    signature = {i: s for i, s in enumerate(flat)}

    args_list = ', ' + ', '.join(f"&_arg{i}" for i, ty in signature.items()) if len(signature) > 0 else ''
    # Record the end of regular arguments;
    # subsequent arguments are architecture-specific descriptors, such as tensor descriptors for CUDA.
    arg_decl_list = []
    for i, ty in signature.items():
        if ty == "constexpr":
            continue
        if ty in FLOAT_STORAGE_TYPE:
            arg_decl_list.append(f"{FLOAT_STORAGE_TYPE[ty]} arg{i}")
        else:
            arg_decl_list.append(f"{ty_to_cpp(ty)} arg{i}")
    arg_decls = ', '.join(arg_decl_list)
    internal_args_list = []
    for i, ty in signature.items():
        if ty.startswith("*"):
            internal_args_list.append(f"ptr_info{i}.dev_ptr")
        elif ty.startswith("tensordesc"):
            internal_args_list.append(f"*desc{i}")
        elif ty in FLOAT_STORAGE_TYPE:
            internal_args_list.append(f"_arg{i}_storage")
        elif ty != "constexpr":
            internal_args_list.append(f"_arg{i}")

    newline = '\n  '
    ptr_decls = [
        f"DevicePtrInfo ptr_info{i} = getPointer(_arg{i}, {i}); if (!ptr_info{i}.valid) return NULL;"
        for i, ty in signature.items()
        if ty.startswith("*")
    ]
    tensor_desc_decls = [
        f"TDMDescriptor* desc{i} = getTDMDescriptor(_arg{i}, {i});" for i, ty in signature.items()
        if ty.startswith("tensordesc")
    ]
    float_storage_decls = [
        f"{FLOAT_STORAGE_TYPE[ty]} _arg{i}_storage = {FLOAT_PACK_FUNCTION[ty]}(_arg{i});"
        for i, ty in signature.items()
        if ty in FLOAT_STORAGE_TYPE
    ]

    libhip_path = _get_path_to_hip_runtime_dylib()

    # generate glue code
    params = list(range(len(signature)))
    params = [f"&arg{i}" for i, ty in signature.items() if ty != "constexpr"]
    params.append("&global_scratch")
    params.append("&profile_scratch")
    # DTK: primary lib is libgalaxyhip.so; ROCm: primary lib is libamdhip64.so
    _noload_primary = "libgalaxyhip.so" if _is_dtk() else "libamdhip64.so"
    _noload_secondary = "libamdhip64.so" if _is_dtk() else "libgalaxyhip.so"
    src = f"""
#define __HIP_PLATFORM_AMD__
#include <hip/hip_runtime.h>
#include <hip/hip_runtime_api.h>
#include <Python.h>
#include <dlfcn.h>
#include <stdbool.h>
#include <dlfcn.h>

typedef struct {{
  uint32_t group0_0;
  uint32_t group0_1;
  uint32_t group0_2;
  uint32_t group0_3;
  uint32_t group1_0;
  uint32_t group1_1;
  uint32_t group1_2;
  uint32_t group1_3;
  uint32_t group1_4;
  uint32_t group1_5;
  uint32_t group1_6;
  uint32_t group1_7;
}} TDMDescriptor;

typedef struct {{
  PyObject_HEAD;
  TDMDescriptor desc;
}} PyTDMDescriptorObject;

// The list of paths to search for the HIP runtime library. The caller Python
// code should substitute the search path placeholder.
static const char *hipLibSearchPaths[] = {{"{libhip_path}"}};

// gfx946 multi-die launch. Types come from the bundled HIP header.
typedef hipError_t (*TritonXCDLaunchFn)(hipFunction_t, unsigned int, unsigned int, unsigned int,
                                        unsigned int, unsigned int, unsigned int, unsigned int,
                                        hipStream_t, void **, void **, hipLaunchMultiDieConfig *);
static TritonXCDLaunchFn xcdLaunch = NULL;
typedef hipError_t (*TritonStreamIsCapturingFn)(hipStream_t, hipStreamCaptureStatus *);
static TritonStreamIsCapturingFn streamIsCapturing = NULL;

// The list of HIP dynamic library symbols and their signature we are interested
// in this file.
#define HIP_SYMBOL_LIST(FOR_EACH_ERR_FN, FOR_EACH_STR_FN)                     \\
  FOR_EACH_STR_FN(hipGetLastError, true)                                      \\
  FOR_EACH_STR_FN(hipGetErrorString, true, hipError_t hipError)               \\
  FOR_EACH_ERR_FN(hipDrvLaunchKernelEx, false,                                \\
                  const HIP_LAUNCH_CONFIG *config,                            \\
                  hipFunction_t f,                                            \\
                  void **kernelParams,                                        \\
                  void **extra)                                               \\
  FOR_EACH_ERR_FN(hipModuleLaunchKernel, true, hipFunction_t f,               \\
                  unsigned int gridDimX, unsigned int gridDimY,               \\
                  unsigned int gridDimZ, unsigned int blockDimX,              \\
                  unsigned int blockDimY, unsigned int blockDimZ,             \\
                  unsigned int sharedMemBytes, hipStream_t stream,            \\
                  void **kernelParams, void **extra)                          \\
  FOR_EACH_ERR_FN(hipModuleLaunchCooperativeKernel, true, hipFunction_t f,    \\
                  unsigned int gridDimX, unsigned int gridDimY,               \\
                  unsigned int gridDimZ, unsigned int blockDimX,              \\
                  unsigned int blockDimY, unsigned int blockDimZ,             \\
                  unsigned int sharedMemBytes, hipStream_t stream,            \\
                  void **kernelParams, void **extra)                          \\
  FOR_EACH_ERR_FN(hipPointerGetAttribute, true, void *data,                   \\
                  hipPointer_attribute attribute, hipDeviceptr_t ptr)

// The HIP symbol table for holding resolved dynamic library symbols.
struct HIPSymbolTable {{
#define DEFINE_EACH_ERR_FIELD(hipSymbolName, required, ...)                   \\
  hipError_t (*hipSymbolName)(__VA_ARGS__);
#define DEFINE_EACH_STR_FIELD(hipSymbolName, required, ...)                   \\
  const char *(*hipSymbolName)(__VA_ARGS__);

  HIP_SYMBOL_LIST(DEFINE_EACH_ERR_FIELD, DEFINE_EACH_STR_FIELD)
}};

static struct HIPSymbolTable hipSymbolTable;

bool initSymbolTable() {{
  // Use the HIP runtime library loaded into the existing process if it exists.
  void *lib = dlopen("{_noload_primary}", RTLD_NOLOAD);
  if (!lib) {{
    lib = dlopen("{_noload_secondary}", RTLD_NOLOAD);
  }}

  // Otherwise, go through the list of search paths to dlopen the first HIP
  // driver library.
  if (!lib) {{
    int n = sizeof(hipLibSearchPaths) / sizeof(hipLibSearchPaths[0]);
    for (int i = 0; i < n; ++i) {{
      void *handle = dlopen(hipLibSearchPaths[i], RTLD_LAZY | RTLD_LOCAL);
      if (handle) {{
        lib = handle;
      }}
    }}
  }}
  if (!lib) {{
    PyErr_SetString(PyExc_RuntimeError, "cannot open HIP runtime library");
    return false;
  }}
  // Optional: ordinary launches must keep working with runtimes lacking this API.
  xcdLaunch = (TritonXCDLaunchFn)dlsym(lib, "hipModuleLaunchKernelMultiDie");
  streamIsCapturing = (TritonStreamIsCapturingFn)dlsym(lib, "hipStreamIsCapturing");

  typedef hipError_t (*hipGetProcAddress_fn)(
      const char *symbol, void **pfn, int hipVersion, uint64_t hipFlags,
      hipDriverProcAddressQueryResult *symbolStatus);
  hipGetProcAddress_fn hipGetProcAddress;
  dlerror(); // Clear existing errors
  const char *error = NULL;
  *(void **)&hipGetProcAddress = dlsym(lib, "hipGetProcAddress");
  error = dlerror();
  if (error) {{
    PyErr_SetString(PyExc_RuntimeError,
                    "cannot query 'hipGetProcAddress' from HIP runtime library");
    dlclose(lib);
    return false;
  }}

  // Resolve all symbols we are interested in.
  int hipVersion = HIP_VERSION;
  uint64_t hipFlags = 0;
  hipDriverProcAddressQueryResult symbolStatus;
  hipError_t status = hipSuccess;
#define QUERY_EACH_FN(hipSymbolName, required, ...)                            \
  status = hipGetProcAddress(#hipSymbolName,                                   \
                             (void **)&hipSymbolTable.hipSymbolName,           \
                             hipVersion, hipFlags, &symbolStatus);             \
  if (required && status != hipSuccess) {{                                     \
    PyErr_SetString(PyExc_RuntimeError,                                        \
                    "cannot get address for '" #hipSymbolName                  \
                    "' from HIP runtime library");                             \
    dlclose(lib);                                                              \
    return false;                                                              \
  }}

  HIP_SYMBOL_LIST(QUERY_EACH_FN, QUERY_EACH_FN)

  return true;
}}

static inline void gpuAssert(hipError_t code, const char *file, int line)
{{
   if (code != HIP_SUCCESS)
   {{
      const char* prefix = "Triton Error [HIP]: ";
      const char* str = hipSymbolTable.hipGetErrorString(code);
      char err[1024] = {{0}};
      snprintf(err, 1024, "%s Code: %d, Messsage: %s", prefix, code, str );
      PyErr_SetString(PyExc_RuntimeError, err);
   }}
}}

#define HIP_CHECK(ans) {{ gpuAssert((ans), __FILE__, __LINE__); }}

static void _launch(int gridX, int gridY, int gridZ, int num_warps, int num_ctas, int launch_cooperative_grid, int shared_memory, hipStream_t stream, hipFunction_t function, hipDeviceptr_t global_scratch, hipDeviceptr_t profile_scratch, hipLaunchMultiDieConfig *xcd_metadata{', ' + arg_decls if len(arg_decls) > 0 else ''}) {{
  if (gridX * gridY * gridZ == 0)
    return;
  void *params[] = {{ {', '.join(params)} }};
  if (xcd_metadata) {{
    if (!xcdLaunch) {{
      PyErr_SetString(PyExc_RuntimeError, "missing hipModuleLaunchKernelMultiDie symbol; XCD launch cannot fall back");
      return;
    }}
    if (num_ctas != 1 || launch_cooperative_grid) {{
      PyErr_SetString(PyExc_ValueError, "XCD dispatch does not support cluster/cooperative launch");
      return;
    }}
    HIP_CHECK(xcdLaunch(function, gridX, gridY, gridZ, {warp_size}*num_warps, 1, 1,
                       shared_memory, stream, params, 0, xcd_metadata));
    return;
  }}
  if(num_ctas > 1) {{
    if (!hipSymbolTable.hipDrvLaunchKernelEx) {{
        PyErr_SetString(PyExc_RuntimeError, "missing hipDrvLaunchKernelEx symbol; please update HIP runtime");
        return;
    }}

    hipLaunchAttribute attributes[2];
    // Attribute0: Cluster dimensions
    attributes[0].id = 4;
    int *cluster_dims = (int*)attributes[0].val.pad;
    cluster_dims[0] = num_ctas;
    cluster_dims[1] = 1;
    cluster_dims[2] = 1;
    // Attribute1: Cooperative launch
    attributes[1].id = hipLaunchAttributeCooperative;
    attributes[1].val.cooperative = launch_cooperative_grid;

    HIP_LAUNCH_CONFIG config = {{
        gridX * num_ctas, gridY, gridZ, // Grid size
        {warp_size} * num_warps, 1, 1, // Block size
        shared_memory, stream,
        attributes, 2 // Number of attributes
    }};
    HIP_CHECK(hipSymbolTable.hipDrvLaunchKernelEx(&config, function, params, 0));
    return;
  }}
  else if (launch_cooperative_grid) {{
    HIP_CHECK(hipSymbolTable.hipModuleLaunchCooperativeKernel(function, gridX, gridY, gridZ, {warp_size}*num_warps, 1, 1, shared_memory, stream, params, 0));
    return;
  }}
  else {{
    HIP_CHECK(hipSymbolTable.hipModuleLaunchKernel(function, gridX, gridY, gridZ, {warp_size}*num_warps, 1, 1, shared_memory, stream, params, 0));
  }}
}}

typedef struct _DevicePtrInfo {{
    hipDeviceptr_t dev_ptr;
    bool valid;
}} DevicePtrInfo;

static PyObject* data_ptr_str = NULL;
static PyObject* py_tdm_descriptor_type = NULL;

static inline DevicePtrInfo getPointer(PyObject *obj, int idx) {{
  DevicePtrInfo ptr_info;
  hipError_t status = hipSuccess;
  ptr_info.dev_ptr = 0;
  ptr_info.valid = true;
  if (PyLong_Check(obj)) {{
    ptr_info.dev_ptr = (hipDeviceptr_t)PyLong_AsUnsignedLongLong(obj);
    return ptr_info;
  }}
  if (obj == Py_None) {{
    // valid nullptr
    return ptr_info;
  }}
  PyObject *ret = PyObject_CallMethodNoArgs(obj, data_ptr_str);
  if (!ret) {{
    PyErr_SetString(PyExc_TypeError, "Pointer argument must be either uint64 or have data_ptr method");
    ptr_info.valid = false;
    goto cleanup;
  }}
  if (!PyLong_Check(ret)) {{
    PyErr_SetString(PyExc_TypeError, "data_ptr method of Pointer object must return 64-bit int");
    ptr_info.valid = false;
    goto cleanup;
  }}
  ptr_info.dev_ptr = (hipDeviceptr_t)PyLong_AsUnsignedLongLong(ret);
  if (!ptr_info.dev_ptr)
    goto cleanup;
  uint64_t dev_ptr;
  status = hipSymbolTable.hipPointerGetAttribute(&dev_ptr, HIP_POINTER_ATTRIBUTE_DEVICE_POINTER, ptr_info.dev_ptr);
  if (status == hipErrorInvalidValue) {{
      PyErr_Format(PyExc_ValueError,
                   "Pointer argument (at %d) cannot be accessed from Triton (cpu tensor?)", idx);
      ptr_info.valid = false;
      // Clear and ignore HIP error
      (void)hipSymbolTable.hipGetLastError();
  }}
  ptr_info.dev_ptr = (hipDeviceptr_t)dev_ptr;
cleanup:
  Py_DECREF(ret);
  return ptr_info;
}}

static inline TDMDescriptor* getTDMDescriptor(PyObject* obj, int idx) {{
  if (Py_TYPE(obj) != (PyTypeObject*)py_tdm_descriptor_type) {{
    PyErr_Format(PyExc_TypeError, "object must be of type PyTDMDescriptor, got %s", Py_TYPE(obj)->tp_name);
    return NULL;
  }}

  TDMDescriptor* desc = &((PyTDMDescriptorObject*)obj)->desc;
  return desc;
}}

static uint16_t pack_fp16(double f) {{
    uint16_t result;
    // from https://github.com/python/pythoncapi-compat/blob/5e317108f872c904eb726cb8d560dcadbdf88a72/pythoncapi_compat.h#L482-L492
#if 0x030600B1 <= PY_VERSION_HEX && PY_VERSION_HEX <= 0x030B00A1 && !defined(PYPY_VERSION)
    _PyFloat_Pack2(f, (unsigned char*)&result, 1);
#else
    PyFloat_Pack2(f, (char*)&result, 1);
#endif
    return result;
}}

static uint16_t pack_bf16(double f) {{
    float f32 = (float)f;
    uint32_t u32 = *(uint32_t*)&f32;
    return (uint16_t)(u32 >> 16);
}}

static uint32_t pack_fp32(double f) {{
    float f32 = (float)f;
    return *(uint32_t*)&f32;
}}

static uint64_t pack_fp64(double f) {{
    return *(uint64_t*)&f;
}}

static PyObject* launch(PyObject* self, PyObject* args) {{
  int gridX, gridY, gridZ;
  uint64_t _stream;
  uint64_t _function;
  int launch_cooperative_grid;
  PyObject *global_scratch_obj = NULL;
  PyObject *profile_scratch_obj = NULL;
  PyObject *launch_enter_hook = NULL;
  PyObject *launch_exit_hook = NULL;
  PyObject *kernel_metadata = NULL;
  PyObject *launch_metadata = NULL;
  PyObject *xcd_metadata_obj = Py_None;
  {' '.join([f"{_extracted_type(ty)} _arg{i}; " for i, ty in signature.items()])}
  if(!PyArg_ParseTuple(args, \"{format}\", &launch_cooperative_grid,
                                           &gridX, &gridY, &gridZ, &_stream, &_function,
                                           &global_scratch_obj, &profile_scratch_obj,
                                           &kernel_metadata, &launch_metadata,
                                           &launch_enter_hook, &launch_exit_hook, &xcd_metadata_obj {args_list})) {{
    return NULL;
  }}

  // extract kernel metadata
  int num_warps, num_ctas, shared_memory;
  if (!PyArg_ParseTuple(kernel_metadata, \"iii\", &num_warps, &num_ctas, &shared_memory)) {{
    return NULL;
  }}
  hipLaunchMultiDieConfig xcd_metadata = {{0}};
  if (xcd_metadata_obj != Py_None) {{
    int mode;
    unsigned int mask, chunk_or_x, block_y;
    if (!PyArg_ParseTuple(xcd_metadata_obj, "iIII", &mode, &mask, &chunk_or_x, &block_y))
      return NULL;
    switch (mode) {{
    case hipDispatchBlockMode:
      xcd_metadata.blockMode.mode = hipDispatchBlockMode;
      xcd_metadata.blockMode.dieMask = (hipDieExecMask)mask;
      xcd_metadata.blockMode.numMcmBlockX = chunk_or_x;
      xcd_metadata.blockMode.numMcmBlockY = block_y;
      break;
    case hipDispatchLinearMode:
      xcd_metadata.linearMode.mode = hipDispatchLinearMode;
      xcd_metadata.linearMode.dieMask = (hipDieExecMask)mask;
      xcd_metadata.linearMode.chunkSize = chunk_or_x;
      break;
    case hipDispatchFixedMode:
      xcd_metadata.fixedMode.mode = hipDispatchFixedMode;
      break;
    default:
      PyErr_SetString(PyExc_ValueError, "invalid XCD dispatch mode");
      return NULL;
    }}
  }}
  if (xcd_metadata_obj != Py_None) {{
    if (!xcdLaunch || !streamIsCapturing) {{
      PyErr_SetString(PyExc_RuntimeError,
          "missing hipModuleLaunchKernelMultiDie or hipStreamIsCapturing symbol; XCD launch cannot fall back");
      return NULL;
    }}
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    HIP_CHECK(streamIsCapturing((hipStream_t)_stream, &capture));
    if (PyErr_Occurred())
      return NULL;
    if (capture != hipStreamCaptureStatusNone) {{
      PyErr_SetString(PyExc_ValueError, "XCD dispatch does not support graph capture yet");
      return NULL;
    }}
  }}
  // extract launch metadata
  if (launch_enter_hook != Py_None){{
    PyObject* ret = PyObject_CallOneArg(launch_enter_hook, launch_metadata);
    if (!ret)
      return NULL;
    Py_DECREF(ret);
  }}

  hipDeviceptr_t global_scratch = 0;
  if (global_scratch_obj != Py_None) {{
    DevicePtrInfo global_scratch_info = getPointer(global_scratch_obj, -1);
    if (!global_scratch_info.valid) {{
      return NULL;
    }}
    global_scratch = global_scratch_info.dev_ptr;
  }}

  hipDeviceptr_t profile_scratch = 0;
  if (profile_scratch_obj != Py_None) {{
    DevicePtrInfo profile_scratch_info = getPointer(profile_scratch_obj, -1);
    if (!profile_scratch_info.valid) {{
      return NULL;
    }}
    profile_scratch = profile_scratch_info.dev_ptr;
  }}

  // raise exception asap
  {newline.join(tensor_desc_decls)}
  {newline.join(ptr_decls)}
  {newline.join(float_storage_decls)}
  _launch(gridX, gridY, gridZ, num_warps, num_ctas, launch_cooperative_grid, shared_memory, (hipStream_t)_stream, (hipFunction_t)_function, (hipDeviceptr_t)global_scratch, (hipDeviceptr_t)profile_scratch, xcd_metadata_obj == Py_None ? NULL : &xcd_metadata{', ' + ', '.join(internal_args_list) if len(internal_args_list) > 0 else ''});
  if (PyErr_Occurred())
    return NULL;

  if(launch_exit_hook != Py_None){{
    PyObject* ret = PyObject_CallOneArg(launch_exit_hook, launch_metadata);
    if (!ret)
      return NULL;
    Py_DECREF(ret);
  }}

  if(PyErr_Occurred()) {{
    return NULL;
  }}
  Py_RETURN_NONE;
}}

static PyMethodDef ModuleMethods[] = {{
  {{"launch", launch, METH_VARARGS, "Entry point for all kernels with this signature"}},
  {{NULL, NULL, 0, NULL}} // sentinel
}};

static struct PyModuleDef ModuleDef = {{
  PyModuleDef_HEAD_INIT,
  \"__triton_launcher\",
  NULL, //documentation
  -1, //size
  ModuleMethods
}};

PyMODINIT_FUNC PyInit___triton_launcher(void) {{
  if (!initSymbolTable()) {{
    return NULL;
  }}
  PyObject *m = PyModule_Create(&ModuleDef);
  if(m == NULL) {{
    return NULL;
  }}
  data_ptr_str = PyUnicode_InternFromString("data_ptr");
  if(data_ptr_str == NULL) {{
    return NULL;
  }}
  PyObject* driver_mod = PyImport_ImportModule("triton.backends.hcu.driver");
  if (driver_mod == NULL) {{
    return NULL;
  }}
  py_tdm_descriptor_type = PyObject_GetAttrString(driver_mod, "PyTDMDescriptor");
  if (py_tdm_descriptor_type == NULL) {{
    return NULL;
  }}

  PyModule_AddFunctions(m, ModuleMethods);
  return m;
}}
"""
    return src


def make_tensordesc_arg(arg, tensordesc_metadata, base_args):
    """
    Translate a tensor descriptor argument into the appropriate list of kernel
    arguments. If `tensordesc_metadata` is provided, we will create a
    TDMDescriptor object. Otherwise, we decompose the tensor descriptor into
    base pointer, shape, strides, padding, and round_f32_to_tf32. In both cases,
    we append the shape and strides at the end to match the expected kernel
    signature.

    Signature aligned with AMD/common: (arg, tensordesc_metadata, base_args).
    """

    if tensordesc_metadata is None:
        return decompose_descriptor(arg)

    # HCU generated launcher: base meta args are
    # coop, gridX/Y/Z, stream, function, global_scratch, profile_scratch, kernel_metadata, ...
    kernel_metadata = base_args[8]
    shape = arg.shape
    strides = arg.strides
    base = arg.base.data_ptr()

    assert "elem_bits" in tensordesc_metadata and "block_size" in tensordesc_metadata
    elem_bits = tensordesc_metadata["elem_bits"]
    block_size = tensordesc_metadata["block_size"]
    pad_interval, pad_amount = 0, 0
    interval_padding_pairs = tensordesc_metadata.get("interval_padding_pairs", [])
    if interval_padding_pairs:
        assert len(interval_padding_pairs) == 1 and len(interval_padding_pairs[0]) == 2
        pad_interval, pad_amount = interval_padding_pairs[0]
    num_warps = kernel_metadata[0]

    driver = triton.runtime.driver.active
    assert isinstance(driver, HCUDriver)

    desc = driver.utils.create_tdm_descriptor(elem_bits, block_size, num_warps, pad_interval, pad_amount, shape,
                                              strides, base)

    return [desc, *shape, *strides]


def wrap_handle_tensordesc(launcher, signature, tensordesc_metadata):
    """
    Wrap a kernel launcher to expand tensordesc args (including nested tuples)
    into the structure expected by the generated C launcher ParseTuple format.

    Nested non-tensordesc tuples stay nested (matching format `(OO)...`).
    Tensordesc values are decomposed into leaves; inside a tuple those leaves
    stay inside that nested tuple (matching expand_signature).
    """

    sig = tuple(signature.values())
    tensordesc_paths = find_paths_if(sig, lambda _, x: isinstance(x, str) and x.startswith("tensordesc"))
    if not tensordesc_paths:
        return launcher

    if not tensordesc_metadata:
        tensordesc_metadata = [None] * len(tensordesc_paths)
    else:
        assert len(tensordesc_metadata) == len(tensordesc_paths)

    def _expand(arg, s, meta_idx, base_args):
        if isinstance(s, str) and s.startswith("tensordesc"):
            out = make_tensordesc_arg(arg, tensordesc_metadata[meta_idx[0]], base_args)
            meta_idx[0] += 1
            return out  # list of leaf values
        if isinstance(s, tuple):
            out = []
            for a, ss in zip(arg, s):
                piece = _expand(a, ss, meta_idx, base_args)
                if isinstance(piece, list):
                    out.extend(piece)
                else:
                    out.append(piece)
            return tuple(out)
        return arg

    def inner(*args):
        meta_args = args[:len(_BASE_ARGS_FORMAT)]
        raw_kernel_args = args[len(_BASE_ARGS_FORMAT):]
        meta_idx = [0]
        final_args = []
        for arg, s in zip(raw_kernel_args, sig):
            piece = _expand(arg, s, meta_idx, meta_args)
            if isinstance(piece, list):
                # Top-level tensordesc → flatten into argv (like AMD).
                final_args.extend(piece)
            else:
                final_args.append(piece)
        return launcher(*meta_args, *final_args)

    return inner


class HCULauncher(object):

    def __init__(self, src, metadata):
        constants = src.constants if hasattr(src, "constants") else dict()
        arg_idx = lambda x: (src.fn.arg_names.index(x), ) if isinstance(x, str) else x
        constants = {arg_idx(idx): value for idx, value in constants.items()}
        signature = {idx: value for idx, value in src.signature.items()}
        tensordesc_meta = getattr(metadata, "tensordesc_meta", None)
        src = make_launcher(constants, signature, metadata.warp_size, tensordesc_meta)
        mod = compile_module_from_src(src=src, name="__triton_launcher", include_dirs=include_dirs)
        self.launch = wrap_handle_tensordesc(mod.launch, signature, tensordesc_meta)
        self.launch_cooperative_grid = metadata.launch_cooperative_grid
        self.global_scratch_size = metadata.global_scratch_size
        self.global_scratch_align = metadata.global_scratch_align
        self.profile_scratch_size = metadata.profile_scratch_size
        self.profile_scratch_align = metadata.profile_scratch_align

    def __call__(self, gridX, gridY, gridZ, stream, function, *args, xcd_metadata=None):
        packed_xcd = None
        if xcd_metadata is not None:
            packed_xcd = _pack_xcd_metadata(xcd_metadata)
            if any(type(n) is not int or not 0 <= n <= 0x7fffffff for n in (gridX, gridY, gridZ)):
                raise ValueError("XCD grid must contain three nonnegative C int values")

        def allocate_scratch(size, align, allocator):
            if size > 0:
                grid_size = gridX * gridY * gridZ
                alloc_size = grid_size * size
                alloc_fn = allocator.get()
                return alloc_fn(alloc_size, align, stream)
            return None

        global_scratch = allocate_scratch(self.global_scratch_size, self.global_scratch_align, _allocation._allocator)
        profile_scratch = allocate_scratch(self.profile_scratch_size, self.profile_scratch_align,
                                           _allocation._profile_allocator)

        self.launch(self.launch_cooperative_grid, gridX, gridY, gridZ, stream, function, global_scratch,
                    profile_scratch, *args[:4], packed_xcd, *args[4:])


class HCUDriver(GPUDriver):

    def __init__(self):
        super().__init__()
        self.utils = HCUUtils()
        self.launcher_cls = HCULauncher

    def get_device_interface(self):
        import torch
        return torch.cuda

    @staticmethod
    def is_active():
        try:
            import torch
            return torch.cuda.is_available() and (torch.version.hip is not None)
        except ImportError:
            return False

    def map_python_to_cpp_type(self, ty: str) -> str:
        return ty_to_cpp(ty)

    def get_current_target(self):
        device = self.get_current_device()
        device_properties = self.utils.get_device_properties(device)
        arch = knobs.runtime.override_arch or device_properties['arch']
        warp_size = device_properties['warpSize']
        return GPUTarget("hip", arch.split(':')[0], warp_size)

    def get_active_torch_device(self):
        import torch
        # when using hip devices, the device string in pytorch is "cuda"
        return torch.device("cuda", self.get_current_device())

    def get_benchmarker(self):
        from triton.testing import do_bench
        return do_bench

    def get_empty_cache_for_benchmark(self):
        import torch

        # It's the same as the Nvidia backend.
        cache_size = 256 * 1024 * 1024
        return torch.empty(int(cache_size // 4), dtype=torch.int, device='cuda')

    def clear_cache(self, cache):
        cache.zero_()
