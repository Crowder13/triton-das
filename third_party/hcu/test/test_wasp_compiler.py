"""Compiler-side WASP/WDRA option and spill-retry regression tests."""

import re
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest

libtriton = pytest.importorskip("triton._C.libtriton")
if not hasattr(libtriton, "hcu"):
    pytest.skip("HCU compiler support is not built", allow_module_level=True)

from triton._C.libtriton import hcu, ir, passes
from triton.backends.compiler import GPUTarget
from triton.backends.hcu import wasp
from triton.backends.hcu.compiler import HIPBackend
from triton.runtime.jit import JITFunction


@pytest.fixture
def backend():
    return HIPBackend(GPUTarget("hcu", "gfx946", 64))


def parse_module(path, compiler_backend=None):
    context = ir.context()
    ir.load_dialects(context)
    (compiler_backend or HIPBackend(
        GPUTarget("hcu", "gfx946", 64))).load_dialects(context)
    module = ir.parse_mlir_module(str(path), context)
    module.context = context
    return module


def request_module(tmp_path, compiler_backend, count):
    loops = "\n".join(
        """scf.for %i = %lo to %hi step %step {
          scf.yield
        } {tt.warp_specialize}"""
        for _ in range(count)
    )
    path = tmp_path / "requests.ttir"
    path.write_text(
        """module {
          tt.func public @kernel(%lo: index, %hi: index, %step: index) {
        """
        + loops
        + """
            tt.return
          }
        }"""
    )
    return parse_module(path, compiler_backend)


def test_defaults_and_wasp_request_detection(tmp_path, backend):
    options = backend.parse_options({})
    assert options.wasp_partition_warps == (4, 4, 4)
    assert options.wasp_wdra
    assert options.wasp_partition_regs is None

    for loop_count in (0, 1, 2):
        options = backend.parse_options({})
        metadata = {}
        wasp.configure_wasp(
            request_module(tmp_path, backend, loop_count), metadata, options
        )
        assert metadata["wasp_enabled"] == bool(loop_count)
        assert metadata["wasp_wdra"] == bool(loop_count)


@pytest.mark.parametrize("waves", [
    None, 12, (), (4,), (1, 1, 1, 1, 1), (0, 4), (-2, 4), (3, 4),
    (True, 4), (4.0, 4), (16, 16), (4, 2, 4), (2, 4, 4, 4),
])
def test_invalid_partition_warps(backend, waves):
    with pytest.raises(ValueError):
        backend.parse_options({
            "wasp_wdra": False,
            "wasp_partition_warps": waves,
        })


@pytest.mark.parametrize("waves", [
    (2, 2), (4, 4), (2, 2, 2), (4, 4, 4), (2, 2, 2, 2),
    (4, 4, 4, 4), (1, 1), (1, 4, 4), (1, 8), (2, 2, 4, 4),
])
def test_partition_tuple_contract(backend, waves):
    options = backend.parse_options({
        "num_warps": 8,
        "wasp_wdra": False,
        "wasp_partition_warps": list(waves),
    })
    assert options.wasp_partition_warps == waves
    assert options.hash() == backend.parse_options({
        "num_warps": 8,
        "wasp_wdra": False,
        "wasp_partition_warps": waves,
    }).hash()


def test_removed_and_unknown_legacy_options(backend):
    with pytest.raises(ValueError, match="was removed"):
        backend.parse_options({"wasp_total_num_warps": 12})
    with pytest.raises(ValueError, match="was removed"):
        JITFunction._pack_args(
            SimpleNamespace(params=[]), backend,
            {"wasp_total_num_warps": 12}, {}, [], None,
        )
    for name in (
        "wasp_enabled", "wdra_enabled", "wasp_total_warps",
        "wasp_consumer_pingpang",
    ):
        with pytest.raises(KeyError, match="unrecognised"):
            JITFunction._pack_args(
                SimpleNamespace(params=[]), backend,
                {name: True}, {}, [], None,
            )


def test_explicit_register_quota_contract(backend):
    with pytest.raises(ValueError, match="conflicts"):
        backend.parse_options({
            "wasp_wdra": False,
            "wasp_partition_regs": (88, 144, 140),
        })
    for regs in ((), (88, 144), (True, 144, 140), (-4, 144, 140),
                 (8.5, 144, 140)):
        with pytest.raises(ValueError):
            backend.parse_options({"wasp_partition_regs": regs})
    assert backend.parse_options({
        "wasp_partition_regs": [88, 144, 140],
    }).wasp_partition_regs == (88, 144, 140)


@pytest.mark.parametrize("requested,effective", [
    ((88, 144, 140), (88, 144, 140)),
    ((88, 88, 144, 140), (92, 88, 144, 140)),
    ((88, 140), (92, 140)),
    ((88, 144, 144), (96, 144, 144)),
    ((256, 8, 4), (256, 16, 4)),
    ((256, 80, 80, 76), (256, 84, 80, 76)),
    ((252, 4, 4, 4), (256, 8, 4, 4)),
    ((80, 96, 144, 144), (80, 96, 144, 144)),
    ((85, 141, 139), (88, 144, 140)),
    ((4, 256, 244), (4, 256, 244)),
    ((4, 4, 256), (4, 4, 256)),
])
def test_register_quota_normalization(requested, effective):
    assert wasp.normalize_regs(requested, "gfx946") == effective
    assert wasp.normalize_regs(effective, "gfx946") == effective


@pytest.mark.parametrize("requested", [
    (256, 256, 4), (260, 4), (256, 256, 256, 256),
])
def test_register_quota_capacity(requested):
    with pytest.raises(ValueError):
        wasp.normalize_regs(requested, "gfx946")


@pytest.mark.parametrize("arch", ["gfx946", "gfx938", "unknown"])
def test_register_quota_capacity_defaults_to_512(arch):
    assert wasp.normalize_regs((256, 256), arch) == (256, 256)
    with pytest.raises(ValueError, match="budget"):
        wasp.normalize_regs((256, 256, 4), arch)


def test_plain_gluon_and_explicit_quota_validation(tmp_path, backend):
    options = backend.parse_options({})
    metadata = {}
    backend.gluon_to_ttgir(
        request_module(tmp_path, backend, 0), metadata, options
    )
    assert not metadata["wasp_enabled"]
    assert not metadata["wasp_wdra"]

    with pytest.raises(ValueError, match="requires a warp_specialize"):
        wasp.configure_wasp(
            request_module(tmp_path, backend, 0), {},
            backend.parse_options({
                "wasp_partition_regs": (88, 144, 140),
            }),
        )


def test_compilation_options_remain_unchanged(tmp_path, backend, monkeypatch):
    from triton.backends.compiler import Language

    options = backend.parse_options({})
    options_hash = options.hash()
    observed = []

    def make_ttgir(module, metadata, current_options):
        wasp.configure_wasp(module, metadata, current_options)
        assert current_options is options
        observed.append(metadata["wasp_wdra"])
        return module

    def make_llir(module, metadata, current_options):
        assert current_options is options
        observed.append(metadata["wasp_wdra"])
        return module

    monkeypatch.setattr(backend, "make_ttgir", make_ttgir)
    monkeypatch.setattr(backend, "make_llir", make_llir)
    for loop_count in (0, 1):
        stages, metadata = {}, {}
        backend.add_stages(stages, options, Language.TRITON)
        module = stages["ttgir"](request_module(tmp_path, backend, loop_count),
                                 metadata)
        stages["llir"](module, metadata)
        assert options.wasp_wdra is True
        assert options.hash() == options_hash
    assert observed == [False, False, True, True]


def test_wdra_explicitly_disabled(tmp_path, backend):
    options = backend.parse_options({"wasp_wdra": False})
    metadata = {}
    wasp.configure_wasp(
        request_module(tmp_path, backend, 1), metadata, options
    )
    assert metadata["wasp_enabled"]
    assert not options.wasp_wdra
    assert not metadata["wasp_wdra"]


def test_clang_flags_follow_wasp_request(tmp_path, backend):
    for loop_count in (0, 1):
        options = backend.parse_options({})
        metadata = {}
        wasp.configure_wasp(
            request_module(tmp_path, backend, loop_count), metadata, options
        )
        args = backend._get_clang_args(metadata, options)
        assert (
            "-mllvm=-vgpr-greedy-alloc-mode=local-wave" in args
        ) == bool(loop_count)


def test_wdra_clang_flags_use_compilation_metadata(backend, monkeypatch):
    monkeypatch.setenv("PMD_PATH", "/test/pmd")
    options = backend.parse_options({})
    for metadata in ({}, {"wasp_wdra": False}, {"wasp_wdra": True}):
        enabled = metadata.get("wasp_wdra", False)
        args = backend._get_clang_args(metadata, options)
        assert (
            "-mllvm=-vgpr-greedy-alloc-mode=local-wave" in args
        ) == enabled
        assert (
            "-mllvm=-turn-off-wdra-trap-handler=true" in args
        ) == enabled
        if not enabled:
            assert wasp.check_and_adjust_wasp_wdra_regs(
                "", "", metadata, options
            ) is None
    assert options.wasp_wdra is True


def test_prepare_wasp_split_plan():
    repo = Path(__file__).resolve().parents[3]
    module = parse_module(
        repo / "test/TritonGPU/hcu/Inputs/hcu-gemm-wasp-wdra-pre.mlir"
    )
    manager = ir.pass_manager(module.context)
    hcu.passes.ttgpuir.add_prepare_wasp_split_plan(manager, 2)
    manager.run(module, "test_prepare_wasp_split_plan")
    result = str(module)
    assert "hcu.wasp_split = array<i32: 0, 2, 0>" in result
    assert "hcu.wasp_split_policy = 2 : i32" in result
    assert "hcu.wdra_split" not in result


@pytest.fixture
def empty_module(tmp_path):
    path = tmp_path / "empty.ttgir"
    path.write_text("""module attributes {
        "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32,
        ttg.target = "hip:gfx946", "ttg.threads-per-warp" = 64 : i32
    } {}""")
    return parse_module(path)


@pytest.mark.parametrize("wdra", [False, True])
@pytest.mark.parametrize("waves", [None, (), (4, 2, 2), (8, 8, 8)])
def test_missing_or_invalid_topology_rejected(
        empty_module, wdra, waves, capfd):
    if waves is not None:
        empty_module.set_attr(
            "hcu.wasp_partition_warps",
            ir.builder(empty_module.context).get_dense_i32_array_attr(waves),
        )
    manager = ir.pass_manager(empty_module.context)
    passes.ttgpuir.add_warp_specialize_hcu(manager, 2, wdra)
    with pytest.raises(RuntimeError):
        manager.run(empty_module, "test_invalid_wasp_topology")
    assert "missing or invalid hcu.wasp_partition_warps" in capfd.readouterr().err


def partition_module(tmp_path, waves=(4, 4, 4)):
    path = tmp_path / "partitions.mlir"
    partitions = "\n".join(
        f"partition{index}() num_warps({count}) {{ ttg.warp_return }}"
        for index, count in enumerate(waves)
    )
    path.write_text("""module attributes {
      "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32,
      ttg.target = "hip:gfx946", "ttg.threads-per-warp" = 64 : i32
    } {
      tt.func @test() {
        ttg.warp_specialize()
        default { ttg.warp_yield }
        """ + partitions + """
        : () -> ()
        tt.return
      }
    }""")
    return parse_module(path)


@pytest.mark.parametrize("actual,requested", [
    ((2, 2, 2, 2), (4, 4)),
    ((4, 4), (2, 2, 2, 2)),
    ((2, 2, 2, 2), (2, 2, 2, 2)),
    ((4, 4), (4, 4)),
])
def test_direct_ttgir_checks_each_partition_not_total(
        tmp_path, actual, requested):
    module = partition_module(tmp_path, actual)
    builder = ir.builder(module.context)
    module.set_attr(
        "ttg.total-num-warps", builder.get_int32_attr(sum(actual)))
    module.set_attr(
        "hcu.wasp_partition_warps",
        builder.get_dense_i32_array_attr(actual))
    options = HIPBackend(GPUTarget("hcu", "gfx946", 64)).parse_options({
        "wasp_partition_warps": requested, "wasp_wdra": False,
    })
    metadata = {}
    if actual != requested:
        original = str(module)
        with pytest.raises(ValueError, match="do not match wasp_partition_warps"):
            wasp.configure_partitions(module, metadata, options)
        assert str(module) == original
        assert metadata == {}
    else:
        wasp.configure_partitions(module, metadata, options)
        assert metadata["wasp_enabled"]
        assert not metadata["wasp_wdra"]


@pytest.mark.parametrize(
    "explicit,with_tuple", [(False, True), (True, True), (True, False)]
)
def test_partition_pass_uses_tuple_without_fallback(
        tmp_path, capfd, explicit, with_tuple):
    module = partition_module(tmp_path)
    builder = ir.builder(module.context)
    if explicit:
        module.set_attr(
            "hcu.wasp_explicit_partitions", builder.get_bool_attr(True))
    if with_tuple:
        module.set_attr(
            "hcu.wasp_partition_warps",
            builder.get_dense_i32_array_attr([2, 2, 2]))
    manager = ir.pass_manager(module.context)
    hcu.passes.ttgpuir.add_optimize_partition_warps(manager, False)
    if explicit:
        with pytest.raises(RuntimeError):
            manager.run(module, "test_partition_tuple")
        expected = (
            "do not match wasp_partition_warps" if with_tuple else
            "missing or invalid hcu.wasp_partition_warps"
        )
        assert expected in capfd.readouterr().err
        return
    manager.run(module, "test_partition_tuple")
    assert module.get_int_attr("ttg.total-num-warps") == 6
    assert "warpGroupStartIds = array<i32: 0, 2, 4>" in str(module)


@pytest.mark.parametrize("waves", [
    (0, 1, 1), (2, 4, 8), (8, 2, 2), (8, 8, 8), (4, 2, 2), (8, 4, 4),
])
def test_partition_pass_rejects_out_of_scope_waves(tmp_path, capfd, waves):
    module = partition_module(tmp_path)
    module.set_attr(
        "hcu.wasp_partition_warps",
        ir.builder(module.context).get_dense_i32_array_attr(waves))
    manager = ir.pass_manager(module.context)
    hcu.passes.ttgpuir.add_optimize_partition_warps(manager, False)
    with pytest.raises(RuntimeError):
        manager.run(module, "test_bounded_partition_tuple")
    assert "missing or invalid hcu.wasp_partition_warps" in capfd.readouterr().err


@pytest.mark.parametrize("waves", [(2, 2, 2), (4, 8)])
def test_partition_pass_rejects_non_four_wave_wdra(tmp_path, capfd, waves):
    module = partition_module(tmp_path, waves)
    module.set_attr(
        "hcu.wasp_partition_warps",
        ir.builder(module.context).get_dense_i32_array_attr(waves))
    manager = ir.pass_manager(module.context)
    hcu.passes.ttgpuir.add_optimize_partition_warps(manager, True)
    with pytest.raises(RuntimeError):
        manager.run(module, "test_two_wave_wdra")
    assert "HCU WDRA requires 4 waves per partition" in capfd.readouterr().err


@pytest.mark.parametrize("waves", [
    (1, 4, 4), (1, 8), (2, 2, 4, 4), (1, 1),
])
def test_mixed_partition_starts(tmp_path, waves):
    module = partition_module(tmp_path, waves)
    module.set_attr(
        "hcu.wasp_partition_warps",
        ir.builder(module.context).get_dense_i32_array_attr(waves))
    manager = ir.pass_manager(module.context)
    hcu.passes.ttgpuir.add_optimize_partition_warps(manager, False)
    manager.run(module, "test_mixed_partition_starts")
    starts = ", ".join(str(sum(waves[:index]))
                       for index in range(len(waves)))
    assert f"warpGroupStartIds = array<i32: {starts}>" in str(module)
    assert module.get_int_attr("ttg.total-num-warps") == sum(waves)


@pytest.mark.parametrize("waves,extent", [
    ((2, 2, 2), 64), ((2, 2, 2, 2), 64), ((4, 4, 4, 4), 64),
    ((4, 4, 4), 64), ((4, 4), 16), ((2, 2), 64),
    ((2, 2, 2), 16), ((4, 4, 4), 16),
    ((2, 2, 2, 2), 16), ((4, 4, 4, 4), 16),
])
def test_early_budget_plan(tmp_path, capfd, backend, waves, extent):
    partition_kind = len(waves) - 2
    path = tmp_path / "plan.mlir"
    path.write_text(f"""module {{
      tt.func @test(%lo: index, %hi: index, %step: index,
                   %a: tensor<{extent}x32xf16>, %b: tensor<32x{extent}xf16>,
                   %c: tensor<{extent}x{extent}xf32>) {{
        scf.for %i = %lo to %hi step %step {{
          %d = tt.dot %a, %b, %c : tensor<{extent}x32xf16> *
               tensor<32x{extent}xf16> -> tensor<{extent}x{extent}xf32>
          scf.yield
        }} {{tt.warp_specialize}}
        tt.return
      }}
    }}""")
    module = parse_module(path, backend)
    options = backend.parse_options({
        "num_warps": 4,
        "wasp_wdra": False,
        "num_stages": 2,
        "wasp_partition_warps": waves,
    })
    wasp.configure_wasp(module, {}, options)
    manager = ir.pass_manager(module.context)
    hcu.passes.ttgpuir.add_prepare_wasp_split_plan(manager, 2)
    if partition_kind != 0 and extent == 16:
        with pytest.raises(RuntimeError):
            manager.run(module, "test_unsplittable_explicit_plan")
        assert "CTA tile cannot be split" in capfd.readouterr().err
        assert (
            "hcu.wasp_partition_warps = array<i32: "
            + ", ".join(map(str, waves)) + ">"
        ) in str(module)
        return

    manager.run(module, "test_early_budget_plan")
    result = str(module)
    assert (
        "hcu.wasp_partition_warps = array<i32: "
        + ", ".join(map(str, waves)) + ">"
    ) in result
    assert "hcu.wasp_topo" not in result
    assert ("hcu.wasp_split =" in result) == (partition_kind != 0)


@pytest.mark.parametrize("wdra", [False, True])
def test_supported_partition_space(backend, wdra):
    accepted = set()
    for count in (2, 3, 4):
        for waves in product((1, 2, 4, 8), repeat=count):
            try:
                backend.parse_options({
                    "wasp_wdra": wdra,
                    "wasp_partition_warps": waves,
                })
            except ValueError:
                continue
            accepted.add(waves)

    sizes = (4,) if wdra else (1, 2, 4, 8)
    expected = set()
    for producers, consumers in ((1, 1), (1, 2), (2, 2)):
        for producer_waves, consumer_waves in product(sizes, repeat=2):
            waves = ((producer_waves,) * producers
                     + (consumer_waves,) * consumers)
            if consumer_waves >= producer_waves and sum(waves) <= 16:
                expected.add(waves)
    assert accepted == expected


def feedback_llir(regs):
    padded = tuple(regs) + (0,) * (4 - len(regs))
    dispatch = "\n".join(
        f"    i32 {wave}, label %part{wave // 4}"
        for wave in range(4 * len(regs))
    )
    blocks = "\n".join(
        f"part{index}:\n"
        f"  call void @llvm.hcu.s.set.vgpr.size(i16 {quota})\n"
        "  br label %exit"
        for index, quota in reversed(list(enumerate(regs)))
    )
    init_args = ", ".join(f"i16 {quota}" for quota in padded)
    return f"""define amdgpu_kernel void @kernel() {{
  call void @llvm.hcu.wdra.init({init_args})
  %wave = call i32 (...) @llvm.hcu.get.wave.id()
  switch i32 %wave, label %exit [
{dispatch}
  ]
{blocks}
exit:
  ret void
}}
declare void @llvm.hcu.wdra.init(i16, i16, i16, i16)
declare void @llvm.hcu.s.set.vgpr.size(i16)
"""


def feedback_asm(available, required, spilling=()):
    spill_flags = ", ".join(
        "true" if index in spilling else "false"
        for index in range(len(available))
    )
    required_values = ", ".join(map(str, required))
    available_values = ", ".join(map(str, available))
    return (
        f"; BranchSpillInfo: ({spill_flags})\n"
        f"; BranchRealOrSuggestedVgprs: ({required_values})\n"
        f"; BranchAvailableVgprs: ({available_values})\n"
    )


def partition_feedback(required, spilling=(0,), available=None):
    available = required if available is None else available
    return {
        index: {
            "required_vgprs": demand,
            "vgpr_spill_count": int(index in spilling),
            "available_vgprs": available[index],
        }
        for index, demand in enumerate(required)
    }


@pytest.mark.parametrize("assembly", [
    "; BranchSpillInfo: (false, true)",
    "; BranchSpillInfo: (false, 1)\n"
    "; BranchRealOrSuggestedVgprs: (8, 16)\n"
    "; BranchAvailableVgprs: (8, 16)\n",
    "; BranchSpillInfo: (false, false)\n"
    "; BranchRealOrSuggestedVgprs: (8, -1)\n"
    "; BranchAvailableVgprs: (8, 16)\n",
    "; BranchSpillInfo: (false, false)\n"
    "; BranchRealOrSuggestedVgprs: (8, 16)\n"
    "; BranchAvailableVgprs: (8)\n",
    "; BranchSpillInfo: (false, false)\n"
    "; BranchRealOrSuggestedVgprs: (8, 16)\n"
    "; BranchAvailableVgprs: (8, 16)\n" * 2,
])
def test_malformed_backend_partition_feedback(assembly):
    with pytest.raises(RuntimeError, match="backend partition register feedback"):
        wasp.read_partition_registers(assembly)


def quotas_from_llir(src, require_init=True):
    match = re.search(
        r"@llvm\.hcu\.wdra\.init\(([^)]*)\)", src)
    if not match:
        assert not require_init
        return ()
    values = tuple(map(int, re.findall(r"i16\s+(\d+)", match[1])))
    return tuple(value for value in values if value)


@pytest.mark.parametrize("regs,required,spilling", [
    ((88, 144, 140), (92, 148, 144), (0, 1)),
    ((88, 144), (92, 148), (0,)),
])
def test_backend_feedback_adjusts_spilling_partitions(
        backend, regs, required, spilling):
    assembly = feedback_asm(regs, required, spilling)
    feedback = wasp.read_partition_registers(assembly)
    assert tuple(feedback[index]["available_vgprs"]
                 for index in range(len(regs))) == regs
    assert tuple(feedback[index]["required_vgprs"]
                 for index in range(len(regs))) == required
    assert tuple(index for index, entry in feedback.items()
                 if entry["vgpr_spill_count"]) == spilling

    metadata = {"wasp_wdra": True}
    options = backend.parse_options({
        "wasp_partition_warps": (4,) * len(regs),
    })
    adjusted = wasp.check_and_adjust_wasp_wdra_regs(
        assembly, feedback_llir(regs), metadata, options)
    assert adjusted is not None
    assert adjusted != regs
    assert wasp.normalize_regs(adjusted, "gfx946") == adjusted
    assert all(quota >= demand
               for quota, demand in zip(adjusted, required))
    assert metadata["wasp_partition_regs"] == regs
    assert metadata["wasp_partition_regs_actual"] == required


def test_backend_feedback_must_match_llir_quotas(backend):
    options = backend.parse_options({
        "wasp_partition_warps": (4, 4, 4),
    })
    assembly = feedback_asm((92, 148, 144), (92, 148, 144))
    with pytest.raises(RuntimeError, match="BranchAvailableVgprs"):
        wasp.check_and_adjust_wasp_wdra_regs(
            assembly, feedback_llir((88, 144, 140)),
            {"wasp_wdra": True}, options)


@pytest.mark.parametrize("regs,required,spilling,expected", [
    ((16, 124, 124), (2, 228, 228), (1, 2), (32, 236, 236)),
    ((4, 4, 248, 256), (1, 1, 256, 243), (2,), (8, 4, 256, 244)),
])
def test_backend_feedback_examples(
        backend, regs, required, spilling, expected):
    assembly = feedback_asm(regs, required, spilling)
    feedback = wasp.read_partition_registers(assembly)
    assert tuple(feedback[index]["required_vgprs"]
                 for index in range(len(regs))) == required
    assert tuple(feedback[index]["available_vgprs"]
                 for index in range(len(regs))) == regs
    assert tuple(index for index, entry in feedback.items()
                 if entry["vgpr_spill_count"]) == spilling

    options = backend.parse_options({
        "wasp_partition_warps": (4,) * len(regs),
    })
    metadata = {"wasp_wdra": True}
    assert wasp.check_and_adjust_wasp_wdra_regs(
        assembly, feedback_llir(regs), metadata, options) == expected
    assert metadata["wasp_partition_regs_actual"] == required


def test_backend_feedback_no_spill_and_consistency(backend):
    regs, required = (32, 236, 236), (2, 231, 229)
    options = backend.parse_options({})
    metadata = {"wasp_wdra": True}
    assembly = feedback_asm(regs, required)
    assert wasp.check_and_adjust_wasp_wdra_regs(
        assembly, feedback_llir(regs), metadata, options) is None
    assert metadata["wasp_partition_regs"] == regs
    assert metadata["wasp_partition_regs_actual"] == required
    with pytest.raises(RuntimeError, match="BranchAvailableVgprs"):
        wasp.check_and_adjust_wasp_wdra_regs(
            assembly, feedback_llir((16, 244, 244)), metadata, options)
    with pytest.raises(RuntimeError, match="no corresponding spilling partition"):
        wasp.check_and_adjust_wasp_wdra_regs(
            assembly + ".vgpr_spill_count: 1",
            feedback_llir(regs), metadata, options)
    with pytest.raises(RuntimeError, match="Invalid or incomplete"):
        wasp.check_and_adjust_wasp_wdra_regs(
            feedback_asm((4, 252), (1, 240)),
            feedback_llir(regs), metadata, options)
    assert wasp.read_partition_registers(".vgpr_spill_count: 0") is None


@pytest.mark.parametrize("spill_field", [
    ".sgpr_spill_count: 1",
    "NumSgprSpills: 1",
    "NumSgprSpills = 1",
])
def test_sgpr_spills_are_not_retried_as_vgpr_spills(backend, spill_field):
    with pytest.raises(RuntimeError, match="SGPR spills"):
        wasp.check_and_adjust_wasp_wdra_regs(
            spill_field + "\n" + feedback_asm(
                (88, 144, 140), (92, 148, 144), (0,)),
            feedback_llir((88, 144, 140)),
            {"wasp_wdra": True},
            backend.parse_options({}),
        )


@pytest.mark.parametrize("demand", [
    {0: 88, 1: 144, 2: 140},
    partition_feedback((88,)),
    partition_feedback((88, -1, 140)),
    partition_feedback((88, 144, 140, 20)),
    {**partition_feedback((88, 144, 140)),
     0: {"required_vgprs": 88}},
    {**partition_feedback((88, 144, 140)),
     0: {"required_vgprs": 88, "vgpr_spill_count": -1}},
    {**partition_feedback((88, 144, 140)),
     0: {"required_vgprs": 88, "vgpr_spill_count": True}},
    [],
])
def test_invalid_feedback(backend, monkeypatch, demand):
    monkeypatch.setattr(wasp, "read_partition_registers", lambda _: demand)
    with pytest.raises(RuntimeError, match="Invalid or incomplete"):
        wasp.check_and_adjust_wasp_wdra_regs(
            ".vgpr_spill_count: 1",
            feedback_llir((88, 144, 140)),
            {"wasp_wdra": True},
            backend.parse_options({}),
        )


def _mock_assembler(monkeypatch, feedback_for_attempt):
    from triton.backends.hcu import compiler

    compiled_sources = []
    monkeypatch.setattr(
        HIPBackend, "path_to_rocm_clang", staticmethod(lambda: "/test/clang"))
    monkeypatch.setattr(
        HIPBackend, "_get_clang_args",
        staticmethod(lambda metadata, options: []))

    def run(command, **kwargs):
        llir_path = Path(command[1])
        asm_path = Path(command[command.index("-o") + 1])
        src = llir_path.read_text()
        attempt = len(compiled_sources)
        compiled_sources.append(src)
        available = quotas_from_llir(src, require_init=False)
        asm_path.write_text(feedback_for_attempt(attempt, available))
        return SimpleNamespace(stdout="", stderr="")

    monkeypatch.setattr(compiler.subprocess, "run", run)
    return compiled_sources


def test_explicit_spill_without_demand_does_not_retry(
        backend, monkeypatch):
    regs = (88, 144, 140)
    options = backend.parse_options({"wasp_partition_regs": regs})
    metadata = {
        "wasp_enabled": True,
        "wasp_wdra": True,
        "wasp_partition_regs": regs,
    }
    monkeypatch.setattr(wasp, "read_partition_registers", lambda _: None)
    compiled = _mock_assembler(
        monkeypatch, lambda attempt, available: ".vgpr_spill_count: 1")
    with pytest.raises(RuntimeError, match="per-partition register-demand feedback"):
        backend.make_amdgcn(feedback_llir(regs), metadata, options)
    assert len(compiled) == 1
    assert options.wasp_partition_regs == regs
    assert metadata["wasp_partition_regs"] == regs
    assert "wasp_partition_regs_actual" not in metadata


@pytest.mark.parametrize("regs,demand", [
    ((88, 208, 208), (96, 196, 200)),
    ((64, 80, 184, 184), (72, 88, 172, 176)),
])
def test_feedback_redistributes_from_demand_when_budget_is_full(
        backend, monkeypatch, regs, demand):
    metadata = {"wasp_wdra": True, "wasp_partition_regs": regs}
    monkeypatch.setattr(
        wasp, "read_partition_registers",
        lambda _: partition_feedback(demand, available=regs),
    )
    options = backend.parse_options({
        "wasp_partition_warps": (4,) * len(regs),
    })
    adjusted = wasp.check_and_adjust_wasp_wdra_regs(
        ".vgpr_spill_count: 1", feedback_llir(regs), metadata, options)
    assert sum(adjusted) == sum(regs)
    assert all(quota >= needed for quota, needed in zip(adjusted, demand))
    assert wasp.normalize_regs(adjusted, "gfx946") == adjusted
    assert any(new < old for new, old in zip(adjusted, regs))
    metadata["wasp_partition_regs"] = adjusted
    assert wasp.check_and_adjust_wasp_wdra_regs(
        ".vgpr_spill_count: 0", feedback_llir(adjusted), metadata,
        options) is None


@pytest.mark.parametrize("spill_field", [
    ".vgpr_spill_count: 1", "NumVgprSpills: 1", "NumVgprSpills = 1",
])
def test_spill_with_underestimated_demand_gets_margin(
        backend, monkeypatch, spill_field):
    regs = (88, 144, 140)
    demand = (80, 140, 140)
    monkeypatch.setattr(
        wasp, "read_partition_registers",
        lambda _: partition_feedback(demand, available=regs),
    )
    metadata = {"wasp_wdra": True}
    adjusted = wasp.check_and_adjust_wasp_wdra_regs(
        spill_field, feedback_llir(regs), metadata,
        backend.parse_options({}))
    assert adjusted == (88, 208, 208)
    assert metadata["wasp_partition_regs_actual"] == demand


@pytest.mark.parametrize("regs,required,spilling,expected", [
    ((96, 192, 216), (96, 196, 204), (1,), (96, 204, 204)),
    ((88, 144, 140), (92, 144, 140), (0,), (100, 204, 200)),
    ((88, 144, 140), (88, 152, 140), (1,), (148, 160, 196)),
    ((88, 144, 140), (88, 144, 140), (0, 2), (96, 248, 148)),
    ((88, 200, 204), (88, 200, 204), (0, 1, 2), (92, 204, 208)),
    ((256, 64, 64), (256, 64, 68), (2,), (256, 172, 76)),
    ((252, 120, 120), (252, 120, 120), (0,), (256, 124, 124)),
    ((88, 144, 140), (88, 144, 140), (0, 1, 2), (96, 152, 148)),
    ((88, 208, 208), (96, 196, 200), (0,), (104, 200, 200)),
    ((88, 208, 208), (80, 212, 212), (0,), (80, 212, 212)),
    ((88, 144, 140), (0, 0, 0), (0,), (12, 248, 244)),
    ((88, 144, 140), (85, 141, 139), (0,), (96, 208, 200)),
])
def test_spill_allocation_priorities(
        backend, monkeypatch, regs, required, spilling, expected):
    monkeypatch.setattr(
        wasp, "read_partition_registers",
        lambda _: partition_feedback(
            required, spilling=spilling, available=regs),
    )
    options = backend.parse_options({
        "wasp_partition_warps": (4,) * len(regs),
    })
    adjusted = wasp.check_and_adjust_wasp_wdra_regs(
        ".vgpr_spill_count: 1", feedback_llir(regs),
        {"wasp_wdra": True}, options)
    assert adjusted == expected
    assert wasp.normalize_regs(adjusted, options.arch) == adjusted
    assert all(quota >= needed
               for quota, needed in zip(adjusted, required))
    for index in spilling:
        baseline = max(4, (required[index] + 3) // 4 * 4)
        assert adjusted[index] <= baseline + 8


@pytest.mark.parametrize("regs,required,spilling,message", [
    ((88, 208, 208), (88, 208, 208), (0,), "unchanged quotas"),
    ((88, 208, 208), (88, 208, 208), (), "no corresponding spilling partition"),
    ((88, 208, 208), (96, 208, 208), (0,), "budget"),
    ((88, 208, 208), (260, 100, 100), (0,), "per-partition limits"),
])
def test_spill_allocation_rejects_unusable_feedback(
        backend, monkeypatch, regs, required, spilling, message):
    monkeypatch.setattr(
        wasp, "read_partition_registers",
        lambda _: partition_feedback(
            required, spilling=spilling, available=regs),
    )
    with pytest.raises((RuntimeError, ValueError), match=message):
        wasp.check_and_adjust_wasp_wdra_regs(
            ".vgpr_spill_count: 1", feedback_llir(regs),
            {"wasp_wdra": True}, backend.parse_options({}))


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("adjustments,final_spill", [
    (1, False),
    (2, False),
    (2, True),
])
def test_make_amdgcn_retries_wdra_spills(
        backend, monkeypatch, explicit, adjustments, final_spill):
    initial_regs = (88, 144, 140)
    options = backend.parse_options({
        "wasp_partition_regs": initial_regs if explicit else None,
    })
    metadata = {
        "wasp_enabled": True,
        "wasp_wdra": True,
        "wasp_partition_regs": initial_regs,
    }
    demands = [
        (92, 148, 144),
        (100, 156, 152),
        (104, 160, 156),
    ]
    spilling_runs = adjustments + int(final_spill)

    def compile_once(attempt, available):
        if attempt < spilling_runs:
            return feedback_asm(available, demands[attempt], (0, 1))
        return feedback_asm(available, available)

    compiled = _mock_assembler(monkeypatch, compile_once)
    src = feedback_llir(initial_regs)
    if final_spill:
        with pytest.raises(RuntimeError, match="after 2 adjustments"):
            backend.make_amdgcn(src, metadata, options)
    else:
        result = backend.make_amdgcn(src, metadata, options)
        assert "BranchSpillInfo" in result

    assert len(compiled) == adjustments + 1
    assert quotas_from_llir(compiled[0]) == initial_regs
    for previous, current in zip(compiled, compiled[1:]):
        assert quotas_from_llir(previous) != quotas_from_llir(current)
        assert "@llvm.hcu.wdra.init(" in current
        for index, quota in enumerate(quotas_from_llir(current)):
            assert (
                f"part{index}:\n"
                f"  call void @llvm.hcu.s.set.vgpr.size(i16 {quota})"
            ) in current
    assert options.wasp_partition_regs == (
        initial_regs if explicit else None)


def test_make_amdgcn_does_not_retry_without_spills(backend, monkeypatch):
    options = backend.parse_options({})
    metadata = {"wasp_enabled": True, "wasp_wdra": True}
    compiled = _mock_assembler(
        monkeypatch,
        lambda attempt, available: feedback_asm(available, available),
    )
    result = backend.make_amdgcn(
        feedback_llir((88, 144, 140)), metadata, options)
    assert "BranchSpillInfo" in result
    assert len(compiled) == 1
    assert "wasp_partition_regs_actual" in metadata


@pytest.mark.parametrize("requested", [None, (88, 144, 140)])
def test_no_spill_skips_quota_processing(backend, monkeypatch, requested):
    options = backend.parse_options({"wasp_partition_regs": requested})
    metadata = {"wasp_enabled": True, "wasp_wdra": True}
    if requested is not None:
        metadata["wasp_partition_regs"] = requested
    previous_metadata = metadata.copy()

    def unexpected_feedback(_):
        pytest.fail("No-spill compilation should not inspect partition feedback")

    monkeypatch.setattr(wasp, "read_partition_registers", unexpected_feedback)
    compiled = _mock_assembler(
        monkeypatch, lambda attempt, available: ".vgpr_spill_count: 0")
    backend.make_amdgcn(
        "define amdgpu_kernel void @kernel() { ret void }",
        metadata, options)
    assert len(compiled) == 1
    assert metadata == {**previous_metadata, "name": "kernel"}
    assert options.wasp_partition_regs == requested


@pytest.mark.parametrize("src,message", [
    (feedback_llir((88, 144, 140)) * 2, "exactly once"),
    (feedback_llir((88, 144, 140)).replace("i16 0)", "i16 4)"),
     "partition count"),
    (feedback_llir((85, 144, 140)), "unaligned"),
])
def test_spill_rejects_invalid_llir_quotas(backend, src, message):
    with pytest.raises(RuntimeError, match=message):
        wasp.check_and_adjust_wasp_wdra_regs(
            ".vgpr_spill_count: 1", src,
            {"wasp_wdra": True}, backend.parse_options({}))


def test_private_scratch_size_is_not_a_spill(backend):
    options = backend.parse_options({
        "wasp_partition_regs": (88, 144, 140),
    })
    metadata = {"wasp_wdra": True}
    assembly = (
        ".sgpr_spill_count: 0\n"
        ".vgpr_spill_count: 0\n"
        ".amdhsa_private_segment_fixed_size 16"
    )
    assert wasp.check_and_adjust_wasp_wdra_regs(
        assembly, "", metadata, options) is None
    with pytest.raises(RuntimeError, match="metadata is missing"):
        wasp.check_and_adjust_wasp_wdra_regs(
            ".amdhsa_private_segment_fixed_size 0",
            "", metadata, options)


@pytest.mark.parametrize("metadata", [{}, {"wasp_wdra": False}])
def test_make_amdgcn_skips_wdra_checks_when_disabled(
        backend, monkeypatch, metadata):
    compiled = _mock_assembler(
        monkeypatch, lambda attempt, available: "ordinary assembly")

    def unexpected_check(*args):
        pytest.fail("WDRA checker should not run when WDRA is disabled")

    monkeypatch.setattr(wasp, "check_and_adjust_wasp_wdra_regs",
                        unexpected_check)
    result = backend.make_amdgcn(
        "define amdgpu_kernel void @kernel() { ret void }",
        metadata, backend.parse_options({}))
    assert result == "ordinary assembly"
    assert len(compiled) == 1


def test_make_amdgcn_rejects_missing_wdra_init_on_spill(backend, monkeypatch):
    options = backend.parse_options({})
    metadata = {"wasp_enabled": True, "wasp_wdra": True}
    compiled = _mock_assembler(
        monkeypatch,
        lambda attempt, available: ".vgpr_spill_count: 1",
    )
    with pytest.raises(RuntimeError, match="wdra.init"):
        backend.make_amdgcn(
            "define amdgpu_kernel void @kernel() { ret void }",
            metadata, options)
    assert len(compiled) == 1


def explicit_register_module(tmp_path, requests, waves=(4, 4, 4, 4)):
    partitions = '\n'.join(f'partition{i}() num_warps({n}) {{ ttg.warp_return }}'
                           for i, n in enumerate(waves))
    regions = []
    for regs in requests:
        attr = (" attributes {requestedRegisters = array<i32: " +
                ", ".join(map(str, regs)) + ">}") if regs is not None else ""
        regions.append("ttg.warp_specialize()" + attr +
                       " default { ttg.warp_yield }\n" + partitions + " : () -> ()")
    path = tmp_path / "explicit-registers.mlir"
    path.write_text('''module attributes {
      "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32,
      ttg.target = "hip:gfx946", "ttg.threads-per-warp" = 64 : i32
    } { tt.func @test() {''' + '\n'.join(regions) + '''
      tt.return
    } }''')
    return parse_module(path)

@pytest.mark.parametrize("launch_regs", [None, (8, 8, 240, 240)])
def test_gluon_declared_registers_win_before_and_after_partition_pass(tmp_path, launch_regs):
    mod = explicit_register_module(tmp_path, [(8, 8, 240, 240)])
    opts = HIPBackend(GPUTarget("hcu", "gfx946", 64)).parse_options(
        {"wasp_partition_warps": (4, 4, 4, 4), "wasp_partition_regs": launch_regs})
    original_hash = opts.hash()
    metadata = {}
    wasp.configure_wasp(mod, metadata, opts)
    assert metadata["wasp_partition_regs_requested"] == (8, 8, 240, 240)
    assert metadata["wasp_partition_regs_source"] == "warp_specialize"
    assert metadata["wasp_partition_regs"] == (8, 8, 240, 240)
    pm = ir.pass_manager(mod.context)
    hcu.passes.ttgpuir.add_optimize_partition_warps(pm, True)
    pm.run(mod, "test_explicit_register_source")
    wasp.configure_partitions(mod, metadata, opts)
    assert "hcu.wasp_partition_regs = array<i32: 8, 8, 240, 240>" in str(mod)
    assert opts.hash() == original_hash and opts.wasp_partition_regs == launch_regs

@pytest.mark.parametrize("launch_regs", [(16, 8, 232, 240), (8, 8, 236, 244)])
def test_gluon_launch_register_mismatch_rejected(tmp_path, launch_regs):
    mod = explicit_register_module(tmp_path, [(8, 8, 240, 240)])
    opts = HIPBackend(GPUTarget("hcu", "gfx946", 64)).parse_options(
        {"wasp_partition_warps": (4,) * 4, "wasp_partition_regs": launch_regs})
    with pytest.raises(ValueError, match="requestedRegisters=.*do not match wasp_partition_regs"):
        wasp.configure_wasp(mod, {}, opts)

@pytest.mark.parametrize("requests", [
    [(8, 8, 240, 240), (16, 8, 232, 240)], [(8, 8, 240, 240), None],
])
def test_gluon_regions_must_share_register_contract(tmp_path, requests):
    mod = explicit_register_module(tmp_path, requests)
    opts = HIPBackend(GPUTarget("hcu", "gfx946", 64)).parse_options({"wasp_partition_warps": (4,) * 4})
    with pytest.raises(ValueError, match="same requestedRegisters"):
        wasp.configure_wasp(mod, {}, opts)

def test_gluon_repeated_register_contract_is_valid(tmp_path):
    mod = explicit_register_module(tmp_path, [(8, 8, 240, 240)] * 2)
    opts = HIPBackend(GPUTarget("hcu", "gfx946", 64)).parse_options({"wasp_partition_warps": (4,) * 4})
    metadata = {}
    wasp.configure_wasp(mod, metadata, opts)
    assert metadata["wasp_partition_regs"] == (8, 8, 240, 240)

@pytest.mark.parametrize("regs", [(7, 7, 239, 239), (256, 256, 256, 256), (0, 8, 240, 240)])
def test_gluon_source_registers_obey_hardware_constraints(tmp_path, regs):
    mod = explicit_register_module(tmp_path, [regs])
    opts = HIPBackend(GPUTarget("hcu", "gfx946", 64)).parse_options({"wasp_partition_warps": (4,) * 4})
    metadata = {}
    if regs == (7, 7, 239, 239):
        wasp.configure_wasp(mod, metadata, opts)
        assert metadata["wasp_partition_regs_requested"] == regs
        assert metadata["wasp_partition_regs"] == (8, 8, 240, 240)
    else:
        with pytest.raises(ValueError):
            wasp.configure_wasp(mod, metadata, opts)

def test_gluon_without_request_keeps_launch_fallback(tmp_path):
    mod = explicit_register_module(tmp_path, [None])
    opts = HIPBackend(GPUTarget("hcu", "gfx946", 64)).parse_options(
        {"wasp_partition_warps": (4,) * 4, "wasp_partition_regs": (8, 8, 240, 240)})
    metadata = {}
    wasp.configure_wasp(mod, metadata, opts)
    mod.set_attr("ttg.total-num-warps", ir.builder(mod.context).get_int32_attr(16))
    wasp.configure_partitions(mod, metadata, opts)
    assert metadata["wasp_partition_regs_source"] == "launch"
    assert metadata["wasp_partition_regs"] == (8, 8, 240, 240)

def test_automatic_wasp_ignores_generated_requested_registers(tmp_path):
    mod = explicit_register_module(tmp_path, [(88, 88, 88, 88)])
    builder = ir.builder(mod.context)
    mod.set_attr("ttg.total-num-warps", builder.get_int32_attr(16))
    mod.set_attr("hcu.wasp_partition_regs", wasp._dense_i32_array_attr(mod.context, (32, 32, 224, 224)))
    opts = HIPBackend(GPUTarget("hcu", "gfx946", 64)).parse_options({"wasp_partition_warps": (4,) * 4})
    # Normal TL lowering configured WASP before it created these regions.
    metadata = {"wasp_enabled": True, "wasp_wdra": True}
    wasp.configure_partitions(mod, metadata, opts)
    assert metadata["wasp_partition_regs_source"] == "automatic"
    assert metadata["wasp_partition_regs_requested"] is None
    assert "hcu.wasp_partition_regs = array<i32: 32, 32, 224, 224>" in str(mod)

def test_gluon_register_hints_do_not_enable_wdra(tmp_path):
    mod = explicit_register_module(tmp_path, [(8, 8, 240, 240)])
    opts = HIPBackend(GPUTarget("hcu", "gfx946", 64)).parse_options(
        {"wasp_partition_warps": (4,) * 4, "wasp_wdra": False})
    metadata = {}
    wasp.configure_wasp(mod, metadata, opts)
    mod.set_attr("ttg.total-num-warps", ir.builder(mod.context).get_int32_attr(16))
    wasp.configure_partitions(mod, metadata, opts)
    assert not metadata["wasp_wdra"]
    assert "wasp_partition_regs" not in metadata


def test_wasp_wdra_partition_abarrier_supports_update_llir_regs(tmp_path):
    """WDRA partition 0 must keep a unique dispatch target with set_vgpr_size."""
    path = tmp_path / "wdra_ab.mlir"
    path.write_text("""module attributes {
      "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32,
      "ttg.total-num-warps" = 8 : i32,
      "ttg.threads-per-warp" = 64 : i32,
      hcu.wasp_partition_regs = array<i32: 64, 192>,
      ttg.target = "hip:gfx946"
    } {
      llvm.func @test() {
        ttg.warp_specialize() attributes {warpGroupStartIds = array<i32: 0, 4>}
        default { ttg.warp_yield }
        partition0() num_warps(4) {
          rocdl.s.barrier {hcu.partition_barrier}
          ttg.warp_return
        }
        partition1() num_warps(4) {
          rocdl.s.barrier {hcu.partition_barrier}
          ttg.warp_return
        }
        : () -> ()
        llvm.return
      }
    }""")
    from triton._C.libtriton import llvm as llvm_mod_api

    mod = parse_module(path)
    pm = ir.pass_manager(mod.context)
    hcu.passes.ttgpuir.add_warp_specialize_to_llvm(pm, "gfx946", True, True)
    pm.run(mod, "test_wdra_ab")
    llvm_ctx = llvm_mod_api.context()
    llir = str(llvm_mod_api.to_module(mod, llvm_ctx))
    updated = wasp.update_llir_regs(llir, (64, 192), (80, 176))
    assert "call void @llvm.hcu.wdra.init(i16 80, i16 176, i16 0, i16 0)" in updated
    assert "call void @llvm.hcu.s.set.vgpr.size(i16 80)" in updated
    assert "call void @llvm.hcu.s.set.vgpr.size(i16 176)" in updated


@pytest.mark.parametrize("disable_ebarrier", [True, False])
def test_wasp_membar_barriers_lower_while_user_barriers_stay_cta(tmp_path, disable_ebarrier):
    """Compiler ttg.barrier local lowers to abarrier/ebarrier; user barriers stay CTA."""
    path = tmp_path / "barrier_origin.mlir"
    path.write_text("""module attributes {
      "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32,
      "ttg.total-num-warps" = 8 : i32,
      "ttg.threads-per-warp" = 64 : i32,
      ttg.target = "hip:gfx946"
    } {
      tt.func public @test() {
        ttg.warp_specialize() attributes {warpGroupStartIds = array<i32: 0, 4>}
        default { ttg.warp_yield }
        partition0() num_warps(4) {
          ttg.barrier local
          ttg.barrier all
          gpu.barrier
          rocdl.s.barrier
          ttg.warp_return
        }
        partition1() num_warps(4) {
          ttg.barrier all
          gpu.barrier
          rocdl.s.barrier
          ttg.warp_return
        }
        : () -> ()
        tt.return
      }
    }""")
    mod = parse_module(path)
    pm = ir.pass_manager(mod.context)
    hcu.passes.ttgpuir.add_to_llvmir(pm, "gfx946", False)
    hcu.passes.ttgpuir.add_warp_specialize_to_llvm(pm, "gfx946", False, disable_ebarrier)
    pm.run(mod, "test_barrier_origin")
    out = str(mod)
    if disable_ebarrier:
        # Only partition0 had a compiler ttg.barrier local -> exactly 1 compiler AB.
        assert out.count("rocdl.hcu.s.abarrier.init") == 1
        assert out.count("rocdl.hcu.s.abarrier.arrive") == 1
        assert out.count("rocdl.hcu.s.abarrier.try.wait") == 1
        assert out.count("rocdl.hcu.s.abarrier.inv") == 1
    else:
        # Only partition0's compiler ttg.barrier local becomes a 4-wave ebarrier.
        assert out.count("rocdl.hcu.s.ebarrier.sync") >= 1
        import re
        assert len(re.findall(r"rocdl\.hcu\.s\.ebarrier\.sync\s+%\w+,\s*4\b", out)) == 1
        # Two user ttg.barrier(All) + two user rocdl.s.barrier stay whole-CTA rocdl.s.barrier.
        assert out.count("rocdl.s.barrier") == 4
    # Both user gpu.barrier ops stay as rocdl.barrier in both modes.
    assert out.count("rocdl.barrier") == 2
