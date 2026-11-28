"""WASP and WDRA option handling for the HCU backend."""

import re

from triton._C.libtriton import ir


def _has_attr(op, name):
    has_attr = getattr(op, "has_attr", None)
    if has_attr is not None:
        return has_attr(name)
    return name in str(op)


def _dense_i32_array_attr(context, values):
    builder = ir.builder(context)
    get_attr = getattr(builder, "get_dense_i32_array_attr", None)
    if get_attr is not None:
        return get_attr(values)
    return ir.make_attr(values, context)


def _get_dense_i32_array_attr(op, name):
    get_attr = getattr(op, "get_dense_i32_array_attr", None)
    if get_attr is not None:
        return get_attr(name)
    match = re.search(rf"{re.escape(name)}\s*=\s*array<i32:\s*([^>]*)>", str(op))
    if match is None:
        return None
    return [int(value.strip()) for value in match.group(1).split(",") if value.strip()]


def check_options(args):
    if type(args.get("wasp_wdra", True)) is not bool:
        raise ValueError("wasp_wdra must be a bool")
    waves = args.get("wasp_partition_warps", (4, 4, 4))
    if not isinstance(waves, (tuple, list)) or len(waves) not in (2, 3, 4):
        raise ValueError("wasp_partition_warps requires 2, 3, or 4 partition sizes")
    if any(type(value) is not int or value not in (1, 2, 4, 8)
           for value in waves):
        raise ValueError("WASP requires 1, 2, 4, or 8 waves per partition")
    if sum(waves) > 16:
        raise ValueError("WASP requires at most 16 total waves")
    producers = 2 if len(waves) == 4 else 1
    if len(set(waves[:producers])) != 1 or len(set(waves[producers:])) != 1:
        raise ValueError("WASP partitions of the same role must have equal wave counts")
    if waves[producers] < waves[0]:
        raise ValueError("WASP requires Consumer waves >= Producer waves per partition")
    if args.get("wasp_wdra", True) and any(value != 4 for value in waves):
        raise ValueError("HCU WDRA requires 4 waves per partition")
    args["wasp_partition_warps"] = tuple(waves)
    regs = args.get("wasp_partition_regs")
    if regs is not None:
        if not args.get("wasp_wdra", True):
            raise ValueError("wasp_partition_regs conflicts with wasp_wdra=False")
        if not isinstance(regs, (tuple, list)) or len(regs) != len(waves):
            raise ValueError(f"wasp_partition_regs requires {len(waves)} partition quotas")
        if any(type(value) is not int or value <= 0 for value in regs):
            raise ValueError("wasp_partition_regs must contain positive integers")
        args["wasp_partition_regs"] = tuple(regs)


def _explicit_partition_regs(mod):
    requests = []

    def visit(op):
        if op.get_name() != "ttg.warp_specialize":
            return
        regs = _get_dense_i32_array_attr(op, "requestedRegisters")
        if regs is not None:
            waves = _get_dense_i32_array_attr(op, "partitionNumWarps")
            if waves is None or len(regs) != len(waves):
                raise ValueError(
                    "warp_specialize requestedRegisters must match its partition count")
            regs = tuple(regs)
        requests.append(regs)

    mod.walk(visit)
    declared = [regs for regs in requests if regs is not None]
    if not declared:
        return None
    if any(regs is None or regs != declared[0] for regs in requests):
        raise ValueError(
            "explicit warp_specialize regions must declare the same requestedRegisters")
    return declared[0]


def _configure_partition_regs(mod, metadata, options, source_regs=None):
    requested = options.wasp_partition_regs
    if source_regs is not None:
        if requested is not None and tuple(requested) != source_regs:
            raise ValueError(
                f"warp_specialize requestedRegisters={source_regs} do not match "
                f"wasp_partition_regs={tuple(requested)}")
        requested = source_regs
        source = "warp_specialize"
    else:
        source = "launch" if requested is not None else "automatic"
    metadata["wasp_partition_regs_requested"] = requested
    metadata["wasp_partition_regs_source"] = source
    if requested is not None:
        regs = normalize_regs(requested, options.arch)
        metadata["wasp_partition_regs"] = regs
        mod.set_attr(
            "hcu.wasp_partition_regs",
            _dense_i32_array_attr(mod.context, regs),
        )


def configure_wasp(mod, metadata, options):
    requested = False
    explicit = False

    def visit(op):
        nonlocal requested, explicit
        if op.get_name() == "scf.for" and _has_attr(op, "tt.warp_specialize"):
            requested = True
        if op.get_name() == "ttg.warp_specialize":
            requested = True
            explicit = True

    mod.walk(visit)
    metadata["wasp_enabled"] = requested
    metadata["wasp_wdra"] = requested and options.wasp_wdra
    if not requested:
        if options.wasp_partition_regs is not None:
            raise ValueError("wasp_partition_regs requires a warp_specialize=True loop")
        return
    if options.arch not in ("gfx946", "gfx948"):
        raise ValueError(f"HCU WASP is not supported on {options.arch}")
    if options.num_stages not in (2, 4):
        raise ValueError("WASP requires num_stages in (2, 4)")
    if not explicit and len(options.wasp_partition_warps) == 4 and options.num_stages != 2:
        raise ValueError("2P2C WASP requires num_stages=2")

    builder = ir.builder(mod.context)
    if explicit:
        mod.set_attr("hcu.wasp_explicit_partitions", builder.get_bool_attr(True))
    mod.set_attr(
        "hcu.wasp_partition_warps",
        _dense_i32_array_attr(mod.context, options.wasp_partition_warps),
    )
    if explicit and metadata["wasp_wdra"]:
        source_regs = _explicit_partition_regs(mod)
        if source_regs is not None:
            _configure_partition_regs(mod, metadata, options, source_regs)


def normalize_regs(regs, arch):
    if len(regs) not in (2, 3, 4):
        raise ValueError("WASP requires 2, 3, or 4 partition quotas")
    if any(type(value) is not int or value <= 0 for value in regs):
        raise ValueError("WASP partition quotas must be positive integers")
    values = [((value + 3) // 4) * 4 for value in regs]
    if any(type(value) is not int or value < 4 or value > 256
           for value in values):
        raise ValueError("WASP partition quota exceeds hardware limits")
    budget = 512 // (4 * len(values)) * (4 * len(values))
    padding = (-sum(values)) % (4 * len(values))
    for index in range(len(values)):
        extra = min(padding, 256 - values[index])
        values[index] += extra
        padding -= extra
    if padding or sum(values) > budget:
        raise ValueError("WASP partition quotas exceed the per-SIMD VGPR budget")
    return tuple(values)


def configure_partitions(mod, metadata, options):
    def check_partition(op):
        if op.get_name() == "ttg.warp_specialize":
            actual = _get_dense_i32_array_attr(op, "partitionNumWarps")
            if actual != list(options.wasp_partition_warps):
                raise ValueError(
                    f"WASP partition waves {actual} do not match "
                    f"wasp_partition_warps={options.wasp_partition_warps}")

    mod.walk(check_partition)
    if "wasp_enabled" not in metadata:
        configure_wasp(mod, metadata, options)
    if not metadata.get("wasp_enabled"):
        return
    total = mod.get_int_attr("ttg.total-num-warps")
    if total != sum(options.wasp_partition_warps):
        raise ValueError(f"WASP launch waves {total} do not match requested topology")
    if not metadata["wasp_wdra"]:
        return
    explicit = _has_attr(mod, "hcu.wasp_explicit_partitions")
    source_regs = None
    if explicit:
        # OptimizePartitionWarps rewrites requestedRegisters with its own quota
        # estimate, so the source declaration only survives up to that pass.
        # configure_wasp already validated the raw declaration during make_ttgir
        # and recorded it; reuse it instead of comparing against the estimate.
        if metadata.get("wasp_partition_regs_source") == "warp_specialize":
            source_regs = tuple(metadata["wasp_partition_regs_requested"])
        else:
            source_regs = _explicit_partition_regs(mod)
    _configure_partition_regs(mod, metadata, options, source_regs)


def read_partition_registers(gcn):
    """Read the backend's Load-first branch feedback, or None if absent."""
    fields = ("BranchSpillInfo", "BranchRealOrSuggestedVgprs",
              "BranchAvailableVgprs")
    values = {}
    for field in fields:
        matches = re.findall(
            r"^\s*;\s*" + field + r"\s*:\s*([^\r\n]*)", gcn, re.M)
        if not matches:
            continue
        if len(matches) != 1 or not re.fullmatch(r"\([^()]*\)\s*", matches[0]):
            raise RuntimeError(
                f"Invalid backend partition register feedback: {field}")
        items = [item.strip() for item in matches[0].strip()[1:-1].split(",")]
        pattern = r"true|false" if field == "BranchSpillInfo" else r"[0-9]+"
        if any(not re.fullmatch(pattern, item) for item in items):
            raise RuntimeError(
                f"Invalid backend partition register feedback: {field}")
        values[field] = (
            [int(item == "true") for item in items]
            if field == "BranchSpillInfo"
            else [int(item) for item in items])
    if not values:
        return None
    if (len(values) != len(fields) or
            len(values[fields[0]]) not in (2, 3, 4) or
            len({len(items) for items in values.values()}) != 1):
        raise RuntimeError("Invalid or incomplete backend partition register feedback")
    return {
        index: {
            "required_vgprs": required,
            "vgpr_spill_count": spill,
            "available_vgprs": available,
        }
        for index, (spill, required, available) in enumerate(
            zip(*(values[field] for field in fields)))
    }


def update_llir_regs(src, previous, regs):
    """Update WDRA initialization and wave-dispatch quotas."""
    init = r"(\bcall\s+void\s+@llvm\.hcu\.wdra\.init\()([^)]*)(\))"
    matches = list(re.finditer(init, src))
    if len(matches) != 1:
        raise RuntimeError("Expected one WDRA initialization in LLVM IR")
    old = tuple(map(int, re.findall(r"i16\s+(\d+)", matches[0][2])))
    if old != tuple(previous) + (0,) * (4 - len(previous)):
        raise RuntimeError("LLVM WDRA initialization does not match partition quotas")

    wave = re.search(r"(%[\w.]+)\s*=.*@llvm\.hcu\.get\.wave\.id\(", src)
    dispatch = (
        re.search(
            r"switch\s+i32\s+" + re.escape(wave[1]) +
            r",\s*label\s+%[\w.]+\s*\[([^]]*)\]", src)
        if wave else None)
    if dispatch is None:
        raise RuntimeError("Cannot locate LLVM WASP wave dispatch")
    targets = {
        int(wave_id): label
        for wave_id, label in re.findall(
            r"i32\s+(\d+),\s*label\s+%([\w.]+)", dispatch[1])
    }
    edits = []
    seen = set()
    for partition, quota in enumerate(regs):
        labels = {
            targets.get(wave_id)
            for wave_id in range(partition * 4, partition * 4 + 4)
        }
        if None in labels or len(labels) != 1:
            raise RuntimeError(
                "LLVM WASP partition does not have a unique dispatch target")
        label = labels.pop()
        if label in seen:
            raise RuntimeError(
                "LLVM WASP partitions share a register-setting block")
        seen.add(label)
        block = re.search(
            r"^" + re.escape(label) + r":[^\n]*\n(.*?)(?=^[\w.]+:|^\})",
            src, re.M | re.S)
        calls = (
            list(re.finditer(
                r"@llvm\.hcu\.s\.set\.vgpr\.size\(i16\s+(\d+)\)", block[1]))
            if block else [])
        if len(calls) != 1 or int(calls[0][1]) != previous[partition]:
            raise RuntimeError(
                "LLVM partition register-setting instruction does not match quota")
        start, end = calls[0].span(1)
        edits.append((block.start(1) + start, block.start(1) + end, str(quota)))
    padded = tuple(regs) + (0,) * (4 - len(regs))
    edits.append((*matches[0].span(2),
                  ", ".join(f"i16 {value}" for value in padded)))
    for start, end, value in sorted(edits, reverse=True):
        src = src[:start] + value + src[end:]
    return src


def check_and_adjust_wasp_wdra_regs(gcn, src, metadata, options):
    """Check spill feedback and return adjusted quotas when needed."""
    if not metadata.get("wasp_wdra", False):
        return None
    spills = re.findall(
        r"(?:\.[sv]gpr_spill_count\s*:\s*|Num[SV]gprSpills\s*[:=]\s*)(\d+)",
        gcn)
    has_branch_feedback = re.search(
        r"^\s*;\s*Branch(?:SpillInfo|RealOrSuggestedVgprs|"
        r"AvailableVgprs)\s*:", gcn, re.M)
    if not spills and not has_branch_feedback:
        raise RuntimeError(
            "Cannot verify HCU WDRA no-spill requirement: backend spill metadata is missing")
    if not any(int(value) for value in spills) and not has_branch_feedback:
        return None
    sgpr_spills = re.findall(
        r"(?:\.sgpr_spill_count\s*:\s*|NumSgprSpills\s*[:=]\s*)(\d+)", gcn)
    if any(int(value) for value in sgpr_spills):
        raise RuntimeError(
            "HCU WDRA does not allow SGPR spills; changing VGPR quotas cannot repair them")

    init = re.findall(
        r"call\s+void\s+@llvm\.hcu\.wdra\.init\(([^)]*)\)", src)
    if len(init) != 1:
        raise RuntimeError(
            "WASP spill checks require llvm.hcu.wdra.init exactly once in LLIR")
    padded = tuple(map(int, re.findall(r"i16\s+(\d+)", init[0])))
    count = len(options.wasp_partition_warps)
    if len(padded) != 4 or any(padded[count:]):
        raise RuntimeError("LLVM WDRA initialization does not match partition count")
    regs = padded[:count]
    if normalize_regs(regs, options.arch) != regs:
        raise RuntimeError(
            "LLVM WDRA initialization contains unaligned partition quotas")
    metadata["wasp_partition_regs"] = regs

    demand = read_partition_registers(gcn)
    if demand is None:
        if any(int(value) for value in spills):
            raise RuntimeError(
                "Backend per-partition register-demand feedback is missing")
        return None
    if (set(demand) != set(range(len(regs))) or
            any(type(key) is not int for key in demand) or
            any(not isinstance(entry, dict) or
                any(type(entry.get(field)) is not int or entry[field] < 0
                    for field in ("required_vgprs", "vgpr_spill_count"))
                for entry in demand.values())):
        raise RuntimeError(
            "Invalid or incomplete backend partition register feedback")
    available = tuple(
        demand[index]["available_vgprs"] for index in range(len(regs)))
    if available != regs:
        raise RuntimeError(
            "Backend BranchAvailableVgprs does not match LLVM WDRA quotas")

    required = tuple(
        demand[index]["required_vgprs"] for index in range(len(regs)))
    spilling = [
        index for index in range(len(regs))
        if demand[index]["vgpr_spill_count"] > 0
    ]
    others = [
        index for index in range(len(regs))
        if demand[index]["vgpr_spill_count"] == 0
    ]
    metadata["wasp_partition_regs_actual"] = required
    if not spilling:
        if any(int(value) for value in spills):
            raise RuntimeError(
                "Backend VGPR spill count has no corresponding spilling partition")
        return None

    budget = 512 // (4 * len(regs)) * (4 * len(regs))
    values = [max(4, (value + 3) // 4 * 4) for value in required]
    if any(value > 256 for value in values):
        raise ValueError(
            "WASP partition quota exceeds hardware per-partition limits")
    if sum(values) > budget:
        raise ValueError(
            "WASP partition quotas exceed the per-SIMD VGPR budget")

    remaining = budget - sum(values)
    additions = []
    for _ in range(2):
        for index in spilling:
            if remaining >= 4 and values[index] < 256:
                values[index] += 4
                remaining -= 4
                additions.append(index)

    while remaining >= 4:
        candidates = [index for index in others if values[index] < 256]
        if not candidates:
            break
        for index in candidates:
            if remaining < 4:
                break
            values[index] += 4
            remaining -= 4
            additions.append(index)

    for _ in range((sum(values) % (4 * len(regs))) // 4):
        values[additions.pop()] -= 4
    adjusted = normalize_regs(values, options.arch)
    if adjusted == regs:
        raise RuntimeError(
            "HCU WDRA spill feedback produces unchanged quotas; cannot retry")
    return adjusted
