# Modified by Hygon Information Technology Co., Ltd., 2026.
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import List, Optional
from triton.language.core import _unwrap_if_constexpr

from triton.experimental.gluon.language._layouts import DistributedLayout

__all__ = [
    "AMDMFMALayout",
    "MmacLayout",
    "AMDWMMALayout",
]


class MmacLayout(IntEnum):
    LEGACY = 1
    LIT = 2
    LTS = 3
    LIT_LTS = 4


_HCU_ARCHS = frozenset({"gfx928", "gfx936", "gfx938", "gfx92a", "gfx946", "gfx948"})


@dataclass(frozen=True)
class AMDMFMALayout(DistributedLayout):
    """
    Represents a layout for AMD MFMA (matrix core) operations.

    Args:
        version (int): The GPU architecture.
        instr_shape (List[int]): The shape in the form of (M, N, K) of the matrix.
        transposed (bool): Indicates the result tensor is transposed so that each thread holds consecutive elements in the same row instead of column, which is good for chained dot and global write.
        warps_per_cta (List[int]): The warp layout in the block.
        element_bitwidth (Optional[int]): Bit width of the output element type.
            Supported values are 32 and 64. Defaults to 32.
        tiles_per_warp (Optional[List[int]]): The tile layout within a warp.
            Defaults to a unit tile layout, i.e., a single tile on all dimensions.
        cga_layout (Optional[List[List[int]]]): Bases describing CTA tiling.
        mmac_layout (Optional[MmacLayout]): Required hardware mode for HCU
            targets, matching the explicit-mode API in Triton 3.6.

    Current supported versions:

    - 1: gfx908
    - 2: gfx90a
    - 3: gfx942
    - 4: gfx950
    """
    version: int
    instr_shape: List[int]
    transposed: bool
    warps_per_cta: List[int]
    element_bitwidth: Optional[int] = None
    tiles_per_warp: Optional[List[int]] = None
    cga_layout: List[List[int]] = field(default_factory=list)
    mmac_layout: Optional[MmacLayout] = None

    def __init__(self, version, instr_shape, transposed=False, warps_per_cta=None,
                 element_bitwidth=None, tiles_per_warp=None, cga_layout=None,
                 mmac_layout=None):
        # 3.6 calls AMDMFMALayout(version, shape, MmacLayout, warps). A non-bool
        # third positional argument is that hardware mode, not transposed.
        raw_transposed = _unwrap_if_constexpr(transposed)
        if not isinstance(raw_transposed, bool):
            if mmac_layout is not None:
                raise TypeError(
                    "mmac_layout was given both positionally and by keyword")
            mmac_layout = raw_transposed
            raw_transposed = False
        if warps_per_cta is None:
            raise TypeError(
                "AMDMFMALayout() missing required argument: 'warps_per_cta'")
        object.__setattr__(self, "version", version)
        object.__setattr__(self, "instr_shape", instr_shape)
        object.__setattr__(self, "transposed", raw_transposed)
        object.__setattr__(self, "warps_per_cta", warps_per_cta)
        object.__setattr__(self, "element_bitwidth", element_bitwidth)
        object.__setattr__(self, "tiles_per_warp", tiles_per_warp)
        object.__setattr__(self, "cga_layout",
                           [] if cga_layout is None else cga_layout)
        object.__setattr__(self, "mmac_layout", mmac_layout)
        self.__post_init__()

    def __post_init__(self):
        super().__setattr__("version", _unwrap_if_constexpr(self.version))
        super().__setattr__("instr_shape", _unwrap_if_constexpr(self.instr_shape))
        super().__setattr__("transposed", _unwrap_if_constexpr(self.transposed))
        super().__setattr__("warps_per_cta", _unwrap_if_constexpr(self.warps_per_cta))
        super().__setattr__("element_bitwidth", _unwrap_if_constexpr(self.element_bitwidth))
        super().__setattr__("tiles_per_warp", _unwrap_if_constexpr(self.tiles_per_warp))
        super().__setattr__("cga_layout", _unwrap_if_constexpr(self.cga_layout))
        mode = _unwrap_if_constexpr(self.mmac_layout)
        if isinstance(mode, bool):
            raise TypeError("mmac_layout requires a MmacLayout mode, not a boolean")
        if mode is not None:
            # An explicit HCU mode completely describes the hardware layout.
            super().__setattr__("transposed", False)
        super().__setattr__("mmac_layout", None if mode is None else MmacLayout(mode))

        if self.element_bitwidth is None:
            super().__setattr__("element_bitwidth", 32)
        if self.tiles_per_warp is None:
            super().__setattr__("tiles_per_warp", [1] * len(self.warps_per_cta))

        self.verify()

    def _to_ir(self, builder):
        arch_name = getattr(builder.options, "arch", "")
        if self.mmac_layout is not None:
            return builder.get_hcu_mmac_layout(
                self.version,
                self.warps_per_cta,
                self.instr_shape,
                int(self.mmac_layout),
                self.cga_layout,
                self.tiles_per_warp,
                self.element_bitwidth,
                arch_name,
            )
        if arch_name in _HCU_ARCHS:
            raise TypeError("HCU matrix layout requires an explicit mmac_layout")
        return builder.get_amd_mfma_layout(
            self.version,
            self.warps_per_cta,
            self.instr_shape,
            self.transposed,
            self.cga_layout,
            self.tiles_per_warp,
            self.element_bitwidth,
            arch_name,
        )

    def mangle(self) -> str:

        def stringify(x):
            if x is None:
                return ""
            return "_".join(map(str, x))

        cga_layout = stringify(["~".join(map(str, vec)) for vec in self.cga_layout] if self.cga_layout else None)
        mode = self.transposed if self.mmac_layout is None else int(self.mmac_layout)
        return f"MFMA_{self.version}_{stringify(self.instr_shape)}_{mode}_{stringify(self.warps_per_cta)}_{self.element_bitwidth}_{stringify(self.tiles_per_warp)}_{cga_layout}_MFMA"

    def verify(self):
        assert self.version >= 1 and self.version <= 4, "version must be in the [1, 4] range"
        assert len(self.instr_shape) == 3, "instr_shape must follow the (M, N, K) format"
        valid_shapes = [[32, 32], [16, 16], [64, 4], [4, 64]]
        assert self.instr_shape[0:2] in valid_shapes, f"invalid intrinsic shape {self.instr_shape}"
        assert self.element_bitwidth in [32, 64], "element bitwidth must be 32 or 64"

        rank = len(self.warps_per_cta)
        assert all(len(vec) == rank for vec in self.cga_layout), "cga_layout basis rank mismatch"

    def __hash__(self):
        return hash((
            self.version,
            tuple(self.instr_shape),
            self.transposed,
            tuple(self.warps_per_cta),
            self.element_bitwidth if self.element_bitwidth else None,
            tuple(self.tiles_per_warp) if self.tiles_per_warp else None,
            tuple(tuple(vec) for vec in self.cga_layout),
            self.mmac_layout,
        ))

    @property
    def rank(self):
        return len(self.warps_per_cta)


@dataclass(frozen=True)
class AMDWMMALayout(DistributedLayout):
    """
    Represents a layout for AMD WMMA (matrix core) operations.

    Args:
        version (int): Indicates the GPU architecture.
        transposed (bool): Indicates the result tensor is transposed.
        warp_bases (List[List[int]]): Warp bases for CTA layout.
        reg_bases (Optional[List[List[int]]]): Repetition (register) bases for CTA layout.
        instr_shape (Optional[List[int]]): Instruction shape (M, N, K). Defaults to (16, 16, 16).
        cga_layout (Optional[List[List[int]]]): Bases describing CTA tiling.
        rank (Optional[int]): rank of warp and register bases. Default to 2 if missing.

    Current supported versions:

    - 1: RDNA3: e.g., gfx1100, gfx1101
    - 2: RDNA4: e.g., gfx1200, gfx1201
    - 3: CDNA5: gfx1250
    """
    version: int
    transposed: bool
    warp_bases: List[List[int]]
    reg_bases: Optional[List[List[int]]] = None
    instr_shape: Optional[List[int]] = None
    cga_layout: List[List[int]] = field(default_factory=list)
    rank: Optional[int] = None

    def __post_init__(self):
        super().__setattr__("version", _unwrap_if_constexpr(self.version))
        super().__setattr__("transposed", _unwrap_if_constexpr(self.transposed))
        super().__setattr__("warp_bases", [list(inner) for inner in _unwrap_if_constexpr(self.warp_bases)])
        super().__setattr__("reg_bases",
                            [list(inner)
                             for inner in _unwrap_if_constexpr(self.reg_bases)] if self.reg_bases is not None else [])
        instr_shape = _unwrap_if_constexpr(self.instr_shape) if self.instr_shape is not None else [16, 16, 16]
        super().__setattr__("instr_shape", _unwrap_if_constexpr(instr_shape))
        super().__setattr__("cga_layout", _unwrap_if_constexpr(self.cga_layout))
        rank = _unwrap_if_constexpr(self.rank) if self.rank is not None else 2
        super().__setattr__("rank", rank)
        self.verify()

    def _to_ir(self, builder):
        return builder.get_amd_wmma_layout(
            self.version,
            self.transposed,
            self.warp_bases,
            self.reg_bases,
            self.cga_layout,
            self.instr_shape,
            self.rank,
        )

    def mangle(self) -> str:

        def stringify(x):
            if x is None:
                return ""
            return "_".join(map(str, x))

        def nested_stringify(x):
            return stringify(["~".join(map(str, vec)) for vec in x] if x else None)

        warp_bases = nested_stringify(self.warp_bases)
        reg_bases = nested_stringify(self.reg_bases)
        cga_layout = nested_stringify(self.cga_layout)
        return f"WMMA_{self.version}_{self.transposed}_{warp_bases}_{reg_bases}_{stringify(self.instr_shape)}_{cga_layout}_{self.rank}_WMMA"

    def verify(self):
        assert self.version >= 1 and self.version <= 3, "version must be in the [1, 3] range"
        if len(self.warp_bases) > 0:
            assert len(self.warp_bases[0]) == self.rank, "warp_bases basis rank mismatch"
        assert all(len(vec) == self.rank for vec in self.cga_layout), "cga_layout basis rank mismatch"

    def __hash__(self):
        return hash((
            self.version,
            self.transposed,
            tuple(tuple(vec) for vec in self.warp_bases),
            tuple(tuple(vec) for vec in self.reg_bases),
            tuple(self.instr_shape) if self.instr_shape else None,
            tuple(tuple(vec) for vec in self.cga_layout),
            self.rank,
        ))
