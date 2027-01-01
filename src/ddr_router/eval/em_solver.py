"""Genuine 2D inhomogeneous quasi-static Laplace PDE EM field solver and MTL analyzer.

Computes Maxwell capacitance matrix C (F/m) and inductance matrix L = mu0 * eps0 * inv(C0) (H/m)
on a non-uniform stretched Cartesian grid aligned to all conductor and dielectric boundaries
(prepreg, core, conformal LPI soldermask, and air) using a symmetric positive definite
vertex-centered finite-volume discretization (FVM) factored with ``scipy.sparse.linalg.splu``.

No empirical/closed-form approximations (e.g., Hammerstad-Jensen) are used for Z0, Zdiff,
NEXT, FEXT, S-parameters, or phase velocity.
"""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree

from ..config.presets import build_preset_config
from ..io.kicad_reader import read_kicad_pcb
from ..model.board import BoardModel
from ..model.geometry import TraceSegment
from .types import BoardSpec, EmCrosstalkImpedanceMetrics

EPS0 = 8.8541878128e-12  # F/m
MU0 = 4.0e-7 * math.pi  # H/m
C_LIGHT_M_PER_S = 1.0 / math.sqrt(MU0 * EPS0)
C_LIGHT_MM_PER_NS = C_LIGHT_M_PER_S * 1e-6  # 299.792458 mm/ns

DDR3L_V_SWING_V = 1.35
DDR3L_RISE_TIME_S = 150e-12
DDR3L_XTALK_FREQ_HZ = 800e6
DEFAULT_MAX_COUPLE_GAP_MM = 1.50
DEFAULT_MIN_OVERLAP_MM = 0.20

_SOLVER_CACHE_VERSION = "fvm2d_v1"
_LUT_LOCK = threading.Lock()
_LUT_MEMORY_CACHE: Dict[Tuple[Any, ...], "EmFieldLut"] = {}
_DIRECT_PDE_CACHE: Dict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray]] = {}

StackupName = Literal[
    "JLC02161H-2L",
    "JLC04161H-3313",
    "JLC04161H-7628",
    "JLC06161H-3313",
    "JLC08161H-3313",
]

_ALL_COPPER_ORDER: Tuple[str, ...] = (
    "F.Cu",
    "In1.Cu",
    "In2.Cu",
    "In3.Cu",
    "In4.Cu",
    "In5.Cu",
    "In6.Cu",
    "B.Cu",
)
_ALL_COPPER_SET = frozenset(_ALL_COPPER_ORDER)
_INNER_COPPER_SET = frozenset(lyr for lyr in _ALL_COPPER_ORDER if lyr.startswith("In"))


def normalize_stackup_name(stackup: str) -> StackupName:
    """Normalize stackup preset strings to canonical JLCPCB 2/4/6/8-layer preset names."""
    s = (stackup or "JLC04161H-3313").upper().strip()
    if "02161" in s or s.endswith("-2L") or s == "2L":
        return "JLC02161H-2L"
    if "08161" in s or "8L" in s:
        return "JLC08161H-3313"
    if "06161" in s or "6L" in s:
        return "JLC06161H-3313"
    if "7628" in s:
        return "JLC04161H-7628"
    return "JLC04161H-3313"


def _normalize_layer(layer: str) -> str:
    lyr = (layer or "F.Cu").strip()
    if lyr in _ALL_COPPER_SET:
        return lyr
    low = lyr.lower()
    if "b.cu" in low or "bottom" in low:
        return "B.Cu"
    for idx in range(1, 7):
        if f"in{idx}" in low:
            return f"In{idx}.Cu"
    return "F.Cu"


@dataclass(frozen=True)
class StackupCrossSection:
    """Physical 2D cross-section parameters derived directly from presets.py."""

    stackup: StackupName
    layer: str
    mode: Literal["microstrip", "inner_embedded"]
    h_sub_mm: float
    er_sub: float
    t_cu_mm: float
    t_sm_mm: float
    er_sm: float
    h_top_diel_mm: float = 0.0
    er_top_diel: float = 1.0
    top_ground_plane: bool = False
    nominal_se_w_mm: float = 0.140
    nominal_diff_w_mm: float = 0.120
    nominal_diff_g_mm: float = 0.180
    target_se_ohm: float = 50.0
    target_diff_ohm: float = 100.0
    board_thickness_mm: float = 1.60
    core_er: float = 4.60

    def cache_key(self) -> Tuple[Any, ...]:
        return (
            self.stackup,
            self.mode,
            round(self.h_sub_mm, 6),
            round(self.er_sub, 4),
            round(self.t_cu_mm, 6),
            round(self.t_sm_mm, 6),
            round(self.er_sm, 4),
            round(self.h_top_diel_mm, 6),
            round(self.er_top_diel, 4),
            self.top_ground_plane,
        )


def build_cross_section(
    stackup: str = "JLC04161H-3313",
    layer: str = "F.Cu",
    *,
    top_ground_plane: bool = False,
) -> StackupCrossSection:
    """Build exact 2D dielectric cross-section from ``ddr_router.config.presets``."""
    st = normalize_stackup_name(stackup)
    lyr = _normalize_layer(layer)
    cfg = build_preset_config(stackup_preset=st, impedance_profile="50_100")
    d = cfg.stackup.dielectric
    se_w = float(cfg.se_width(lyr))
    diff_w = float(cfg.diff_width(lyr))
    diff_g = float(cfg.diff_gap(lyr))

    if lyr in {"F.Cu", "B.Cu"}:
        return StackupCrossSection(
            stackup=st,
            layer=lyr,
            mode="microstrip",
            h_sub_mm=float(d.prepreg_thickness_mm),
            er_sub=float(d.prepreg_er),
            t_cu_mm=float(d.outer_copper_mm),
            t_sm_mm=float(d.soldermask_thickness_mm),
            er_sm=float(d.soldermask_er),
            top_ground_plane=False,
            nominal_se_w_mm=se_w,
            nominal_diff_w_mm=diff_w,
            nominal_diff_g_mm=diff_g,
            target_se_ohm=float(cfg.impedance.single_ended.target_ohm),
            target_diff_ohm=float(cfg.impedance.differential.target_ohm),
            board_thickness_mm=float(cfg.stackup.board_thickness_mm),
            core_er=float(d.core_er),
        )

    # 6L/8L dedicated stripline signal layers enclosed between lower & upper reference planes
    if lyr in d.stripline_h_lower_mm and lyr in d.stripline_h_upper_mm:
        er_sl = float(d.stripline_er if d.stripline_er is not None else d.prepreg_er)
        return StackupCrossSection(
            stackup=st,
            layer=lyr,
            mode="inner_embedded",
            h_sub_mm=float(d.stripline_h_lower_mm[lyr]),
            er_sub=er_sl,
            t_cu_mm=float(d.inner_copper_mm),
            t_sm_mm=0.0,
            er_sm=float(d.soldermask_er),
            h_top_diel_mm=float(d.stripline_h_upper_mm[lyr]),
            er_top_diel=er_sl,
            top_ground_plane=True,
            nominal_se_w_mm=se_w,
            nominal_diff_w_mm=diff_w,
            nominal_diff_g_mm=diff_g,
            target_se_ohm=float(cfg.impedance.single_ended.target_ohm),
            target_diff_ohm=float(cfg.impedance.differential.target_ohm),
            board_thickness_mm=float(cfg.stackup.board_thickness_mm),
            core_er=float(d.core_er),
        )

    # Inner plane layer (e.g., 4L In1.Cu / In2.Cu): solid opposing plane sits across thick core,
    # while prepreg + soldermask + air lie on the outer side unless top_ground_plane=True.
    return StackupCrossSection(
        stackup=st,
        layer=lyr,
        mode="inner_embedded",
        h_sub_mm=float(d.core_thickness_mm),
        er_sub=float(d.core_er),
        t_cu_mm=float(d.inner_copper_mm),
        t_sm_mm=float(d.soldermask_thickness_mm),
        er_sm=float(d.soldermask_er),
        h_top_diel_mm=float(d.prepreg_thickness_mm),
        er_top_diel=float(d.prepreg_er),
        top_ground_plane=top_ground_plane,
        nominal_se_w_mm=se_w,
        nominal_diff_w_mm=diff_w,
        nominal_diff_g_mm=diff_g,
        target_se_ohm=float(cfg.impedance.single_ended.target_ohm),
        target_diff_ohm=float(cfg.impedance.differential.target_ohm),
        board_thickness_mm=float(cfg.stackup.board_thickness_mm),
        core_er=float(d.core_er),
    )


@dataclass(frozen=True)
class LaplaceFieldSolution:
    """Result of a 2D inhomogeneous Laplace PDE solve for M conductors."""

    C: np.ndarray  # (M, M) Maxwell capacitance matrix, F/m (symmetric positive definite)
    C0: np.ndarray  # (M, M) vacuum capacitance matrix, F/m
    L: np.ndarray  # (M, M) Maxwell inductance matrix, H/m (mu0 * eps0 * inv(C0))
    nx: int
    ny: int
    solve_time_s: float
    xs_mm: Optional[np.ndarray] = None
    ys_mm: Optional[np.ndarray] = None
    er_cells: Optional[np.ndarray] = None
    phis: Optional[List[np.ndarray]] = None  # each (nx, ny)
    ex_v_per_mm: Optional[List[np.ndarray]] = None  # each (nx-1, ny-1)
    ey_v_per_mm: Optional[List[np.ndarray]] = None  # each (nx-1, ny-1)


@dataclass(frozen=True)
class MtlModalResult:
    """Exact modal propagation, S-parameters, and time-domain crosstalk result."""

    z_c: np.ndarray  # (M, M) characteristic impedance matrix, Ohm
    modal_velocities_m_per_s: np.ndarray  # (M,)
    modal_delays_ps_per_mm: np.ndarray  # (M,)
    s_ne_800mhz: np.ndarray  # (M, M) near-end transmission matrix at freq_hz
    s_fe_800mhz: np.ndarray  # (M, M) far-end transmission matrix at freq_hz
    s31_800mhz_db: float  # worst single-aggressor -> victim NEXT S-parameter (dB)
    s41_800mhz_db: float  # worst single-aggressor -> victim FEXT S-parameter (dB)
    next_peak_mv: float  # worst single-aggressor NEXT (mV)
    next_peak_pct_swing: float
    fext_peak_mv: float  # worst single-aggressor FEXT (mV)
    fext_peak_pct_swing: float
    multi_agg_next_peak_mv: float  # worst-case simultaneous switching NEXT (mV)
    multi_agg_next_pct_swing: float
    multi_agg_fext_peak_mv: float  # worst-case simultaneous switching FEXT (mV)
    multi_agg_fext_pct_swing: float
    z_term_ohm: float


def _stretched_interval(
    a: float,
    b: float,
    da: float,
    db: float,
    max_step: float,
    ratio: float,
) -> List[float]:
    """Generate monotonic stretched coordinates on [a, b] with fine spacing near ends."""
    length = b - a
    if length <= 1e-12:
        return [a]
    if length <= max(da, db) * 1.35:
        return [a, b]

    left = [a]
    step = max(da, 1e-5)
    half = a + 0.5 * length
    while left[-1] + step < half:
        left.append(left[-1] + step)
        step = min(step * ratio, max_step)

    right = [b]
    step = max(db, 1e-5)
    while right[-1] - step > half:
        right.append(right[-1] - step)
        step = min(step * ratio, max_step)
    right.reverse()

    pts = left + right
    clean = [pts[0]]
    min_gap = min(da, db) * 0.15
    for p in pts[1:]:
        if p - clean[-1] > max(min_gap, 1e-7):
            clean.append(p)
    if b - clean[-1] > 1e-9:
        if len(clean) >= 2 and (b - clean[-1]) < 0.3 * (clean[-1] - clean[-2]):
            clean[-1] = b
        else:
            clean.append(b)
    return clean


def _build_stretched_grid(
    conductors: Sequence[Tuple[float, float]],
    xsec: StackupCrossSection,
    *,
    fine_mm: float = 0.0045,
    ratio: float = 1.24,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct non-uniform grid lines aligned to all conductors and dielectrics."""
    h = xsec.h_sub_mm
    t_cu = xsec.t_cu_mm
    t_sm = xsec.t_sm_mm if xsec.t_sm_mm > 0 else 0.0

    # For inner_embedded layers with large core h (~1.2 mm), keep domain generous
    # without over-refining deep inside uniform core dielectric.
    if xsec.mode == "microstrip":
        air_h = max(1.6, 12.0 * h)
        side_pad = max(1.4, 10.0 * h)
        y_top_cu = h + t_cu
        y_anchors = [0.0, h, y_top_cu]
        if t_sm > 0:
            y_anchors.extend([h + t_sm, y_top_cu + t_sm])
        y_max = y_top_cu + t_sm + air_h
        y_anchors.append(y_max)
    else:
        air_h = max(1.2, 6.0 * xsec.h_top_diel_mm)
        side_pad = max(1.6, 2.0 * h)
        y_top_cu = h + t_cu
        y_top_pp = y_top_cu + xsec.h_top_diel_mm
        y_anchors = [0.0, h, y_top_cu, y_top_pp]
        if not xsec.top_ground_plane:
            if t_sm > 0:
                y_anchors.append(y_top_pp + t_sm)
            y_anchors.append(y_top_pp + t_sm + air_h)

    x_min_c = min(c[0] for c in conductors)
    x_max_c = max(c[1] for c in conductors)
    x_anchors = [x_min_c - side_pad, x_max_c + side_pad]
    for xl, xr in conductors:
        x_anchors.extend([xl, xr])
        if xsec.mode == "microstrip" and t_sm > 0:
            x_anchors.extend([xl - t_sm, xr + t_sm])

    x_uniq = sorted({round(v, 8) for v in x_anchors})
    xs_list = [x_uniq[0]]
    is_thin_stripline = (
        xsec.mode == "inner_embedded"
        and xsec.top_ground_plane
        and min(xsec.h_sub_mm, xsec.h_top_diel_mm) < 0.30
    )
    local_fine = fine_mm if (xsec.mode == "microstrip" or is_thin_stripline) else max(fine_mm, 0.008)
    for a, b in zip(x_uniq[:-1], x_uniq[1:]):
        mid = 0.5 * (a + b)
        span = b - a
        in_cond = any(xl - 1e-9 <= mid <= xr + 1e-9 for xl, xr in conductors)
        near_cond = any(
            xl - t_sm - 1e-9 <= mid <= xr + t_sm + 1e-9 for xl, xr in conductors
        )
        if in_cond:
            da = local_fine
            ms = min(local_fine * 5.0, max(local_fine, span / 5.0))
        elif near_cond and span < 0.45:
            da = local_fine
            ms = min(local_fine * 4.0, max(local_fine, span / 4.0))
        else:
            da = local_fine * 1.6
            ms = min(0.14, max(local_fine * 3.0, span / 4.0))
        xs_list.extend(_stretched_interval(a, b, da, da, ms, ratio)[1:])
    xs = np.asarray(xs_list, dtype=np.float64)

    y_uniq = sorted({round(v, 8) for v in y_anchors})
    ys_list = [y_uniq[0]]
    for a, b in zip(y_uniq[:-1], y_uniq[1:]):
        mid = 0.5 * (a + b)
        span = b - a
        if mid < h:
            da = min(local_fine * 2.2, span / 4.0)
            ms = min(0.14 if xsec.mode == "inner_embedded" else local_fine * 5.0, max(local_fine, span / 5.0))
        elif mid <= y_top_cu + t_sm + 1e-9:
            da = local_fine
            ms = min(local_fine * 2.5, max(local_fine, span / 4.0))
        else:
            da = local_fine * 1.8
            ms = min(0.15, max(local_fine * 3.0, span / 4.0))
        ys_list.extend(_stretched_interval(a, b, da, da, ms, ratio)[1:])
    ys = np.asarray(ys_list, dtype=np.float64)

    # Cell-centered exact relative permittivity array: shape (nx - 1, ny - 1)
    nx, ny = len(xs), len(ys)
    xc = 0.5 * (xs[:-1] + xs[1:])
    yc = 0.5 * (ys[:-1] + ys[1:])
    er = np.ones((nx - 1, ny - 1), dtype=np.float64)
    er[:, yc < h] = xsec.er_sub

    if xsec.mode == "microstrip":
        if t_sm > 0:
            er[:, (yc >= h) & (yc < h + t_sm)] = xsec.er_sm
            # Conformal soldermask coating top and sidewalls of every copper trace
            for xl, xr in conductors:
                xm = (xc >= xl - t_sm - 1e-9) & (xc <= xr + t_sm + 1e-9)
                ym = (yc >= h) & (yc < y_top_cu + t_sm)
                er[np.ix_(xm, ym)] = xsec.er_sm
    else:
        y_top_pp = y_top_cu + xsec.h_top_diel_mm
        er[:, (yc >= h) & (yc < y_top_pp)] = xsec.er_top_diel
        if not xsec.top_ground_plane and t_sm > 0:
            er[:, (yc >= y_top_pp) & (yc < y_top_pp + t_sm)] = xsec.er_sm

    return xs, ys, er


def _assemble_fvm_matrix(
    dx: np.ndarray,
    dy: np.ndarray,
    er_cells: np.ndarray,
) -> sp.csc_matrix:
    """Assemble exact SPD dual-control-volume finite-volume Laplacian matrix.

    Because every cell C_{i,j} = [x_i, x_{i+1}] x [y_j, y_{j+1}] has constant exact
    permittivity er_{i,j} (grid lines align with every dielectric and copper boundary),
    integrating div(eps * grad(phi)) = 0 around each vertex produces exact tangential-E
    and normal-D flux continuity across all interfaces with zero staircasing.
    """
    nx = len(dx) + 1
    ny = len(dy) + 1

    # East-face conductance between (i, j) and (i+1, j)
    hy_bot = np.zeros(ny, dtype=np.float64)
    hy_top = np.zeros(ny, dtype=np.float64)
    hy_bot[1:] = 0.5 * dy
    hy_top[:-1] = 0.5 * dy
    er_pad_y = np.zeros((nx - 1, ny + 1), dtype=np.float64)
    er_pad_y[:, 1:ny] = er_cells
    ge = (er_pad_y[:, :-1] * hy_bot[None, :] + er_pad_y[:, 1:] * hy_top[None, :]) / dx[:, None]

    # North-face conductance between (i, j) and (i, j+1)
    hx_l = np.zeros(nx, dtype=np.float64)
    hx_r = np.zeros(nx, dtype=np.float64)
    hx_l[1:] = 0.5 * dx
    hx_r[:-1] = 0.5 * dx
    er_pad_x = np.zeros((nx + 1, ny - 1), dtype=np.float64)
    er_pad_x[1:nx, :] = er_cells
    gn = (er_pad_x[:-1, :] * hx_l[:, None] + er_pad_x[1:, :] * hx_r[:, None]) / dy[None, :]

    idx = np.arange(nx * ny, dtype=np.int32).reshape(nx, ny)
    ue, ve, we = idx[:-1, :].ravel(), idx[1:, :].ravel(), ge.ravel()
    un, vn, wn = idx[:, :-1].ravel(), idx[:, 1:].ravel(), gn.ravel()

    rows = np.concatenate([ue, ve, un, vn, ue, ve, un, vn])
    cols = np.concatenate([ve, ue, vn, un, ue, ve, un, vn])
    vals = np.concatenate([-we, -we, -wn, -wn, we, we, wn, wn])
    n_nodes = nx * ny
    return sp.csc_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes))


def solve_2d_laplace_fvm(
    conductors: Sequence[Tuple[float, float]],
    xsec: StackupCrossSection,
    *,
    fine_mm: float = 0.0045,
    ratio: float = 1.24,
    return_fields: bool = False,
) -> LaplaceFieldSolution:
    """Solve 2D inhomogeneous Laplace PDE for arbitrary M rectangular conductors.

    Computes exact Maxwell capacitance matrix ``C`` (dielectric), vacuum capacitance
    matrix ``C0`` (eps_r = 1 everywhere), and Maxwell inductance matrix
    ``L = mu0 * eps0 * inv(C0)``. Variational energy evaluation ``C_jk = eps0 * phi_j^T A phi_k``
    guarantees symmetry and positive definiteness to machine precision.
    """
    if not conductors:
        raise ValueError("conductors must be non-empty")
    for xl, xr in conductors:
        if xr <= xl:
            raise ValueError(f"Invalid conductor bounds ({xl}, {xr})")

    t0 = time.perf_counter()
    xs, ys, er_cells = _build_stretched_grid(
        conductors, xsec, fine_mm=fine_mm, ratio=ratio
    )
    nx, ny = len(xs), len(ys)
    dx, dy = np.diff(xs), np.diff(ys)
    n_nodes = nx * ny
    h = xsec.h_sub_mm
    y_top_cu = h + xsec.t_cu_mm

    # Dirichlet node tagging: -1 = free, -2 = ground, 0..M-1 = conductor index
    node_cond = -np.ones((nx, ny), dtype=np.int32)
    node_cond[:, 0] = -2  # bottom ground plane
    if xsec.mode == "inner_embedded" and xsec.top_ground_plane:
        node_cond[:, -1] = -2
    for k, (xl, xr) in enumerate(conductors):
        xi = (xs >= xl - 1e-9) & (xs <= xr + 1e-9)
        yi = (ys >= h - 1e-9) & (ys <= y_top_cu + 1e-9)
        node_cond[np.ix_(xi, yi)] = k

    cond_flat = node_cond.ravel()
    free_idx = np.nonzero(cond_flat == -1)[0]
    m_cond = len(conductors)

    def _solve_for_er(er_arr: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
        a_full = _assemble_fvm_matrix(dx, dy, er_arr)
        a_ff = a_full[free_idx][:, free_idx].tocsc()
        lu = spla.splu(a_ff)
        phis_flat: List[np.ndarray] = []
        for k in range(m_cond):
            phi = np.zeros(n_nodes, dtype=np.float64)
            phi[cond_flat == k] = 1.0
            rhs = -(a_full[free_idx] @ phi)
            phi[free_idx] = lu.solve(rhs)
            phis_flat.append(phi)

        c_mat = np.zeros((m_cond, m_cond), dtype=np.float64)
        for k in range(m_cond):
            q_vec = a_full @ phis_flat[k]
            for j in range(m_cond):
                c_mat[j, k] = EPS0 * float(np.dot(phis_flat[j], q_vec))
        # Exact symmetrization removes only ~1e-16 roundoff
        c_mat = 0.5 * (c_mat + c_mat.T)
        return c_mat, phis_flat

    c_diel, phis_diel_flat = _solve_for_er(er_cells)
    c_vac, _ = _solve_for_er(np.ones_like(er_cells))
    l_mat = MU0 * EPS0 * np.linalg.inv(c_vac)
    l_mat = 0.5 * (l_mat + l_mat.T)
    elapsed = time.perf_counter() - t0

    if not return_fields:
        return LaplaceFieldSolution(
            C=c_diel,
            C0=c_vac,
            L=l_mat,
            nx=nx,
            ny=ny,
            solve_time_s=elapsed,
        )

    phis_2d = [p.reshape(nx, ny) for p in phis_diel_flat]
    ex_list: List[np.ndarray] = []
    ey_list: List[np.ndarray] = []
    for phi2 in phis_2d:
        # Cell-averaged E = -grad(phi) in V/mm
        dphi_x = 0.5 * (
            (phi2[1:, :-1] - phi2[:-1, :-1]) + (phi2[1:, 1:] - phi2[:-1, 1:])
        )
        dphi_y = 0.5 * (
            (phi2[:-1, 1:] - phi2[:-1, :-1]) + (phi2[1:, 1:] - phi2[1:, :-1])
        )
        ex_list.append(-dphi_x / dx[:, None])
        ey_list.append(-dphi_y / dy[None, :])

    return LaplaceFieldSolution(
        C=c_diel,
        C0=c_vac,
        L=l_mat,
        nx=nx,
        ny=ny,
        solve_time_s=elapsed,
        xs_mm=xs,
        ys_mm=ys,
        er_cells=er_cells,
        phis=phis_2d,
        ex_v_per_mm=ex_list,
        ey_v_per_mm=ey_list,
    )


def solve_mtl_modal(
    c_mat: np.ndarray,
    l_mat: np.ndarray,
    length_m: float,
    *,
    victim_idx: int = 0,
    freq_hz: float = DDR3L_XTALK_FREQ_HZ,
    tr_s: float = DDR3L_RISE_TIME_S,
    v_swing: float = DDR3L_V_SWING_V,
    z_term_ohm: Optional[float] = None,
) -> MtlModalResult:
    """Exact modal propagation for a lossless inhomogeneous M-conductor transmission line.

    Solves the coupled telegrapher equations via symmetric Cholesky/eigenmode decomposition
    of ``S = L^{1/2} C L^{1/2}`` to obtain exact modal velocities, frequency-domain 2M-port
    S-parameters (S31/S41 at ``freq_hz``), and centered-IFFT causal time-domain NEXT/FEXT
    for single-aggressor and worst-case simultaneous multi-aggressor switching.
    """
    m = c_mat.shape[0]
    length_m = max(float(length_m), 1e-6)

    # Symmetric positive definite square root L^{1/2} and L^{-1/2}
    evals_l, evecs_l = np.linalg.eigh(0.5 * (l_mat + l_mat.T))
    evals_l = np.maximum(evals_l, 1e-18)
    sqrt_l = np.sqrt(evals_l)
    l_half = (evecs_l * sqrt_l[None, :]) @ evecs_l.T
    l_invhalf = (evecs_l / sqrt_l[None, :]) @ evecs_l.T

    s_mat = 0.5 * (l_half @ c_mat @ l_half + (l_half @ c_mat @ l_half).T)
    lam, q = np.linalg.eigh(s_mat)
    lam = np.maximum(lam, 1e-24)
    v_m = 1.0 / np.sqrt(lam)  # m/s
    dly_m = 1e9 / v_m  # ps/mm

    tv = l_half @ q
    tv_inv = q.T @ l_invhalf
    ti = l_invhalf @ q
    ti_inv = q.T @ l_half
    zc = (l_half @ q * v_m[None, :]) @ q.T @ l_half
    yc = (l_invhalf @ q / v_m[None, :]) @ q.T @ l_invhalf

    if z_term_ohm is None:
        z_term = float(np.sqrt(np.trace(l_mat) / np.trace(c_mat)))
    else:
        z_term = float(z_term_ohm)
    z0_mat = z_term * np.eye(m, dtype=np.float64)
    y0_mat = (1.0 / z_term) * np.eye(m, dtype=np.float64)

    def _s_params(freqs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        theta = (2.0 * np.pi * freqs[:, None] * length_m) / v_m[None, :]
        ct = np.cos(theta)
        st = np.sin(theta)
        a_m = np.einsum("ij,fj,jk->fik", tv, ct, tv_inv)
        b_m = 1j * np.einsum("ij,fj,jk,kl->fil", tv, st, tv_inv, zc)
        c_abcd = 1j * np.einsum("ij,jk,fk,kl->fil", yc, tv, st, tv_inv)
        d_m = np.einsum("ij,fj,jk->fik", ti, ct, ti_inv)
        mat = a_m + b_m @ y0_mat + z0_mat @ c_abcd + z0_mat @ d_m @ y0_mat
        rhs = np.broadcast_to(
            2.0 * np.eye(m, dtype=np.complex128), (len(freqs), m, m)
        ).copy()
        s_fe = np.linalg.solve(mat, rhs)
        s_ne = (a_m + b_m @ y0_mat) @ s_fe
        return s_ne, s_fe

    s_ne_f, s_fe_f = _s_params(np.array([freq_hz], dtype=np.float64))
    s_ne_800 = s_ne_f[0]
    s_fe_800 = s_fe_f[0]

    aggressors = [idx for idx in range(m) if idx != victim_idx]
    if not aggressors:
        return MtlModalResult(
            z_c=zc,
            modal_velocities_m_per_s=v_m,
            modal_delays_ps_per_mm=dly_m,
            s_ne_800mhz=s_ne_800,
            s_fe_800mhz=s_fe_800,
            s31_800mhz_db=-120.0,
            s41_800mhz_db=-120.0,
            next_peak_mv=0.0,
            next_peak_pct_swing=0.0,
            fext_peak_mv=0.0,
            fext_peak_pct_swing=0.0,
            multi_agg_next_peak_mv=0.0,
            multi_agg_next_pct_swing=0.0,
            multi_agg_fext_peak_mv=0.0,
            multi_agg_fext_pct_swing=0.0,
            z_term_ohm=z_term,
        )

    s31_lin = max(abs(s_ne_800[victim_idx, a]) for a in aggressors)
    s41_lin = max(abs(s_fe_800[victim_idx, a]) for a in aggressors)
    s31_db = 20.0 * math.log10(max(s31_lin, 1e-12))
    s41_db = 20.0 * math.log10(max(s41_lin, 1e-12))

    # Time-domain causal modal waveforms via centered Gaussian-edge step (10-90% rise = tr_s).
    # Centering at t0_shift eliminates negative-time wraparound completely.
    td_max = length_m / float(np.min(v_m))
    t_win = max(8.0 * td_max, 14.0 * tr_s, 2.5e-9)
    n_fft = 2048
    dt = t_win / n_fft
    freqs = np.fft.rfftfreq(n_fft, d=dt)
    omega = 2.0 * np.pi * freqs
    sigma = tr_s / 2.5631031311
    t0_shift = 0.25 * t_win
    step_kernel = np.exp(-0.5 * (omega * sigma) ** 2) * np.exp(-1j * omega * t0_shift)

    s_ne_w, s_fe_w = _s_params(freqs)

    v_ne_by_agg: List[np.ndarray] = []
    v_fe_by_agg: List[np.ndarray] = []
    for a in aggressors:
        h_ne = np.fft.irfft(s_ne_w[:, victim_idx, a] * step_kernel, n=n_fft)
        h_fe = np.fft.irfft(s_fe_w[:, victim_idx, a] * step_kernel, n=n_fft)
        v_ne_by_agg.append(v_swing * np.cumsum(h_ne) * 1000.0)
        v_fe_by_agg.append(v_swing * np.cumsum(h_fe) * 1000.0)

    next_single = max(float(np.max(np.abs(v))) for v in v_ne_by_agg)
    fext_single = max(float(np.max(np.abs(v))) for v in v_fe_by_agg)

    # Exact worst-case simultaneous switching superposition across aggressors:
    # max over polarity choices s_a in {-1, +1} of |sum_a s_a v_a(t)| = max_t sum_a |v_a(t)|.
    v_ne_multi = np.sum(np.abs(np.vstack(v_ne_by_agg)), axis=0)
    v_fe_multi = np.sum(np.abs(np.vstack(v_fe_by_agg)), axis=0)
    next_multi = float(np.max(v_ne_multi))
    fext_multi = float(np.max(v_fe_multi))

    inv_swing_pct = 100.0 / (v_swing * 1000.0)
    return MtlModalResult(
        z_c=zc,
        modal_velocities_m_per_s=v_m,
        modal_delays_ps_per_mm=dly_m,
        s_ne_800mhz=s_ne_800,
        s_fe_800mhz=s_fe_800,
        s31_800mhz_db=s31_db,
        s41_800mhz_db=s41_db,
        next_peak_mv=next_single,
        next_peak_pct_swing=next_single * inv_swing_pct,
        fext_peak_mv=fext_single,
        fext_peak_pct_swing=fext_single * inv_swing_pct,
        multi_agg_next_peak_mv=next_multi,
        multi_agg_next_pct_swing=next_multi * inv_swing_pct,
        multi_agg_fext_peak_mv=fext_multi,
        multi_agg_fext_pct_swing=fext_multi * inv_swing_pct,
        z_term_ohm=z_term,
    )


def _lut_disk_path(xsec: StackupCrossSection) -> Path:
    cache_dir = Path(tempfile.gettempdir()) / "ddr_router_em"
    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(
        f"{_SOLVER_CACHE_VERSION}|{xsec.cache_key()}".encode("utf-8")
    ).hexdigest()[:16]
    return cache_dir / f"lut_{xsec.stackup}_{xsec.mode}_{digest}.npz"


class EmFieldLut:
    """Memoized PDE-backed LUT with cubic/PCHIP interpolation over (w, s)."""

    def __init__(self, xsec: StackupCrossSection) -> None:
        self.xsec = xsec
        self.se_w = np.array(
            [0.060, 0.080, 0.100, 0.120, 0.140, 0.165, 0.200, 0.250, 0.300, 0.340, 0.400, 0.480, 0.600],
            dtype=np.float64,
        )
        self.dp_w = np.array(
            [0.080, 0.100, 0.120, 0.140, 0.180, 0.240, 0.340, 0.480],
            dtype=np.float64,
        )
        self.dp_s = np.array(
            [0.060, 0.090, 0.120, 0.160, 0.200, 0.280, 0.400, 0.600, 0.900, 1.500],
            dtype=np.float64,
        )

        self._load_or_build()
        self._build_interpolators()

    def _load_or_build(self) -> None:
        disk_path = _lut_disk_path(self.xsec)
        if disk_path.exists():
            try:
                data = np.load(disk_path)
                if (
                    data["se_w"].shape == self.se_w.shape
                    and data["dp_w"].shape == self.dp_w.shape
                    and data["dp_s"].shape == self.dp_s.shape
                ):
                    self.se_z0 = data["se_z0"]
                    self.se_delay = data["se_delay"]
                    self.se_er_eff = data["se_er_eff"]
                    self.se_c11 = data["se_c11"]
                    self.se_l11 = data["se_l11"]
                    self.dp_c11 = data["dp_c11"]
                    self.dp_c12 = data["dp_c12"]
                    self.dp_l11 = data["dp_l11"]
                    self.dp_l12 = data["dp_l12"]
                    self.dp_zdiff = data["dp_zdiff"]
                    self.dp_ze = data["dp_ze"]
                    self.dp_zo = data["dp_zo"]
                    self.dp_delay_odd = data["dp_delay_odd"]
                    self.dp_delay_even = data["dp_delay_even"]
                    self.dp_er_odd = data["dp_er_odd"]
                    return
            except Exception:
                pass

        # Solve real 2D Laplace PDE across every LUT point concurrently (SuperLU releases the GIL)
        nw = len(self.se_w)
        nw2, ns2 = len(self.dp_w), len(self.dp_s)
        self.se_z0 = np.zeros(nw)
        self.se_delay = np.zeros(nw)
        self.se_er_eff = np.zeros(nw)
        self.se_c11 = np.zeros(nw)
        self.se_l11 = np.zeros(nw)
        self.dp_c11 = np.zeros((nw2, ns2))
        self.dp_c12 = np.zeros((nw2, ns2))
        self.dp_l11 = np.zeros((nw2, ns2))
        self.dp_l12 = np.zeros((nw2, ns2))
        self.dp_zdiff = np.zeros((nw2, ns2))
        self.dp_ze = np.zeros((nw2, ns2))
        self.dp_zo = np.zeros((nw2, ns2))
        self.dp_delay_odd = np.zeros((nw2, ns2))
        self.dp_delay_even = np.zeros((nw2, ns2))
        self.dp_er_odd = np.zeros((nw2, ns2))

        pde_workers = max(1, min(4, os.cpu_count() or 2))

        def _solve_se_job(idx_i: int) -> Tuple[int, float, float, float, float, float]:
            w = float(self.se_w[idx_i])
            sol = solve_2d_laplace_fvm([(-0.5 * w, 0.5 * w)], self.xsec, fine_mm=0.005, ratio=1.26)
            c11 = float(sol.C[0, 0])
            l11 = float(sol.L[0, 0])
            vp = 1.0 / math.sqrt(l11 * c11)
            return idx_i, c11, l11, math.sqrt(l11 / c11), 1e9 / vp, (C_LIGHT_M_PER_S / vp) ** 2

        def _solve_dp_job(ij: Tuple[int, int]) -> Tuple[int, int, float, float, float, float, float, float, float, float, float, float]:
            i, j = ij
            w = float(self.dp_w[i])
            s = float(self.dp_s[j])
            conds = [(-0.5 * s - w, -0.5 * s), (0.5 * s, 0.5 * s + w)]
            sol = solve_2d_laplace_fvm(conds, self.xsec, fine_mm=0.0055, ratio=1.28)
            c11, c12 = float(sol.C[0, 0]), float(sol.C[0, 1])
            l11, l12 = float(sol.L[0, 0]), float(sol.L[0, 1])
            c_e, c_o = c11 + c12, c11 - c12
            l_e, l_o = l11 + l12, l11 - l12
            z_e = math.sqrt(l_e / c_e)
            z_o = math.sqrt(l_o / c_o)
            vp_e = 1.0 / math.sqrt(l_e * c_e)
            vp_o = 1.0 / math.sqrt(l_o * c_o)
            return i, j, c11, c12, l11, l12, z_e, z_o, 2.0 * z_o, 1e9 / vp_o, 1e9 / vp_e, (C_LIGHT_M_PER_S / vp_o) ** 2

        dp_jobs = [(i, j) for i in range(nw2) for j in range(ns2)]
        with ThreadPoolExecutor(max_workers=pde_workers) as pool:
            se_results = list(pool.map(_solve_se_job, range(nw)))
            dp_results = list(pool.map(_solve_dp_job, dp_jobs))

        for i, c11, l11, z0, dly, er_eff in se_results:
            self.se_c11[i] = c11
            self.se_l11[i] = l11
            self.se_z0[i] = z0
            self.se_delay[i] = dly
            self.se_er_eff[i] = er_eff

        for i, j, c11, c12, l11, l12, z_e, z_o, zdiff, dly_o, dly_e, er_o in dp_results:
            self.dp_c11[i, j] = c11
            self.dp_c12[i, j] = c12
            self.dp_l11[i, j] = l11
            self.dp_l12[i, j] = l12
            self.dp_ze[i, j] = z_e
            self.dp_zo[i, j] = z_o
            self.dp_zdiff[i, j] = zdiff
            self.dp_delay_odd[i, j] = dly_o
            self.dp_delay_even[i, j] = dly_e
            self.dp_er_odd[i, j] = er_o

        try:
            tmp_path = disk_path.with_suffix(f".{os.getpid()}.tmp.npz")
            np.savez(
                tmp_path,
                se_w=self.se_w,
                dp_w=self.dp_w,
                dp_s=self.dp_s,
                se_z0=self.se_z0,
                se_delay=self.se_delay,
                se_er_eff=self.se_er_eff,
                se_c11=self.se_c11,
                se_l11=self.se_l11,
                dp_c11=self.dp_c11,
                dp_c12=self.dp_c12,
                dp_l11=self.dp_l11,
                dp_l12=self.dp_l12,
                dp_zdiff=self.dp_zdiff,
                dp_ze=self.dp_ze,
                dp_zo=self.dp_zo,
                dp_delay_odd=self.dp_delay_odd,
                dp_delay_even=self.dp_delay_even,
                dp_er_odd=self.dp_er_odd,
            )
            os.replace(tmp_path, disk_path)
        except Exception:
            pass

    def _build_interpolators(self) -> None:
        self._se_z0 = PchipInterpolator(self.se_w, self.se_z0, extrapolate=True)
        self._se_delay = PchipInterpolator(self.se_w, self.se_delay, extrapolate=True)
        self._se_er = PchipInterpolator(self.se_w, self.se_er_eff, extrapolate=True)

        pts = (self.dp_w, self.dp_s)
        kw = dict(method="cubic", bounds_error=False, fill_value=None)
        self._dp_zdiff = RegularGridInterpolator(pts, self.dp_zdiff, **kw)
        self._dp_zo = RegularGridInterpolator(pts, self.dp_zo, **kw)
        self._dp_ze = RegularGridInterpolator(pts, self.dp_ze, **kw)
        self._dp_delay_odd = RegularGridInterpolator(pts, self.dp_delay_odd, **kw)
        self._dp_delay_even = RegularGridInterpolator(pts, self.dp_delay_even, **kw)
        self._dp_er_odd = RegularGridInterpolator(pts, self.dp_er_odd, **kw)
        self._dp_c11_pf = RegularGridInterpolator(pts, self.dp_c11 * 1e12, **kw)
        self._dp_c12_pf = RegularGridInterpolator(pts, self.dp_c12 * 1e12, **kw)
        self._dp_l11_nh = RegularGridInterpolator(pts, self.dp_l11 * 1e9, **kw)
        self._dp_l12_nh = RegularGridInterpolator(pts, self.dp_l12 * 1e9, **kw)

    def _clamp_dp(self, w_mm: float, s_mm: float) -> np.ndarray:
        wc = float(np.clip(w_mm, self.dp_w[0], self.dp_w[-1]))
        sc = float(np.clip(s_mm, self.dp_s[0], self.dp_s[-1]))
        return np.array([[wc, sc]], dtype=np.float64)

    def se_query(self, width_mm: float) -> Tuple[float, float, float]:
        """Return (Z0_ohm, delay_ps_per_mm, er_eff) interpolated from 2D PDE LUT."""
        wc = float(np.clip(width_mm, self.se_w[0], self.se_w[-1]))
        z0 = float(self._se_z0(wc))
        dly = float(self._se_delay(wc))
        er_eff = float(self._se_er(wc))
        return z0, dly, max(1.0, er_eff)

    def diff_query(self, width_mm: float, gap_mm: float) -> Tuple[float, float, float, float]:
        """Return (Zdiff_ohm, Z_odd_ohm, delay_odd_ps_per_mm, er_eff_odd)."""
        pt = self._clamp_dp(width_mm, gap_mm)
        return (
            float(self._dp_zdiff(pt)[0]),
            float(self._dp_zo(pt)[0]),
            float(self._dp_delay_odd(pt)[0]),
            max(1.0, float(self._dp_er_odd(pt)[0])),
        )

    def pair_cl_matrices(self, width_mm: float, gap_mm: float) -> Tuple[np.ndarray, np.ndarray]:
        """Return interpolated 2x2 Maxwell (C, L) matrices for symmetric coupled pair."""
        pt = self._clamp_dp(width_mm, gap_mm)
        c11 = float(self._dp_c11_pf(pt)[0]) * 1e-12
        c12 = min(-1e-18, float(self._dp_c12_pf(pt)[0]) * 1e-12)
        l11 = float(self._dp_l11_nh(pt)[0]) * 1e-9
        l12 = max(1e-18, float(self._dp_l12_nh(pt)[0]) * 1e-9)
        # Enforce strict physical positivity / diagonal dominance against spline overshoot
        if c11 <= abs(c12) * 1.001:
            c12 = -0.95 * c11
        if l11 <= l12 * 1.001:
            l12 = 0.95 * l11
        c_mat = np.array([[c11, c12], [c12, c11]], dtype=np.float64)
        l_mat = np.array([[l11, l12], [l12, l11]], dtype=np.float64)
        return c_mat, l_mat

    def pair_cl_matrices_general(
        self,
        w_a_mm: float,
        w_b_mm: float,
        gap_mm: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return 2x2 (C, L) matrices; exact 2D PDE when widths differ noticeably."""
        if abs(w_a_mm - w_b_mm) <= 0.015:
            return self.pair_cl_matrices(0.5 * (w_a_mm + w_b_mm), gap_mm)
        key = (
            self.xsec.cache_key(),
            round(w_a_mm, 3),
            round(w_b_mm, 3),
            round(gap_mm, 3),
        )
        cached = _DIRECT_PDE_CACHE.get(key)
        if cached is not None:
            return cached
        conds = [(-0.5 * gap_mm - w_a_mm, -0.5 * gap_mm), (0.5 * gap_mm, 0.5 * gap_mm + w_b_mm)]
        sol = solve_2d_laplace_fvm(conds, self.xsec, fine_mm=0.006, ratio=1.28)
        _DIRECT_PDE_CACHE[key] = (sol.C, sol.L)
        return sol.C, sol.L


def get_em_lut(
    stackup: str = "JLC04161H-3313",
    layer: str = "F.Cu",
) -> EmFieldLut:
    """Get or build the memoized PDE-backed LUT for (stackup, layer)."""
    st = normalize_stackup_name(stackup)
    lyr = _normalize_layer(layer)
    xsec = build_cross_section(st, lyr)
    key = xsec.cache_key()
    with _LUT_LOCK:
        lut = _LUT_MEMORY_CACHE.get(key)
        if lut is None:
            lut = EmFieldLut(xsec)
            _LUT_MEMORY_CACHE[key] = lut
        return lut


def em_delay_ps_per_mm(
    width_mm: float,
    layer: str = "F.Cu",
    stackup: str = "JLC04161H-3313",
    *,
    is_diff: bool = False,
    gap_mm: Optional[float] = None,
) -> float:
    """Fast EM-derived propagation delay (ps/mm) for skew evaluators."""
    lut = get_em_lut(stackup, layer)
    if is_diff:
        g = gap_mm if gap_mm is not None and gap_mm > 0 else lut.xsec.nominal_diff_g_mm
        _, _, dly_odd, _ = lut.diff_query(width_mm, g)
        return dly_odd
    _, dly_se, _ = lut.se_query(width_mm)
    return dly_se


def em_phase_velocity_mm_per_ns(
    width_mm: float,
    layer: str = "F.Cu",
    stackup: str = "JLC04161H-3313",
    *,
    is_diff: bool = False,
    gap_mm: Optional[float] = None,
) -> float:
    """Fast EM-derived phase velocity (mm/ns) for skew evaluators."""
    dly = em_delay_ps_per_mm(
        width_mm, layer=layer, stackup=stackup, is_diff=is_diff, gap_mm=gap_mm
    )
    return 1000.0 / max(dly, 1e-6)


def em_impedance_ohm(
    width_mm: float,
    layer: str = "F.Cu",
    stackup: str = "JLC04161H-3313",
    *,
    is_diff: bool = False,
    gap_mm: Optional[float] = None,
) -> float:
    """Fast EM-derived characteristic impedance Z0 or Zdiff (Ohm)."""
    lut = get_em_lut(stackup, layer)
    if is_diff:
        g = gap_mm if gap_mm is not None and gap_mm > 0 else lut.xsec.nominal_diff_g_mm
        zdiff, _, _, _ = lut.diff_query(width_mm, g)
        return zdiff
    z0, _, _ = lut.se_query(width_mm)
    return z0


def em_via_delay_ps(
    board_thickness_mm: float = 1.60,
    stackup: str = "JLC04161H-3313",
) -> float:
    """Effective through-hole via barrel + pad transition delay (ps)."""
    xsec = build_cross_section(stackup, "F.Cu")
    t_barrel_ps = 1000.0 * board_thickness_mm * math.sqrt(xsec.core_er) / C_LIGHT_MM_PER_NS
    # Lumped 0.20/0.40 mm via LC estimate (L~0.9 nH, C~0.32 pF) blended with barrel flight
    t_lc_ps = math.sqrt(0.90 * 0.32) * 31.6227766 * 0.56
    return round(0.5 * (t_barrel_ps + t_lc_ps), 2)


# ---------------------------------------------------------------------------
# Parallel trace coupling, reference-plane void, and accordion extraction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ParallelOverlap:
    idx_a: int
    idx_b: int
    layer: str
    overlap_mm: float
    gap_mm: float
    signed_offset_mm: float  # center-to-center signed perpendicular offset (b - a)
    t0_a: float
    t1_a: float


def _extract_parallel_overlaps(
    segs: Sequence[TraceSegment],
    *,
    max_gap_mm: float = DEFAULT_MAX_COUPLE_GAP_MM,
    min_overlap_mm: float = DEFAULT_MIN_OVERLAP_MM,
    same_net_only: bool = False,
    diff_net_only: bool = True,
    max_angle_deg: float = 12.0,
) -> List[_ParallelOverlap]:
    """Extract parallel segment pairs on the same layer using Shapely STRtree."""
    if not segs:
        return []
    cos_thresh = math.cos(math.radians(max_angle_deg))
    by_layer: Dict[str, List[int]] = defaultdict(list)
    for idx, s in enumerate(segs):
        if s.length_mm >= 0.05:
            by_layer[s.layer].append(idx)

    overlaps: List[_ParallelOverlap] = []
    for layer, idxs in by_layer.items():
        if len(idxs) < 2:
            continue
        lines = [
            LineString([(segs[i].start.x, segs[i].start.y), (segs[i].end.x, segs[i].end.y)])
            for i in idxs
        ]
        # Precompute unit tangents, normals, lengths
        meta = []
        for i in idxs:
            s = segs[i]
            dx = s.end.x - s.start.x
            dy = s.end.y - s.start.y
            length = math.hypot(dx, dy)
            ux, uy = dx / length, dy / length
            meta.append((s.start.x, s.start.y, ux, uy, length, s.width_mm, s.net_id))

        tree = STRtree(lines)
        for loc_a, idx_a in enumerate(idxs):
            ax, ay, ux, uy, len_a, wa, net_a = meta[loc_a]
            search_pad = max_gap_mm + wa + 0.5
            query_box = lines[loc_a].buffer(search_pad, cap_style=2)
            cand_locs = tree.query(query_box)
            nx, ny = -uy, ux
            for loc_b in cand_locs:
                if loc_b <= loc_a:
                    continue
                bx, by, vx, vy, len_b, wb, net_b = meta[loc_b]
                if diff_net_only and net_a == net_b:
                    continue
                if same_net_only and net_a != net_b:
                    continue
                if abs(ux * vx + uy * vy) < cos_thresh:
                    continue

                # Project b endpoints onto a's frame
                rx0, ry0 = bx - ax, by - ay
                bx1 = bx + vx * len_b
                by1 = by + vy * len_b
                rx1, ry1 = bx1 - ax, by1 - ay
                t_b0 = rx0 * ux + ry0 * uy
                t_b1 = rx1 * ux + ry1 * uy
                lo = max(0.0, min(t_b0, t_b1))
                hi = min(len_a, max(t_b0, t_b1))
                ov = hi - lo
                if ov < min_overlap_mm:
                    continue

                d0 = rx0 * nx + ry0 * ny
                d1 = rx1 * nx + ry1 * ny
                # Evaluate signed perp offset at overlap midpoint for robustness
                t_mid = 0.5 * (lo + hi)
                if abs(t_b1 - t_b0) > 1e-9:
                    alpha = (t_mid - t_b0) / (t_b1 - t_b0)
                    d_mid = d0 + alpha * (d1 - d0)
                else:
                    d_mid = 0.5 * (d0 + d1)
                gap = abs(d_mid) - 0.5 * (wa + wb)
                if gap <= 0.005 or gap > max_gap_mm:
                    continue

                # For same-net meander legs, skip colinear/connected corners (tiny gap & touching)
                if same_net_only:
                    sa = segs[idx_a]
                    sb = segs[idxs[loc_b]]
                    if (
                        sa.start.distance_to(sb.start) < 1e-3
                        or sa.start.distance_to(sb.end) < 1e-3
                        or sa.end.distance_to(sb.start) < 1e-3
                        or sa.end.distance_to(sb.end) < 1e-3
                    ):
                        continue

                overlaps.append(
                    _ParallelOverlap(
                        idx_a=idx_a,
                        idx_b=idxs[loc_b],
                        layer=layer,
                        overlap_mm=ov,
                        gap_mm=gap,
                        signed_offset_mm=d_mid,
                        t0_a=lo,
                        t1_a=hi,
                    )
                )
    return overlaps


def _adjacent_reference_plane_map(stackup: StackupName) -> Dict[str, str]:
    """Map each active signal layer to its nearest reference plane layer in stack order."""
    cfg = build_preset_config(stackup_preset=stackup, impedance_profile="50_100")
    planes = cfg.stackup.plane_layers
    if not planes:
        return {}
    active_set = set(cfg.stackup.signal_layers) | set(planes.keys())
    ordered = [lyr for lyr in _ALL_COPPER_ORDER if lyr in active_set]
    idx_map = {lyr: idx for idx, lyr in enumerate(ordered)}
    plane_list = [lyr for lyr in ordered if lyr in planes]
    if not plane_list:
        return {}
    ref_map: Dict[str, str] = {}
    for sig in cfg.stackup.signal_layers:
        s_idx = idx_map.get(sig, 0)
        best_plane = min(
            plane_list,
            key=lambda pl: (
                abs(idx_map[pl] - s_idx),
                0 if planes[pl].role == "ground_ref" else 1,
            ),
        )
        ref_map[sig] = best_plane
    return ref_map


def _analyze_ref_plane_crossings(
    board: BoardModel,
    hs_segs: Sequence[TraceSegment],
    *,
    stackup: StackupName = "JLC04161H-3313",
) -> Tuple[int, float, int, float]:
    """Detect HS segments crossing true plane voids/splits vs via antipads.

    On plane-less 2-layer boards (``JLC02161H-2L`` or 0 inner planes with ``len(board.zones) == 0``),
    skips missing inner-plane void penalties cleanly and returns ``ref_plane_coverage_pct = 100.0``.

    Returns ``(void_crossings, void_length_mm, antipad_crossings, coverage_pct)``.
    """
    has_inner_cu_decl = any(
        name.startswith("In") and name.endswith(".Cu") for name in board.layers
    )
    if stackup == "JLC02161H-2L" or (
        len(board.zones) == 0 and len(board.layers) > 0 and not has_inner_cu_decl
    ):
        return 0, 0.0, 0, 100.0

    layer_to_ref = _adjacent_reference_plane_map(stackup)
    if not layer_to_ref:
        return 0, 0.0, 0, 100.0

    ref_macro_poly: Dict[str, Optional[Polygon]] = {}
    ref_antipad_trees: Dict[str, Optional[STRtree]] = {}

    for ref_lyr in sorted(set(layer_to_ref.values())):
        zones = board.get_zones_on_layer(ref_lyr)
        if not zones:
            ref_macro_poly[ref_lyr] = None
            ref_antipad_trees[ref_lyr] = None
            continue
        ranked = sorted(
            zones,
            key=lambda z: sum(p.area for p in z.active_polygons),
            reverse=True,
        )
        primary = ranked[0]
        prim_net = primary.net_name
        same_net_zones = [z for z in zones if z.net_name == prim_net]
        same_net_polys = [p for z in same_net_zones for p in z.active_polygons if p.area > 0]
        if not same_net_polys:
            ref_macro_poly[ref_lyr] = None
            ref_antipad_trees[ref_lyr] = None
            continue

        # Build macro solid plane (keep large cutouts >= 1.0 mm^2, absorb tiny via antipads)
        # AND collect small interior holes (< 1.0 mm^2) as explicit antipad polygons.
        macro_pieces: List[Any] = []
        antipads: List[Polygon] = []
        for p in same_net_polys:
            large_holes = []
            for ring in p.interiors:
                hole = Polygon(ring)
                if hole.area >= 1.0:
                    large_holes.append(ring)
                elif hole.area > 1e-4:
                    antipads.append(hole)
            macro_pieces.append(Polygon(p.exterior, large_holes))
        macro_union = unary_union(macro_pieces)

        # Also subtract secondary split-plane islands (e.g., VTT on In2.Cu) if inside macro
        other_polys = [
            p for z in zones if z.net_name != prim_net for p in z.active_polygons if p.area >= 1.0
        ]
        if other_polys:
            macro_union = macro_union.difference(unary_union(other_polys))
        ref_macro_poly[ref_lyr] = macro_union

        # When zones are unfilled (no filled_polygons), synthesize non-ref drill antipads
        prim_net_ids = {z.net_id for z in same_net_zones}
        if not primary.filled_polygons:
            for v in board.vias:
                if v.net_id not in prim_net_ids:
                    r = 0.5 * v.drill_mm + 0.15
                    antipads.append(Point(v.pos.x, v.pos.y).buffer(r, quad_segs=6))
            for fp in board.footprints.values():
                for pad in fp.pads:
                    if pad.pad_type in {"thru_hole", "np_thru_hole"} and pad.net_id not in prim_net_ids:
                        r = 0.5 * max(pad.drill_mm, 0.25) + 0.15
                        antipads.append(Point(pad.pos.x, pad.pos.y).buffer(r, quad_segs=6))
        ref_antipad_trees[ref_lyr] = STRtree(antipads) if antipads else None

    total_outer_mm = 0.0
    void_crossings = 0
    void_length_mm = 0.0
    antipad_crossings = 0

    for seg in hs_segs:
        ref_lyr = layer_to_ref.get(seg.layer)
        if ref_lyr is None:
            continue
        seg_len = seg.length_mm
        if seg_len <= 1e-6:
            continue
        total_outer_mm += seg_len
        macro = ref_macro_poly.get(ref_lyr)
        if macro is None:
            void_crossings += 1
            void_length_mm += seg_len
            continue
        line = LineString([(seg.start.x, seg.start.y), (seg.end.x, seg.end.y)])
        if not macro.covers(line):
            inside = line.intersection(macro)
            outside_len = max(0.0, seg_len - float(inside.length))
            if outside_len > 0.01:
                void_crossings += 1
                void_length_mm += outside_len
        tree = ref_antipad_trees.get(ref_lyr)
        if tree is not None:
            hits = tree.query(line, predicate="intersects")
            if len(hits) > 0:
                antipad_crossings += int(len(hits))

    if total_outer_mm <= 1e-6:
        return 0, 0.0, 0, 100.0
    coverage_pct = 100.0 * max(0.0, total_outer_mm - void_length_mm) / total_outer_mm
    return void_crossings, void_length_mm, antipad_crossings, coverage_pct


@dataclass(frozen=True)
class EmEvaluationResult:
    """Comprehensive 2D Laplace PDE + MTL evaluation output for a single PCB."""

    stackup: str
    solver_method: str
    # Single-ended impedance distribution
    se_z0_mean_ohm: float
    se_z0_median_ohm: float
    se_z0_std_ohm: float
    se_z0_min_ohm: float
    se_z0_max_ohm: float
    se_z0_in_10pct_len_pct: float
    se_z0_rms_err_ohm: float
    se_z0_worst_err_ohm: float
    # Differential pair impedance distribution
    diff_zdiff_mean_ohm: float
    diff_zdiff_min_ohm: float
    diff_zdiff_max_ohm: float
    diff_zdiff_in_10pct_len_pct: float
    diff_zdiff_rms_err_ohm: float
    diff_zdiff_worst_err_ohm: float
    diff_coupled_length_mm: float
    # Crosstalk (worst single aggressor -> victim)
    coupled_pairs_count: int
    tight_coupled_length_mm: float
    worst_next_mv: float
    worst_next_pct_swing: float
    worst_fext_mv: float
    worst_fext_pct_swing: float
    worst_s31_800mhz_db: float
    worst_s41_800mhz_db: float
    worst_pair_aggressor: str
    worst_pair_victim: str
    worst_pair_layer: str
    worst_pair_gap_mm: float
    worst_pair_length_mm: float
    # Multi-aggressor simultaneous switching worst victim (true M-conductor 2D PDE)
    multi_agg_worst_next_mv: float
    multi_agg_worst_next_pct_swing: float
    multi_agg_worst_fext_mv: float
    multi_agg_worst_fext_pct_swing: float
    multi_agg_victim_net: str
    multi_agg_count: int
    # Reference plane integrity
    ref_plane_void_crossings: int
    ref_plane_void_length_mm: float
    ref_plane_antipad_crossings: int
    ref_plane_coverage_pct: float
    # Phase velocity & effective permittivity (nominal 50/100 traces from PDE)
    vp_se_mm_per_ns: float
    delay_se_ps_per_mm: float
    er_eff_se: float
    vp_diff_odd_mm_per_ns: float
    delay_diff_odd_ps_per_mm: float
    er_eff_diff_odd: float
    # Accordion self-coupling push-out
    accordion_self_coupled_length_mm: float
    accordion_avg_gap_mm: float
    accordion_delay_pushout_ps: float
    accordion_impedance_drop_ohm: float
    # Solver metadata
    inner_layer_hs_length_mm: float
    pde_solves_performed: int
    runtime_s: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _evaluate_em_pair(
    board: BoardModel,
    stackup: str = "JLC04161H-3313",
    *,
    v_swing_v: float = DDR3L_V_SWING_V,
    rise_time_s: float = DDR3L_RISE_TIME_S,
    freq_hz: float = DDR3L_XTALK_FREQ_HZ,
    max_couple_gap_mm: float = DEFAULT_MAX_COUPLE_GAP_MM,
    max_multi_agg_clusters: int = 5,
) -> Tuple[EmEvaluationResult, EmCrosstalkImpedanceMetrics]:
    """Single-pass 2D Laplace PDE + MTL evaluation returning both internal & contract metrics."""
    t_start = time.perf_counter()
    st = normalize_stackup_name(stackup)
    cfg_st = build_preset_config(stackup_preset=st, impedance_profile="50_100")
    plane_layer_set = set(cfg_st.stackup.plane_layers.keys())
    lut_outer = get_em_lut(st, "F.Cu")
    xsec_outer = lut_outer.xsec

    hs_ids = board.ddr_groups.all_ddr_net_ids
    diff_ids: set[int] = set()
    diff_partner: Dict[int, int] = {}
    for cp in board.ddr_groups.clock_pairs:
        diff_ids.update((cp.pos_net_id, cp.neg_net_id))
        diff_partner[cp.pos_net_id] = cp.neg_net_id
        diff_partner[cp.neg_net_id] = cp.pos_net_id
    for bl in board.ddr_groups.byte_lanes.values():
        if bl.dqs_pair is not None:
            diff_ids.update((bl.dqs_pair.pos_net_id, bl.dqs_pair.neg_net_id))
            diff_partner[bl.dqs_pair.pos_net_id] = bl.dqs_pair.neg_net_id
            diff_partner[bl.dqs_pair.neg_net_id] = bl.dqs_pair.pos_net_id

    hs_segs = [s for s in board.segments if s.net_id in hs_ids and s.length_mm > 1e-5]
    inner_len_mm = 0.0
    plane_layer_hs_len_mm = 0.0
    luts_by_layer: Dict[str, EmFieldLut] = {"F.Cu": lut_outer, "B.Cu": lut_outer}
    for s in hs_segs:
        norm_l = _normalize_layer(s.layer)
        if norm_l in _INNER_COPPER_SET:
            inner_len_mm += s.length_mm
        if norm_l in plane_layer_set:
            plane_layer_hs_len_mm += s.length_mm
        if norm_l not in luts_by_layer:
            luts_by_layer[norm_l] = get_em_lut(st, norm_l)

    def _lut_for(layer: str) -> EmFieldLut:
        norm_l = _normalize_layer(layer)
        lut = luts_by_layer.get(norm_l)
        if lut is None:
            lut = get_em_lut(st, norm_l)
            luts_by_layer[norm_l] = lut
        return lut

    # Nominal EM phase velocity from 2D PDE LUT
    z0_se_nom, dly_se_nom, er_se_nom = lut_outer.se_query(xsec_outer.nominal_se_w_mm)
    zdiff_nom, _, dly_diff_nom, er_diff_nom = lut_outer.diff_query(
        xsec_outer.nominal_diff_w_mm, xsec_outer.nominal_diff_g_mm
    )
    vp_se_nom = 1000.0 / dly_se_nom
    vp_diff_nom = 1000.0 / dly_diff_nom

    # 1. Single-ended Z0(w) length-weighted distribution
    se_z_vals: List[float] = []
    se_lens: List[float] = []
    target_se = xsec_outer.target_se_ohm
    for s in hs_segs:
        if s.net_id in diff_ids:
            continue
        z0, _, _ = _lut_for(s.layer).se_query(s.width_mm)
        se_z_vals.append(z0)
        se_lens.append(s.length_mm)

    if se_lens:
        zw = np.asarray(se_z_vals, dtype=np.float64)
        lw = np.asarray(se_lens, dtype=np.float64)
        total_se_l = float(np.sum(lw))
        w_norm = lw / total_se_l
        se_mean = float(np.sum(zw * w_norm))
        order = np.argsort(zw)
        cdf = np.cumsum(lw[order]) / total_se_l
        se_median = float(zw[order][min(len(zw) - 1, int(np.searchsorted(cdf, 0.5)))])
        se_std = float(math.sqrt(max(0.0, float(np.sum(w_norm * (zw - se_mean) ** 2)))))
        se_min = float(np.min(zw))
        se_max = float(np.max(zw))
        errs = zw - target_se
        se_in_10 = 100.0 * float(np.sum(lw[np.abs(errs) <= 0.10 * target_se])) / total_se_l
        se_rms_err = float(math.sqrt(float(np.sum(w_norm * errs ** 2))))
        se_worst_err = float(np.max(np.abs(errs)))
    else:
        se_mean = se_median = se_min = se_max = target_se
        se_std = se_rms_err = se_worst_err = 0.0
        se_in_10 = 100.0

    # 2. Extract parallel overlaps between different HS nets (covers diff pairs + crosstalk!)
    overlaps = _extract_parallel_overlaps(
        hs_segs,
        max_gap_mm=max_couple_gap_mm,
        min_overlap_mm=DEFAULT_MIN_OVERLAP_MM,
        same_net_only=False,
        diff_net_only=True,
    )

    target_diff = xsec_outer.target_diff_ohm
    diff_z_vals: List[float] = []
    diff_lens: List[float] = []
    pair_agg: Dict[Tuple[int, int, str], List[Tuple[float, float, float, float]]] = defaultdict(list)
    # key -> list of (overlap_mm, gap_mm, w_a, w_b)
    victim_clusters: Dict[Tuple[int, str, int], List[Tuple[float, float, float, float, int]]] = defaultdict(list)
    tight_thresh = 3.0 * xsec_outer.nominal_se_w_mm
    tight_coupled_mm = 0.0

    for ov in overlaps:
        sa = hs_segs[ov.idx_a]
        sb = hs_segs[ov.idx_b]
        na, nb = sa.net_id, sb.net_id
        # Differential partner pair?
        if diff_partner.get(na) == nb:
            zdiff, _, _, _ = _lut_for(ov.layer).diff_query(
                0.5 * (sa.width_mm + sb.width_mm), ov.gap_mm
            )
            diff_z_vals.append(zdiff)
            diff_lens.append(ov.overlap_mm)
            continue

        if ov.gap_mm < tight_thresh:
            tight_coupled_mm += ov.overlap_mm

        key = (min(na, nb), max(na, nb), ov.layer)
        wa, wb = (sa.width_mm, sb.width_mm) if na < nb else (sb.width_mm, sa.width_mm)
        pair_agg[key].append((ov.overlap_mm, ov.gap_mm, wa, wb))

        # Record aggressor positions relative to each victim segment for M-conductor PDE
        victim_clusters[(na, ov.layer, ov.idx_a)].append(
            (ov.overlap_mm, ov.gap_mm, ov.signed_offset_mm, sb.width_mm, nb)
        )
        victim_clusters[(nb, ov.layer, ov.idx_b)].append(
            (ov.overlap_mm, ov.gap_mm, -ov.signed_offset_mm, sa.width_mm, na)
        )

    if diff_lens:
        zd = np.asarray(diff_z_vals, dtype=np.float64)
        ld = np.asarray(diff_lens, dtype=np.float64)
        diff_total_l = float(np.sum(ld))
        wd = ld / diff_total_l
        diff_mean = float(np.sum(zd * wd))
        diff_min = float(np.min(zd))
        diff_max = float(np.max(zd))
        d_errs = zd - target_diff
        diff_in_10 = 100.0 * float(np.sum(ld[np.abs(d_errs) <= 0.10 * target_diff])) / diff_total_l
        diff_rms_err = float(math.sqrt(float(np.sum(wd * d_errs ** 2))))
        diff_worst_err = float(np.max(np.abs(d_errs)))
    else:
        diff_mean = diff_min = diff_max = target_diff
        diff_total_l = 0.0
        diff_rms_err = diff_worst_err = 0.0
        diff_in_10 = 0.0

    # 3. Single-aggressor worst-pair crosstalk (MTL modal propagation on merged pair stats)
    worst_next_mv = 0.0
    worst_next_pct = 0.0
    worst_fext_mv = 0.0
    worst_fext_pct = 0.0
    worst_s31_db = -120.0
    worst_s41_db = -120.0
    worst_agg_name = ""
    worst_vic_name = ""
    worst_layer = ""
    worst_gap_mm = 0.0
    worst_len_mm = 0.0
    pde_solves = 0
    total_coupled_mm = 0.0
    pair_next_pcts: List[float] = []

    # Rank pairs by coupling severity proxy (length / gap^1.5) and evaluate top 40 exactly
    scored_pairs: List[Tuple[float, Tuple[int, int, str], float, float, float, float]] = []
    for key, entries in pair_agg.items():
        tot_l = sum(e[0] for e in entries)
        total_coupled_mm += tot_l
        w_gap = sum(e[0] * e[1] for e in entries) / tot_l
        # Effective worst-case gap biased toward tightest coupled stretch
        min_gap = min(e[1] for e in entries)
        eff_gap = 0.65 * min_gap + 0.35 * w_gap
        wa = sum(e[0] * e[2] for e in entries) / tot_l
        wb = sum(e[0] * e[3] for e in entries) / tot_l
        score = min(tot_l, 25.0) / (eff_gap + 0.05) ** 1.5
        scored_pairs.append((score, key, tot_l, eff_gap, wa, wb))
    scored_pairs.sort(key=lambda item: item[0], reverse=True)

    for _, (na, nb, lyr), tot_l, eff_gap, wa, wb in scored_pairs[:40]:
        lut = _lut_for(lyr)
        before_cache = len(_DIRECT_PDE_CACHE)
        c_mat, l_mat = lut.pair_cl_matrices_general(wa, wb, eff_gap)
        if len(_DIRECT_PDE_CACHE) > before_cache:
            pde_solves += 1
        mtl = solve_mtl_modal(
            c_mat,
            l_mat,
            length_m=tot_l * 1e-3,
            victim_idx=0,
            freq_hz=freq_hz,
            tr_s=rise_time_s,
            v_swing=v_swing_v,
            z_term_ohm=target_se,
        )
        pair_next_pcts.append(mtl.next_peak_pct_swing)
        if mtl.next_peak_mv > worst_next_mv:
            worst_next_mv = mtl.next_peak_mv
            worst_next_pct = mtl.next_peak_pct_swing
            worst_agg_name = board.nets[nb].name if nb in board.nets else f"NET_{nb}"
            worst_vic_name = board.nets[na].name if na in board.nets else f"NET_{na}"
            worst_layer = lyr
            worst_gap_mm = eff_gap
            worst_len_mm = tot_l
        if mtl.fext_peak_mv > worst_fext_mv:
            worst_fext_mv = mtl.fext_peak_mv
            worst_fext_pct = mtl.fext_peak_pct_swing
        if mtl.s31_800mhz_db > worst_s31_db:
            worst_s31_db = mtl.s31_800mhz_db
        if mtl.s41_800mhz_db > worst_s41_db:
            worst_s41_db = mtl.s41_800mhz_db

    # 4. Multi-aggressor worst-case victim (TRUE M-conductor 2D Laplace PDE!)
    multi_next_mv = worst_next_mv
    multi_next_pct = worst_next_pct
    multi_fext_mv = worst_fext_mv
    multi_fext_pct = worst_fext_pct
    multi_vic_name = worst_vic_name
    multi_agg_count = 1 if pair_agg else 0

    ranked_clusters: List[Tuple[float, Tuple[int, str, int], List[Tuple[float, float, float, float, int]]]] = []
    for ckey, aggs in victim_clusters.items():
        # Deduplicate by aggressor net (keep tightest/longest entry)
        by_net: Dict[int, Tuple[float, float, float, float, int]] = {}
        for item in aggs:
            anet = item[4]
            prev = by_net.get(anet)
            if prev is None or (item[0] / (item[1] + 0.05)) > (prev[0] / (prev[1] + 0.05)):
                by_net[anet] = item
        uniq_aggs = list(by_net.values())
        if len(uniq_aggs) < 2:
            continue
        uniq_aggs.sort(key=lambda e: e[1])
        top_aggs = uniq_aggs[:4]
        proxy = sum(e[0] / (e[1] + 0.05) ** 1.4 for e in top_aggs)
        ranked_clusters.append((proxy, ckey, top_aggs))
    ranked_clusters.sort(key=lambda item: item[0], reverse=True)

    for _, (vnet, lyr, seg_idx), top_aggs in ranked_clusters[:max_multi_agg_clusters]:
        v_seg = hs_segs[seg_idx]
        vw = v_seg.width_mm
        # Build non-overlapping cross-section intervals centered at victim (0,0)
        conds: List[Tuple[float, float]] = [(-0.5 * vw, 0.5 * vw)]
        eff_len_mm = 0.0
        for ov_mm, _gap_mm, signed_off, aw, _anet in top_aggs:
            xl = signed_off - 0.5 * aw
            xr = signed_off + 0.5 * aw
            # Guard against overlapping conductor projection from slight skew
            if any(not (xr <= c[0] - 0.01 or xl >= c[1] + 0.01) for c in conds):
                continue
            conds.append((xl, xr))
            eff_len_mm = max(eff_len_mm, ov_mm)
        if len(conds) < 3:
            continue
        lut = _lut_for(lyr)
        key_m = (
            lut.xsec.cache_key(),
            tuple((round(xl, 3), round(xr, 3)) for xl, xr in conds),
        )
        cached_m = _DIRECT_PDE_CACHE.get(key_m)
        if cached_m is not None:
            cm, lm = cached_m
        else:
            sol_m = solve_2d_laplace_fvm(conds, lut.xsec, fine_mm=0.007, ratio=1.30)
            cm, lm = sol_m.C, sol_m.L
            _DIRECT_PDE_CACHE[key_m] = (cm, lm)
            pde_solves += 1
        mtl_m = solve_mtl_modal(
            cm,
            lm,
            length_m=eff_len_mm * 1e-3,
            victim_idx=0,
            freq_hz=freq_hz,
            tr_s=rise_time_s,
            v_swing=v_swing_v,
            z_term_ohm=target_se,
        )
        if mtl_m.multi_agg_next_peak_mv > multi_next_mv:
            multi_next_mv = mtl_m.multi_agg_next_peak_mv
            multi_next_pct = mtl_m.multi_agg_next_pct_swing
            multi_vic_name = board.nets[vnet].name if vnet in board.nets else f"NET_{vnet}"
            multi_agg_count = len(conds) - 1
        if mtl_m.multi_agg_fext_peak_mv > multi_fext_mv:
            multi_fext_mv = mtl_m.multi_agg_fext_peak_mv
            multi_fext_pct = mtl_m.multi_agg_fext_pct_swing

    # 5. Reference-plane zone void & split crossings
    void_x, void_len_mm, antipad_x, ref_cov_pct = _analyze_ref_plane_crossings(
        board, hs_segs, stackup=st
    )

    # 6. Accordion self-coupling push-out (same-net parallel meander legs)
    same_overlaps = _extract_parallel_overlaps(
        hs_segs,
        max_gap_mm=0.80,
        min_overlap_mm=0.25,
        same_net_only=True,
        diff_net_only=False,
    )
    same_ov = same_overlaps
    acc_len_mm = 0.0
    acc_gap_sum = 0.0
    acc_pushout_ps = 0.0
    acc_worst_z_drop = 0.0
    for ov in same_overlaps:
        sa = hs_segs[ov.idx_a]
        sb = hs_segs[ov.idx_b]
        w_avg = 0.5 * (sa.width_mm + sb.width_mm)
        lut = _lut_for(ov.layer)
        z_se, dly_se, _ = lut.se_query(w_avg)
        _, z_odd, dly_odd, _ = lut.diff_query(w_avg, ov.gap_mm)
        # Opposite-current adjacent meander legs couple in odd mode (faster vp -> less delay!)
        acc_len_mm += ov.overlap_mm
        acc_gap_sum += ov.overlap_mm * ov.gap_mm
        acc_pushout_ps += ov.overlap_mm * max(0.0, dly_se - dly_odd)
        z_drop = z_se - z_odd
        if z_drop > acc_worst_z_drop:
            acc_worst_z_drop = z_drop
    acc_avg_gap = acc_gap_sum / acc_len_mm if acc_len_mm > 0 else 0.0

    # Attach extra diagnostics onto internal result via wrapper function below
    total_coupled_mm = sum(sum(e[0] for e in entries) for entries in pair_agg.values())
    rms_next_pct = float(math.sqrt(sum(v * v for v in pair_next_pcts) / len(pair_next_pcts))) if pair_next_pcts else 0.0
    acc_seg_count = len(same_ov)
    elapsed = time.perf_counter() - t_start
    result = EmEvaluationResult(
        stackup=st,
        solver_method="2D_FVM_Laplace_PDE+MTL_Modal",
        se_z0_mean_ohm=round(se_mean, 3),
        se_z0_median_ohm=round(se_median, 3),
        se_z0_std_ohm=round(se_std, 3),
        se_z0_min_ohm=round(se_min, 3),
        se_z0_max_ohm=round(se_max, 3),
        se_z0_in_10pct_len_pct=round(se_in_10, 2),
        se_z0_rms_err_ohm=round(se_rms_err, 3),
        se_z0_worst_err_ohm=round(se_worst_err, 3),
        diff_zdiff_mean_ohm=round(diff_mean, 3),
        diff_zdiff_min_ohm=round(diff_min, 3),
        diff_zdiff_max_ohm=round(diff_max, 3),
        diff_zdiff_in_10pct_len_pct=round(diff_in_10, 2),
        diff_zdiff_rms_err_ohm=round(diff_rms_err, 3),
        diff_zdiff_worst_err_ohm=round(diff_worst_err, 3),
        diff_coupled_length_mm=round(diff_total_l, 3),
        coupled_pairs_count=len(pair_agg),
        tight_coupled_length_mm=round(tight_coupled_mm, 3),
        worst_next_mv=round(worst_next_mv, 3),
        worst_next_pct_swing=round(worst_next_pct, 3),
        worst_fext_mv=round(worst_fext_mv, 3),
        worst_fext_pct_swing=round(worst_fext_pct, 3),
        worst_s31_800mhz_db=round(worst_s31_db, 2),
        worst_s41_800mhz_db=round(worst_s41_db, 2),
        worst_pair_aggressor=worst_agg_name,
        worst_pair_victim=worst_vic_name,
        worst_pair_layer=worst_layer,
        worst_pair_gap_mm=round(worst_gap_mm, 4),
        worst_pair_length_mm=round(worst_len_mm, 3),
        multi_agg_worst_next_mv=round(multi_next_mv, 3),
        multi_agg_worst_next_pct_swing=round(multi_next_pct, 3),
        multi_agg_worst_fext_mv=round(multi_fext_mv, 3),
        multi_agg_worst_fext_pct_swing=round(multi_fext_pct, 3),
        multi_agg_victim_net=multi_vic_name,
        multi_agg_count=multi_agg_count,
        ref_plane_void_crossings=void_x,
        ref_plane_void_length_mm=round(void_len_mm, 3),
        ref_plane_antipad_crossings=antipad_x,
        ref_plane_coverage_pct=round(ref_cov_pct, 2),
        vp_se_mm_per_ns=round(vp_se_nom, 3),
        delay_se_ps_per_mm=round(dly_se_nom, 4),
        er_eff_se=round(er_se_nom, 4),
        vp_diff_odd_mm_per_ns=round(vp_diff_nom, 3),
        delay_diff_odd_ps_per_mm=round(dly_diff_nom, 4),
        er_eff_diff_odd=round(er_diff_nom, 4),
        accordion_self_coupled_length_mm=round(acc_len_mm, 3),
        accordion_avg_gap_mm=round(acc_avg_gap, 4),
        accordion_delay_pushout_ps=round(acc_pushout_ps, 3),
        accordion_impedance_drop_ohm=round(acc_worst_z_drop, 3),
        inner_layer_hs_length_mm=round(inner_len_mm, 3),
        pde_solves_performed=pde_solves,
        runtime_s=round(elapsed, 4),
    )
    se_total_len = float(np.sum(lw)) if se_lens else 0.0
    tot_z_len = se_total_len + result.diff_coupled_length_mm
    if tot_z_len > 1e-6:
        overall_in_10 = (
            se_total_len * result.se_z0_in_10pct_len_pct
            + result.diff_coupled_length_mm * result.diff_zdiff_in_10pct_len_pct
        ) / tot_z_len
    else:
        overall_in_10 = result.se_z0_in_10pct_len_pct
    se_worst_pct = 100.0 * result.se_z0_worst_err_ohm / max(xsec_outer.target_se_ohm, 1e-6)
    diff_worst_pct = 100.0 * result.diff_zdiff_worst_err_ohm / max(xsec_outer.target_diff_ohm, 1e-6)
    score = _compute_em_si_score_100(
        se_within_10pct_pct=result.se_z0_in_10pct_len_pct,
        diff_within_10pct_pct=result.diff_zdiff_in_10pct_len_pct,
        worst_pair_next_pct=result.worst_next_pct_swing,
        worst_victim_multi_next_pct=result.multi_agg_worst_next_pct_swing,
        worst_victim_multi_fext_pct=result.multi_agg_worst_fext_pct_swing,
        ref_plane_coverage_pct=result.ref_plane_coverage_pct,
        inner_layer_hs_length_mm=plane_layer_hs_len_mm,
        accordion_pushout_ps=result.accordion_delay_pushout_ps,
    )
    metrics = EmCrosstalkImpedanceMetrics(
        stackup=result.stackup,
        vddq_mv=round(v_swing_v * 1000.0, 1),
        rise_time_ps=round(rise_time_s * 1e12, 1),
        eval_freq_mhz=round(freq_hz * 1e-6, 1),
        se_target_z0_ohm=round(xsec_outer.target_se_ohm, 3),
        se_nominal_z0_ohm=round(z0_se_nom, 3),
        se_mean_z0_ohm=result.se_z0_mean_ohm,
        se_min_z0_ohm=result.se_z0_min_ohm,
        se_max_z0_ohm=result.se_z0_max_ohm,
        se_rms_error_ohm=result.se_z0_rms_err_ohm,
        se_worst_error_pct=round(se_worst_pct, 2),
        se_within_10pct_length_pct=result.se_z0_in_10pct_len_pct,
        diff_target_zdiff_ohm=round(xsec_outer.target_diff_ohm, 3),
        diff_nominal_zdiff_ohm=round(zdiff_nom, 3),
        diff_mean_zdiff_ohm=result.diff_zdiff_mean_ohm,
        diff_min_zdiff_ohm=result.diff_zdiff_min_ohm,
        diff_max_zdiff_ohm=result.diff_zdiff_max_ohm,
        diff_rms_error_ohm=result.diff_zdiff_rms_err_ohm,
        diff_worst_error_pct=round(diff_worst_pct, 2),
        diff_within_10pct_length_pct=result.diff_zdiff_in_10pct_len_pct,
        overall_impedance_within_10pct_pct=round(overall_in_10, 2),
        nominal_se_vp_mm_per_ns=result.vp_se_mm_per_ns,
        nominal_se_delay_ps_per_mm=result.delay_se_ps_per_mm,
        nominal_diff_odd_vp_mm_per_ns=result.vp_diff_odd_mm_per_ns,
        nominal_diff_odd_delay_ps_per_mm=result.delay_diff_odd_ps_per_mm,
        coupled_pair_count=result.coupled_pairs_count,
        total_coupled_parallel_mm=round(total_coupled_mm, 3),
        worst_pair_next_mv=result.worst_next_mv,
        worst_pair_next_pct=result.worst_next_pct_swing,
        worst_pair_fext_mv=result.worst_fext_mv,
        worst_pair_fext_pct=result.worst_fext_pct_swing,
        worst_victim_multi_next_mv=result.multi_agg_worst_next_mv,
        worst_victim_multi_next_pct=result.multi_agg_worst_next_pct_swing,
        worst_victim_multi_fext_mv=result.multi_agg_worst_fext_mv,
        worst_victim_multi_fext_pct=result.multi_agg_worst_fext_pct_swing,
        rms_victim_next_pct=round(rms_next_pct, 3),
        worst_victim_net=result.worst_pair_victim,
        worst_aggressor_net=result.worst_pair_aggressor,
        worst_s31_800mhz_db=result.worst_s31_800mhz_db,
        worst_s41_800mhz_db=result.worst_s41_800mhz_db,
        ref_plane_void_crossing_count=result.ref_plane_void_crossings,
        ref_plane_void_crossing_mm=result.ref_plane_void_length_mm,
        ref_plane_coverage_pct=result.ref_plane_coverage_pct,
        accordion_coupled_segments=acc_seg_count,
        accordion_coupled_length_mm=result.accordion_self_coupled_length_mm,
        accordion_worst_delay_pushout_ps=result.accordion_delay_pushout_ps,
        accordion_worst_z0_shift_ohm=result.accordion_impedance_drop_ohm,
        em_si_score_100=score,
        se_median_z0_ohm=result.se_z0_median_ohm,
        se_std_z0_ohm=result.se_z0_std_ohm,
        diff_coupled_length_mm=result.diff_coupled_length_mm,
        er_eff_se=result.er_eff_se,
        er_eff_diff_odd=result.er_eff_diff_odd,
        worst_pair_layer=result.worst_pair_layer,
        worst_pair_gap_mm=result.worst_pair_gap_mm,
        worst_pair_length_mm=result.worst_pair_length_mm,
        multi_agg_count=result.multi_agg_count,
        ref_plane_antipad_crossing_count=result.ref_plane_antipad_crossings,
        accordion_avg_gap_mm=result.accordion_avg_gap_mm,
        pde_solves_performed=result.pde_solves_performed,
    )
    return result, metrics


def evaluate_em(
    board: BoardModel,
    stackup: str = "JLC04161H-3313",
    *,
    v_swing_v: float = DDR3L_V_SWING_V,
    rise_time_s: float = DDR3L_RISE_TIME_S,
    freq_hz: float = DDR3L_XTALK_FREQ_HZ,
    max_couple_gap_mm: float = DEFAULT_MAX_COUPLE_GAP_MM,
    max_multi_agg_clusters: int = 5,
) -> EmEvaluationResult:
    """Run full 2D Laplace PDE + MTL modal EM evaluation on a parsed ``BoardModel``."""
    res, _ = _evaluate_em_pair(
        board,
        stackup=stackup,
        v_swing_v=v_swing_v,
        rise_time_s=rise_time_s,
        freq_hz=freq_hz,
        max_couple_gap_mm=max_couple_gap_mm,
        max_multi_agg_clusters=max_multi_agg_clusters,
    )
    return res


def _compute_em_si_score_100(
    *,
    se_within_10pct_pct: float,
    diff_within_10pct_pct: float,
    worst_pair_next_pct: float,
    worst_victim_multi_next_pct: float,
    worst_victim_multi_fext_pct: float,
    ref_plane_coverage_pct: float,
    inner_layer_hs_length_mm: float,
    accordion_pushout_ps: float,
) -> float:
    """Compute bounded 0..100 composite EM Signal Integrity score (higher = better).

    Weights:
      - 35 pts: Impedance accuracy (20 pts SE ±10%, 15 pts Diff ±10%)
      - 40 pts: Crosstalk margin (20 pts pair NEXT, 12 pts multi-agg NEXT, 8 pts multi-agg FEXT)
      - 15 pts: Reference-plane continuity (with -5 penalty for inner-plane HS over thick core)
      - 10 pts: Accordion self-coupling discipline (exponential decay vs push-out ps)
    """
    z_se_pts = 20.0 * max(0.0, min(1.0, se_within_10pct_pct / 100.0))
    z_dp_pts = 15.0 * max(0.0, min(1.0, diff_within_10pct_pct / 100.0))

    pair_next_pts = 20.0 * max(0.0, min(1.0, 1.0 - worst_pair_next_pct / 15.0))
    multi_next_pts = 12.0 * max(0.0, min(1.0, 1.0 - worst_victim_multi_next_pct / 30.0))
    multi_fext_pts = 8.0 * max(0.0, min(1.0, 1.0 - worst_victim_multi_fext_pct / 20.0))

    ref_pts = 15.0 * max(0.0, min(1.0, (ref_plane_coverage_pct - 70.0) / 30.0))
    if inner_layer_hs_length_mm > 0.1:
        ref_pts = max(0.0, ref_pts - 5.0)

    acc_pts = 10.0 * math.exp(-max(0.0, accordion_pushout_ps) / 40.0)

    total = z_se_pts + z_dp_pts + pair_next_pts + multi_next_pts + multi_fext_pts + ref_pts + acc_pts
    return round(max(0.0, min(100.0, total)), 3)


def evaluate_em_crosstalk_impedance(
    pcb_path: Union[str, Path],
    stackup: str = "JLC04161H-3313",
    *,
    board: Optional[BoardModel] = None,
    spec: Optional[BoardSpec] = None,
    v_swing_v: float = DDR3L_V_SWING_V,
    rise_time_s: float = DDR3L_RISE_TIME_S,
    freq_hz: float = DDR3L_XTALK_FREQ_HZ,
) -> EmCrosstalkImpedanceMetrics:
    """Frozen public entry point returning ``EmCrosstalkImpedanceMetrics`` (single-pass)."""
    effective_stackup = spec.stackup if spec is not None else stackup
    st = normalize_stackup_name(effective_stackup)
    if board is None:
        board = read_kicad_pcb(pcb_path)
    _, metrics = _evaluate_em_pair(
        board,
        stackup=st,
        v_swing_v=v_swing_v,
        rise_time_s=rise_time_s,
        freq_hz=freq_hz,
    )
    return metrics


# ---------------------------------------------------------------------------
# Dark-theme EM cross-section & parametric curves visualization
# ---------------------------------------------------------------------------


def render_em_cross_section_figure(
    output_path: Union[str, Path],
    *,
    dpi: int = 180,
) -> Path:
    """Render high-clarity dark-theme 2D Laplace EM field cross-sections & coupling curves."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt
    from scipy.interpolate import RegularGridInterpolator

    bg = "#0d1117"
    panel = "#161b22"
    fg = "#e6edf3"
    muted = "#8b949e"
    grid_c = "#21262d"
    accent_c = "#58a6ff"
    accent_o = "#f0883e"
    accent_g = "#3fb950"
    accent_p = "#bc8cff"
    accent_r = "#ff7b72"

    plt.rcParams.update(
        {
            "figure.facecolor": bg,
            "axes.facecolor": panel,
            "axes.edgecolor": "#30363d",
            "axes.labelcolor": fg,
            "xtick.color": muted,
            "ytick.color": muted,
            "text.color": fg,
            "grid.color": grid_c,
            "font.size": 9.5,
        }
    )

    xsec_3313 = build_cross_section("JLC04161H-3313", "F.Cu")
    xsec_7628 = build_cross_section("JLC04161H-7628", "F.Cu")

    # Solve three real cross-sections with full field output
    sol_se = solve_2d_laplace_fvm([(-0.070, 0.070)], xsec_3313, fine_mm=0.004, return_fields=True)
    sol_dp = solve_2d_laplace_fvm(
        [(-0.210, -0.090), (0.090, 0.210)], xsec_3313, fine_mm=0.0045, return_fields=True
    )
    sol_ag = solve_2d_laplace_fvm(
        [(-0.210, -0.070), (0.070, 0.210)], xsec_3313, fine_mm=0.0045, return_fields=True
    )

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2), dpi=dpi)
    fig.patch.set_facecolor(bg)
    fig.suptitle(
        "Genuine 2D Inhomogeneous Laplace PDE Solver — Microstrip Fields & DDR3L Coupling (JLC04161H)",
        fontsize=14,
        fontweight="bold",
        y=0.975,
        color=fg,
    )
    fig.text(
        0.5,
        0.938,
        r"Vertex-centered FVM on dielectric-aligned non-uniform grid  |  Exact Maxwell $C$ & $L = \mu_0 \varepsilon_0 C_0^{-1}$  |  MTL modal NEXT/FEXT @ $t_r = 150\,\mathrm{ps},\ V_{\mathrm{swing}} = 1.35\,\mathrm{V}$",
        ha="center",
        fontsize=9.2,
        color=muted,
    )

    from matplotlib.colors import LinearSegmentedColormap

    dark_div_cmap = LinearSegmentedColormap.from_list(
        "dark_div",
        ["#60a5fa", "#1d4ed8", "#0f172a", "#b91c1c", "#fbbf24"],
    )

    def _plot_field(
        ax: plt.Axes,
        sol: LaplaceFieldSolution,
        conds: Sequence[Tuple[float, float]],
        title: str,
        subtitle: str,
        mode: str = "se",
        xlim: Tuple[float, float] = (-0.42, 0.42),
        ylim: Tuple[float, float] = (0.0, 0.34),
    ) -> None:
        xs = sol.xs_mm
        ys = sol.ys_mm
        assert xs is not None and ys is not None and sol.phis is not None
        if mode == "se":
            phi = sol.phis[0]
            levels = np.linspace(0.0, 1.0, 21)
            cmap: Any = "inferno"
        elif mode == "odd":
            phi = sol.phis[0] - sol.phis[1]
            levels = np.linspace(-1.0, 1.0, 25)
            cmap = dark_div_cmap
        else:
            phi = sol.phis[0]
            levels = np.linspace(0.0, 1.0, 21)
            cmap = "inferno"

        # Interpolate onto uniform fine grid for crisp streamplot & contours
        ux = np.linspace(xlim[0], xlim[1], 180)
        uy = np.linspace(ylim[0], ylim[1], 120)
        interp = RegularGridInterpolator((xs, ys), phi, bounds_error=False, fill_value=0.0)
        gx, gy = np.meshgrid(ux, uy, indexing="xy")
        gp = interp(np.stack([gx, gy], axis=-1))

        im = ax.contourf(gx, gy, gp, levels=levels, cmap=cmap, extend="both", alpha=0.94)
        ax.contour(gx, gy, gp, levels=levels[::2], colors="#e6edf3", linewidths=0.32, alpha=0.32)

        # Compute E = -grad(phi) for field lines
        ey, ex = np.gradient(-gp, uy, ux)
        mag = np.hypot(ex, ey)
        mag_mask = np.where(mag > 1e-4, mag, 1.0)
        # Mask inside copper conductors
        inside_cu = np.zeros_like(gx, dtype=bool)
        h = xsec_3313.h_sub_mm
        yt = h + xsec_3313.t_cu_mm
        for xl, xr in conds:
            inside_cu |= (gx >= xl) & (gx <= xr) & (gy >= h) & (gy <= yt)
        ex_u = np.where(inside_cu, np.nan, ex / mag_mask)
        ey_u = np.where(inside_cu, np.nan, ey / mag_mask)
        ax.streamplot(
            ux,
            uy,
            ex_u,
            ey_u,
            color="#f0f6fc",
            density=0.88,
            linewidth=0.52,
            arrowsize=0.58,
            arrowstyle="-|>",
        )

        # Dielectric interface lines (prepreg top & soldermask top)
        ax.axhline(h, color="#7ee787", lw=1.0, ls="--", alpha=0.85)
        ax.axhline(h + xsec_3313.t_sm_mm, color="#d2a8ff", lw=0.85, ls=":", alpha=0.85)
        ax.axhline(0.0, color="#ffa657", lw=2.2)

        # Draw copper traces
        for idx_c, (xl, xr) in enumerate(conds):
            edge_c = "#ffea7f" if idx_c == 0 else "#79c0ff"
            rect = patches.Rectangle(
                (xl, h),
                xr - xl,
                xsec_3313.t_cu_mm,
                linewidth=1.3,
                edgecolor=edge_c,
                facecolor="#d29922",
                zorder=5,
            )
            ax.add_patch(rect)
            lbl = "V" if (mode == "agg" and idx_c == 1) else ("A" if mode == "agg" else ("+" if idx_c == 0 else "−"))
            if mode == "se":
                lbl = "1V"
            ax.text(
                0.5 * (xl + xr),
                h + 0.5 * xsec_3313.t_cu_mm,
                lbl,
                ha="center",
                va="center",
                fontsize=7.5,
                fontweight="bold",
                color="#0d1117",
                zorder=6,
            )

        cbar = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.025, shrink=0.72)
        cbar.ax.tick_params(labelsize=7.5, colors=muted)
        cbar.set_label("φ (V)", fontsize=8, color=muted)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x (mm)", fontsize=9)
        ax.set_ylabel("y (mm)", fontsize=9)
        ax.set_title(f"{title}\n{subtitle}", fontsize=8.8, fontweight="bold", pad=8, linespacing=1.35)

    z0_se = math.sqrt(float(sol_se.L[0, 0] / sol_se.C[0, 0]))
    dly_se = 1e9 * math.sqrt(float(sol_se.L[0, 0] * sol_se.C[0, 0]))
    _plot_field(
        axes[0, 0],
        sol_se,
        [(-0.070, 0.070)],
        "3313 Single-Ended Microstrip",
        f"w=0.140 mm | Z₀={z0_se:.2f} Ω | Delay={dly_se:.3f} ps/mm",
        mode="se",
        xlim=(-0.38, 0.38),
        ylim=(0.0, 0.30),
    )

    c_o = float(sol_dp.C[0, 0] - sol_dp.C[0, 1])
    l_o = float(sol_dp.L[0, 0] - sol_dp.L[0, 1])
    c_e = float(sol_dp.C[0, 0] + sol_dp.C[0, 1])
    l_e = float(sol_dp.L[0, 0] + sol_dp.L[0, 1])
    zdiff = 2.0 * math.sqrt(l_o / c_o)
    ze_dp = math.sqrt(l_e / c_e)
    _plot_field(
        axes[0, 1],
        sol_dp,
        [(-0.210, -0.090), (0.090, 0.210)],
        "3313 Diff Pair (Odd Mode)",
        f"0.120/0.180 | Zdiff={zdiff:.1f} Ω (Ze={ze_dp:.1f}, Zo={zdiff/2:.1f})",
        mode="odd",
        xlim=(-0.45, 0.45),
        ylim=(0.0, 0.34),
    )

    mtl_ag = solve_mtl_modal(
        sol_ag.C, sol_ag.L, length_m=0.015, victim_idx=1, z_term_ohm=50.0
    )
    _plot_field(
        axes[0, 2],
        sol_ag,
        [(-0.210, -0.070), (0.070, 0.210)],
        "Coupled Aggressor → Victim",
        f"0.140/0.140, 15 mm | NEXT={mtl_ag.next_peak_mv:.1f} mV, S31={mtl_ag.s31_800mhz_db:.1f} dB",
        mode="agg",
        xlim=(-0.45, 0.45),
        ylim=(0.0, 0.34),
    )

    # Bottom Panel 4: Z0 vs trace width (3313 & 7628)
    lut3313 = get_em_lut("JLC04161H-3313", "F.Cu")
    lut7628 = get_em_lut("JLC04161H-7628", "F.Cu")
    ws_plot = np.linspace(0.07, 0.52, 90)
    z0_3313 = [lut3313.se_query(float(w))[0] for w in ws_plot]
    z0_7628 = [lut7628.se_query(float(w))[0] for w in ws_plot]
    ax = axes[1, 0]
    ax.axhspan(45.0, 55.0, color=accent_g, alpha=0.14, label="50 Ω ±10% band")
    ax.axhline(50.0, color=accent_g, ls="--", lw=1.0, alpha=0.7)
    ax.plot(ws_plot, z0_3313, color=accent_c, lw=2.2, label="JLC04161H-3313 (h=99.4 µm)")
    ax.plot(ws_plot, z0_7628, color=accent_o, lw=2.2, label="JLC04161H-7628 (h=210.4 µm)")
    ax.scatter([0.140], [lut3313.se_query(0.140)[0]], color=accent_c, s=55, zorder=5, edgecolor="#fff")
    ax.scatter([0.340], [lut7628.se_query(0.340)[0]], color=accent_o, s=55, zorder=5, edgecolor="#fff")
    ax.annotate(
        f"0.140 mm\n{lut3313.se_query(0.140)[0]:.1f} Ω",
        (0.140, lut3313.se_query(0.140)[0]),
        xytext=(0.085, 36),
        fontsize=8,
        color=accent_c,
        arrowprops=dict(arrowstyle="->", color=accent_c, lw=0.9),
    )
    ax.annotate(
        f"0.340 mm\n{lut7628.se_query(0.340)[0]:.1f} Ω",
        (0.340, lut7628.se_query(0.340)[0]),
        xytext=(0.365, 65),
        fontsize=8,
        color=accent_o,
        arrowprops=dict(arrowstyle="->", color=accent_o, lw=0.9),
    )
    ax.set_xlabel("Trace width w (mm)")
    ax.set_ylabel("Characteristic Impedance Z₀ (Ω)")
    ax.set_title("Single-Ended Z₀(w) from 2D Laplace PDE", fontsize=10, fontweight="bold")
    ax.set_ylim(28, 95)
    ax.grid(True, alpha=0.6)
    ax.legend(fontsize=8, loc="upper right", facecolor=bg, edgecolor="#30363d")

    # Bottom Panel 5: Zdiff vs spacing s
    gs_plot = np.linspace(0.06, 0.90, 85)
    zd_3313_120 = [lut3313.diff_query(0.120, float(s))[0] for s in gs_plot]
    zd_3313_140 = [lut3313.diff_query(0.140, float(s))[0] for s in gs_plot]
    zd_7628_200 = [lut7628.diff_query(0.200, float(s))[0] for s in gs_plot]
    ax = axes[1, 1]
    ax.axhspan(90.0, 110.0, color=accent_g, alpha=0.14, label="100 Ω ±10% band")
    ax.axhline(100.0, color=accent_g, ls="--", lw=1.0, alpha=0.7)
    ax.plot(gs_plot, zd_3313_120, color=accent_c, lw=2.2, label="3313 w=0.120 mm")
    ax.plot(gs_plot, zd_3313_140, color=accent_p, lw=1.8, ls="--", label="3313 w=0.140 mm")
    ax.plot(gs_plot, zd_7628_200, color=accent_o, lw=2.2, label="7628 w=0.200 mm")
    ax.scatter([0.180], [lut3313.diff_query(0.120, 0.180)[0]], color=accent_c, s=55, zorder=5, edgecolor="#fff")
    ax.scatter([0.180], [lut7628.diff_query(0.200, 0.180)[0]], color=accent_o, s=55, zorder=5, edgecolor="#fff")
    ax.set_xlabel("Edge-to-edge spacing s (mm)")
    ax.set_ylabel("Differential Impedance Zdiff (Ω)")
    ax.set_title("Coupled Zdiff(s) vs Spacing (2D PDE)", fontsize=10, fontweight="bold")
    ax.set_ylim(68, 138)
    ax.grid(True, alpha=0.6)
    ax.legend(fontsize=8, loc="lower right", facecolor=bg, edgecolor="#30363d")

    # Bottom Panel 6: NEXT / FEXT (% swing) and S31/S41 @ 800 MHz vs spacing (3313 w=0.140, L=15mm)
    s_curve = np.array([0.07, 0.10, 0.14, 0.18, 0.24, 0.30, 0.42, 0.56, 0.75, 1.00, 1.40])
    next_pct = []
    fext_pct = []
    s31_db = []
    s41_db = []
    for sv in s_curve:
        cm, lm = lut3313.pair_cl_matrices(0.140, float(sv))
        m_res = solve_mtl_modal(cm, lm, length_m=0.015, victim_idx=1, z_term_ohm=50.0)
        next_pct.append(m_res.next_peak_pct_swing)
        fext_pct.append(m_res.fext_peak_pct_swing)
        s31_db.append(m_res.s31_800mhz_db)
        s41_db.append(m_res.s41_800mhz_db)

    ax = axes[1, 2]
    ax2 = ax.twinx()
    l1, = ax.plot(s_curve, next_pct, color=accent_r, lw=2.2, marker="o", ms=3.8, label="NEXT (% swing)")
    l2, = ax.plot(s_curve, fext_pct, color=accent_c, lw=2.0, marker="s", ms=3.5, label="FEXT (% swing)")
    l3, = ax2.plot(s_curve, s31_db, color=accent_o, lw=1.6, ls="--", label="S31 @ 800 MHz (dB)")
    l4, = ax2.plot(s_curve, s41_db, color=accent_p, lw=1.6, ls=":", label="S41 @ 800 MHz (dB)")
    ax.axvline(0.42, color=accent_g, ls="--", lw=1.1, alpha=0.85)
    ax.text(0.435, max(next_pct) * 0.85, "3W = 0.42 mm", color=accent_g, fontsize=8, fontweight="bold")
    ax.set_xlabel("Edge-to-edge gap s (mm)")
    ax.set_ylabel("Peak Crosstalk (% of 1.35 V)", color=accent_r)
    ax2.set_ylabel("Coupling S-param @ 800 MHz (dB)", color=accent_o)
    ax2.tick_params(axis="y", colors=accent_o)
    ax2.spines["right"].set_color("#30363d")
    ax.set_title("MTL Modal Crosstalk vs Gap (3313, ℓ=15 mm)", fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.6)
    lines = [l1, l2, l3, l4]
    ax.legend(
        lines,
        [ln.get_label() for ln in lines],
        fontsize=7.6,
        loc="center right",
        facecolor=bg,
        edgecolor="#30363d",
    )

    fig.subplots_adjust(
        left=0.055,
        right=0.945,
        bottom=0.075,
        top=0.885,
        wspace=0.38,
        hspace=0.32,
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, facecolor=bg)
    plt.close(fig)
    return out


__all__ = [
    "C_LIGHT_MM_PER_NS",
    "DDR3L_RISE_TIME_S",
    "DDR3L_V_SWING_V",
    "DDR3L_XTALK_FREQ_HZ",
    "EmEvaluationResult",
    "EmFieldLut",
    "LaplaceFieldSolution",
    "MtlModalResult",
    "StackupCrossSection",
    "build_cross_section",
    "em_delay_ps_per_mm",
    "em_impedance_ohm",
    "em_phase_velocity_mm_per_ns",
    "em_via_delay_ps",
    "evaluate_em",
    "evaluate_em_crosstalk_impedance",
    "get_em_lut",
    "normalize_stackup_name",
    "render_em_cross_section_figure",
    "solve_2d_laplace_fvm",
    "solve_mtl_modal",
]
