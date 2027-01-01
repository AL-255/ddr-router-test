"""Routing quality, read-only cached KiCad 10 DRC, uncontrolled-via EM-velocity skew, vias, and Pareto frontier.

Via physics assumption (explicit, uncontrolled length):
  Standard 0.20/0.40 mm through-hole vias on 1.60 mm 4-layer JLCPCB PCBs have NO
  controlled electrical length. Therefore:
    - ``via_delay_ps = 0.0`` and ``via_equiv_mm = 0.0`` for every skew metric.
    - Every ``U1 -> sink`` copper path across ``F.Cu / In1.Cu / In2.Cu / B.Cu`` reports
      the 2-tuple: ``(trace_length_mm [pure-trace EM delay ps], path_vias)``.
    - Memory specification compliance (MT41K256M16TW-107 / UG933 / UG586 / JESD79-3F)
      checks both trace-length skew ``ΔL (mm)`` AND via-count difference ``Δvias`` + caps.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import networkx as nx
from shapely.geometry import Point
from shapely.strtree import STRtree

from ..config.presets import build_preset_config
from ..config.schema import FlightTime, RouterConfig
from ..io.kicad_reader import read_kicad_pcb
from ..model.board import BoardModel
from ..model.geometry import Point2D, SpatialIndex, TraceSegment
from ..verify.hs_auditor import _check_spacing_and_neckdown
from ..verify.kicad_drc import copy_drc_bundle, find_kicad_cli
from ..verify.xp_gate import (
    check_copper_graph_length_parity,
    check_same_net_self_shorts,
)
from .em_solver import em_delay_ps_per_mm
from .types import (
    DEFAULT_PARETO_OBJECTIVES,
    BoardEvaluationResult,
    BoardSpec,
    EmCrosstalkImpedanceMetrics,
    ObjectiveDirection,
    RoutingQualityMetrics,
)

# Canonical DRC cache root under %TEMP% (strictly isolated from input board dirs)
DEFAULT_DRC_CACHE_DIR = Path(tempfile.gettempdir()) / "ddr_eval_drc_cache"
_DRC_CACHE_SCHEMA = "ddr_eval_drc_v1"

# Pure-trace timing skew limits (ps) — zero via delay assumed
SK1_LIMIT_PS = 2.0
SK2_LIMIT_PS = 15.0
SK3_WL_MIN_PS = 0.0
SK3_WL_MAX_PS = 500.0
SK4_LIMIT_PS = 25.0
SK9_MIN_COUPLED_PCT = 80.0

# Authoritative DDR3L memory spec trace-length & via limits (mm / count)
# (MT41K256M16TW-107 + Xilinx UG933 Zynq-7020 + UG586 Kintex-7 MIG + JEDEC JESD79-3F)
SPEC1_DIFF_MM = 0.25             # <= 10 mil intra-pair (CK, DQS)
SPEC2_UG586_MM = 0.83            # ±5 ps (UG586 1600 MT/s tight)
SPEC2_UG933_MM = 1.65            # ±10 ps (UG933 Table 5-9 / UG586 1066 MT/s standard)
SPEC2_JEDEC_MM = 4.13            # ±25 ps (JEDEC / per-bit deskew)
SPEC3_UG933_MM = 1.65            # ±10 ps (ACC-to-CK strict PCB)
SPEC3_TN4113_MM = 4.13           # ±25 ps (relaxed / Micron TN-41-13)
SPEC3_JEDEC_1T_MM = 20.0         # ±125 ps (JEDEC 1T tIS/tIH silicon window)
SPEC4_WL_STRICT_MIN_MM = 0.0     # UG933 strict write-leveling (0..500 ps)
SPEC4_WL_STRICT_MAX_MM = 84.0
SPEC4_WL_MIG_MIN_MM = -25.0      # UG933/UG586 WL capture (-150 ps .. 1 tCK)
SPEC4_WL_MIG_MAX_MM = 206.0
SPEC5_MAX_DQ_MM = 140.0
SPEC5_MAX_ACC_CK_MM = 198.0
SPEC5_MAX_STUB_MM = 2.0
SPEC_BYTE_VIA_CAP = 2
SPEC_ACC_CK_VIA_CAP = 4

RETURN_PATH_MAX_DIST_MM = 1.50
G6_PARITY_LIMIT_MM = 0.050
STUB_MIN_LENGTH_MM = 0.020
_COPPER_LAYERS = (
    "F.Cu",
    "In1.Cu",
    "In2.Cu",
    "In3.Cu",
    "In4.Cu",
    "In5.Cu",
    "In6.Cu",
    "B.Cu",
)
_OUTER_LAYERS = ("F.Cu", "B.Cu")
_INNER_LAYERS = ("In1.Cu", "In2.Cu", "In3.Cu", "In4.Cu", "In5.Cu", "In6.Cu")
_VALID_STACKUP_PRESETS = frozenset(
    {
        "JLC02161H-2L",
        "JLC04161H-3313",
        "JLC04161H-7628",
        "JLC06161H-3313",
        "JLC08161H-3313",
    }
)


def _is_planeless_2layer_board(
    board: BoardModel,
    config: Optional[RouterConfig] = None,
) -> bool:
    """Return True for plane-less 2-layer PCBs (no inner planes and no copper zones)."""
    if config is not None and (
        config.stackup.preset == "JLC02161H-2L" or not config.stackup.plane_layers
    ):
        if len(board.zones) == 0:
            return True
    has_inner_cu = any(
        name.startswith("In") and name.endswith(".Cu") for name in board.layers
    )
    return bool(len(board.zones) == 0 and len(board.layers) > 0 and not has_inner_cu)


@dataclass(frozen=True)
class CachedDRCResult:
    """Read-only SHA-256 cached dual-mode KiCad 10 DRC result."""

    drc_ran: bool
    drc_clean: bool
    drc_errors: int
    drc_unconnected: int
    drc_warnings: int
    drc_as_saved_errors: int
    drc_as_saved_unconnected: int
    drc_refilled_errors: int
    drc_refilled_unconnected: int
    kicad_version: str
    cache_hit: bool
    cache_key: str
    cache_dir: str
    error_message: str = ""


def _parse_drc_json_counts(raw: Dict[str, Any]) -> Tuple[int, int, int, str]:
    """Extract (error_count, unconnected_count, warning_count, kicad_version)."""
    violations = raw.get("violations") or []
    unconnected = raw.get("unconnected_items") or []
    err_cnt = sum(1 for v in violations if str(v.get("severity", "error")) == "error")
    warn_cnt = sum(1 for v in violations if str(v.get("severity", "")) == "warning")
    unc_cnt = len(unconnected)
    ver = str(raw.get("kicad_version", ""))
    return err_cnt, unc_cnt, warn_cnt, ver


def _find_dru_file(pcb_path: Path, pro_path: Optional[Path]) -> Optional[Path]:
    """Locate an associated `.kicad_dru` custom rules file if one exists."""
    exact = pcb_path.with_suffix(".kicad_dru")
    if exact.is_file():
        return exact
    if pro_path is not None:
        pro_dru = pro_path.with_suffix(".kicad_dru")
        if pro_dru.is_file():
            return pro_dru
    return None


def _compute_drc_cache_key(
    pcb_path: Path,
    pro_path: Optional[Path],
    dru_path: Optional[Path],
    kicad_version_hint: str,
) -> str:
    """Compute a deterministic SHA-256 cache key from PCB + project rule file bytes."""
    h = hashlib.sha256()
    h.update(_DRC_CACHE_SCHEMA.encode("utf-8"))
    h.update(b"\x00")
    h.update(kicad_version_hint.encode("utf-8"))
    h.update(b"\x00pcb:")
    h.update(pcb_path.read_bytes())
    h.update(b"\x00pro:")
    if pro_path is not None and pro_path.is_file():
        h.update(pro_path.read_bytes())
    h.update(b"\x00dru:")
    if dru_path is not None and dru_path.is_file():
        h.update(dru_path.read_bytes())
    return h.hexdigest()


def _run_single_drc_mode(
    cli: Path,
    input_pcb: Path,
    out_json: Path,
    *,
    refill_zones: bool,
    timeout_s: float,
) -> Dict[str, Any]:
    """Run one `kicad-cli pcb drc` pass writing atomically to `out_json`."""
    tmp_out = out_json.with_suffix(out_json.suffix + ".tmp")
    cmd = [
        str(cli),
        "pcb",
        "drc",
        "--format",
        "json",
        "--severity-all",
    ]
    if refill_zones:
        cmd.append("--refill-zones")
    cmd.extend(["--exit-code-violations", "--output", str(tmp_out), str(input_pcb)])

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
        cwd=str(input_pcb.parent),
    )
    # KiCad returns 0 (clean) or 5 (violations present); both produce valid JSON.
    if proc.returncode not in (0, 5) or not tmp_out.is_file():
        tmp_out.unlink(missing_ok=True)
        stderr_snippet = (proc.stderr or proc.stdout or "").strip()[:400]
        raise RuntimeError(
            f"kicad-cli pcb drc failed (rc={proc.returncode}, refill={refill_zones}): {stderr_snippet}"
        )
    raw_text = tmp_out.read_text(encoding="utf-8", errors="replace")
    parsed = json.loads(raw_text)
    tmp_out.replace(out_json)
    return parsed


def _get_kicad_cli_version(cli: Path) -> str:
    """Query `kicad-cli --version` safely for cache keying."""
    try:
        proc = subprocess.run(
            [str(cli), "--version"],
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
        return (proc.stdout or proc.stderr or "").strip()
    except Exception:
        return "unknown"


def run_cached_kicad_drc(
    pcb_path: Union[str, Path],
    *,
    pro_path: Optional[Union[str, Path]] = None,
    cache_dir: Optional[Union[str, Path]] = None,
    kicad_cli: Optional[Union[str, Path]] = None,
    timeout_s: float = 180.0,
    run_as_saved: bool = True,
) -> CachedDRCResult:
    """Run read-only, SHA-256 cached KiCad 10 DRC (`--refill-zones` + optional as-saved).

    NEVER writes into the source PCB directory. Copies `.kicad_pcb`, `.kicad_pro`,
    and optional `.kicad_dru` into private per-mode temporary directories before invoking
    ``kicad-cli``, ensuring even lock files (`~*.lck`) and `.kicad_prl` stay isolated.
    Handles legacy boards with 1,000+ DRC errors gracefully without crashing.
    """
    pcb = Path(pcb_path).resolve()
    if not pcb.is_file():
        raise FileNotFoundError(f"PCB file not found: {pcb}")

    resolved_pro: Optional[Path] = None
    if pro_path is not None:
        cand = Path(pro_path).resolve()
        # Never mask an archived `*_orig` board's real DRC errors with a sibling `*_matched.kicad_pro`
        is_orig_masked_by_matched = (
            pcb.stem.endswith("_orig") and cand.stem.endswith("_matched")
        )
        if cand.is_file() and not is_orig_masked_by_matched:
            resolved_pro = cand
    if resolved_pro is None:
        exact_pro = pcb.with_suffix(".kicad_pro")
        if exact_pro.is_file():
            resolved_pro = exact_pro
    dru_path = _find_dru_file(pcb, resolved_pro)

    try:
        cli = find_kicad_cli(kicad_cli)
    except FileNotFoundError as exc:
        return CachedDRCResult(
            drc_ran=False,
            drc_clean=False,
            drc_errors=0,
            drc_unconnected=0,
            drc_warnings=0,
            drc_as_saved_errors=0,
            drc_as_saved_unconnected=0,
            drc_refilled_errors=0,
            drc_refilled_unconnected=0,
            kicad_version="missing",
            cache_hit=False,
            cache_key="",
            cache_dir="",
            error_message=str(exc),
        )

    cli_ver = _get_kicad_cli_version(cli)
    cache_key = _compute_drc_cache_key(pcb, resolved_pro, dru_path, cli_ver)
    root = Path(cache_dir) if cache_dir is not None else DEFAULT_DRC_CACHE_DIR
    entry_dir = root / cache_key[:24]
    refilled_json = entry_dir / "drc_refilled.json"
    as_saved_json = entry_dir / "drc_as_saved.json"

    entry_dir.mkdir(parents=True, exist_ok=True)
    modes = {"refilled": refilled_json}
    if run_as_saved:
        modes["as_saved"] = as_saved_json
    reports: Dict[str, Dict[str, Any]] = {}
    for mode, path in modes.items():
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and all(
                isinstance(cached.get(key), list) for key in ("violations", "unconnected_items")
            ):
                reports[mode] = cached
        except (OSError, ValueError):
            pass

    def run_mode(mode: str) -> Dict[str, Any]:
        # Private inputs and temporary JSON prevent two processes racing on a
        # cold key from ever seeing a truncated report or a KiCad lock file.
        with tempfile.TemporaryDirectory(dir=entry_dir) as tmp:
            scratch = Path(tmp).resolve()
            copied = copy_drc_bundle(pcb, scratch, pro=resolved_pro, dru=dru_path)
            out = scratch / modes[mode].name
            raw = _run_single_drc_mode(
                cli, copied, out, refill_zones=(mode == "refilled"), timeout_s=timeout_s
            )
            if not all(isinstance(raw.get(key), list) for key in ("violations", "unconnected_items")):
                raise ValueError("KiCad DRC report lacks violations or unconnected_items")
            out.replace(modes[mode])
            return raw

    err_msgs: List[str] = []
    missing = [mode for mode in modes if mode not in reports]
    if missing:
        with ThreadPoolExecutor(max_workers=len(missing)) as pool:
            pending = {mode: pool.submit(run_mode, mode) for mode in missing}
            for mode, job in pending.items():
                try:
                    reports[mode] = job.result()
                except Exception as exc:
                    err_msgs.append(f"{mode}_drc: {exc}")
    ref_raw = reports.get("refilled")
    as_raw = reports.get("as_saved") if run_as_saved else ref_raw

    if ref_raw is None or as_raw is None:
        return CachedDRCResult(
            drc_ran=False,
            drc_clean=False,
            drc_errors=0,
            drc_unconnected=0,
            drc_warnings=0,
            drc_as_saved_errors=0,
            drc_as_saved_unconnected=0,
            drc_refilled_errors=0,
            drc_refilled_unconnected=0,
            kicad_version=cli_ver,
            cache_hit=False,
            cache_key=cache_key,
            cache_dir=str(entry_dir),
            error_message="; ".join(err_msgs),
        )

    ref_err, ref_unc, ref_warn, kver = _parse_drc_json_counts(ref_raw)
    as_err, as_unc, _, as_ver = _parse_drc_json_counts(as_raw)
    kver = kver or as_ver

    return CachedDRCResult(
        drc_ran=True,
        drc_clean=not (ref_err or ref_unc or as_err or as_unc),
        drc_errors=ref_err,
        drc_unconnected=ref_unc,
        drc_warnings=ref_warn,
        drc_as_saved_errors=as_err,
        drc_as_saved_unconnected=as_unc,
        drc_refilled_errors=ref_err,
        drc_refilled_unconnected=ref_unc,
        kicad_version=kver or cli_ver,
        cache_hit=not missing,
        cache_key=cache_key,
        cache_dir=str(entry_dir),
        error_message="; ".join(err_msgs),
    )


class _MemoizedEmDelay:
    """Fast per-evaluation cache around 2D-PDE EM segment delay `vp(w, layer, stackup)`.

    By physical assumption, vias have NO controlled electrical length, so
    ``via_delay_ps`` defaults to ``0.0 ps``.
    """

    def __init__(
        self,
        stackup: str,
        config: RouterConfig,
        *,
        delay_fn: Optional[Callable[..., float]] = None,
        via_delay_ps: float = 0.0,
    ) -> None:
        self.stackup = stackup
        self.config = config
        self._custom_delay_fn = delay_fn
        self._seg_cache: Dict[Tuple[float, str, bool, Optional[float]], float] = {}
        self.nom_diff_gap = config.diff_gap("F.Cu")
        self.via_delay_ps = float(via_delay_ps)

    def segment_delay_ps_per_mm(
        self,
        width_mm: float,
        layer: str,
        *,
        is_diff: bool = False,
        gap_mm: Optional[float] = None,
    ) -> float:
        rw = round(max(0.05, float(width_mm)), 3)
        eff_gap = round(float(gap_mm), 3) if gap_mm is not None else (
            round(self.nom_diff_gap, 3) if is_diff else None
        )
        key = (rw, layer, bool(is_diff), eff_gap)
        cached = self._seg_cache.get(key)
        if cached is not None:
            return cached

        val: float
        if self._custom_delay_fn is not None:
            try:
                val = float(
                    self._custom_delay_fn(rw, layer, self.stackup, is_diff=is_diff, gap_mm=eff_gap)
                )
            except TypeError:
                val = float(self._custom_delay_fn(rw, layer, self.stackup))
        else:
            try:
                val = float(
                    em_delay_ps_per_mm(
                        rw,
                        layer=layer,
                        stackup=self.stackup,
                        is_diff=is_diff,
                        gap_mm=eff_gap,
                    )
                )
            except Exception:
                val = float(self.config.delay_ps_per_mm(layer, is_diff=is_diff))

        self._seg_cache[key] = val
        return val


def _pt_key(pt: Point2D, snap_mm: float = 0.010) -> Tuple[int, int]:
    return (int(round(pt.x / snap_mm)), int(round(pt.y / snap_mm)))


def _project_point_to_segment(pt: Point2D, a: Point2D, b: Point2D) -> Tuple[float, float, Point2D]:
    """Return `(t, perp_dist_mm, projected_point)` onto segment `a -> b` clamped to `[0, 1]`."""
    dx = b.x - a.x
    dy = b.y - a.y
    len_sq = dx * dx + dy * dy
    if len_sq < 1e-12:
        return 0.0, pt.distance_to(a), a
    t = max(0.0, min(1.0, ((pt.x - a.x) * dx + (pt.y - a.y) * dy) / len_sq))
    proj = Point2D(a.x + t * dx, a.y + t * dy)
    return t, pt.distance_to(proj), proj


def _build_em_net_graph(
    board: BoardModel,
    net_id: int,
    config: RouterConfig,
    delay_model: _MemoizedEmDelay,
    is_diff: bool,
    *,
    snap_mm: float = 0.010,
) -> Tuple[nx.Graph, Dict[str, List[Tuple[Any, ...]]], Dict[str, float], int, int]:
    """Build an exact multi-layer copper graph across `F.Cu / In1.Cu / In2.Cu / B.Cu`.

    Uses pure-trace EM-derived segment delays with ``via_delay = 0.0 ps`` by default.
    Handles interior T-junctions, 0402 pad landings (point-to-segment projection),
    and through-hole vias spanning all copper layers where this net carries tracks.
    Returns ``(graph, ref_to_nodes, layer_lengths_mm, via_count, layer_transition_count)``.
    """
    g = nx.Graph()
    layer_lengths: Dict[str, float] = {}
    sig_layers = set(_COPPER_LAYERS)

    net_segs = [s for s in board.get_segments_by_net(net_id) if s.layer in sig_layers and s.length_mm > 1e-5]
    net_arcs = [a for a in board.get_arcs_by_net(net_id) if a.layer in sig_layers and a.length_mm > 1e-5]
    net_vias = board.get_vias_by_net(net_id)
    net_pads = board.get_pads_by_net(net_id)

    segs_by_layer: Dict[str, List[TraceSegment]] = defaultdict(list)
    active_layers: Set[str] = set()
    for seg in net_segs:
        segs_by_layer[seg.layer].append(seg)
        active_layers.add(seg.layer)
        layer_lengths[seg.layer] = layer_lengths.get(seg.layer, 0.0) + seg.length_mm
    for arc in net_arcs:
        active_layers.add(arc.layer)
        layer_lengths[arc.layer] = layer_lengths.get(arc.layer, 0.0) + arc.length_mm

    def _add_edge(u: Tuple[Any, ...], v: Tuple[Any, ...], length_mm: float, delay_ps: float, is_via: bool) -> None:
        if u == v:
            return
        if g.has_edge(u, v):
            if delay_ps < g[u][v]["delay_ps"]:
                g[u][v].update(length_mm=length_mm, delay_ps=delay_ps, is_via=is_via)
        else:
            g.add_edge(u, v, length_mm=length_mm, delay_ps=delay_ps, is_via=is_via)

    splits_by_seg: Dict[Tuple[str, int], List[Tuple[float, Point2D]]] = defaultdict(list)

    # Register anchor points (pads + vias) per layer to split crossing segments cleanly
    anchor_pts_by_layer: Dict[str, List[Tuple[Point2D, float]]] = defaultdict(list)
    for via in net_vias:
        via_snap_r = max(0.05, via.pad_mm * 0.5 + 0.03)
        for lyr in active_layers:
            anchor_pts_by_layer[lyr].append((via.pos, via_snap_r))
    for pad in net_pads:
        p_layers = [lyr for lyr in _COPPER_LAYERS if lyr in pad.layers or "*.Cu" in pad.layers]
        if not p_layers:
            p_layers = ["F.Cu"]
        pad_snap_r = max(pad.size_mm) * 0.5 + 0.06
        for lyr in p_layers:
            anchor_pts_by_layer[lyr].append((pad.pos, pad_snap_r))

    for lyr, lsegs in segs_by_layer.items():
        anchors = anchor_pts_by_layer.get(lyr, ())
        if not anchors:
            continue
        for si, seg in enumerate(lsegs):
            min_x = min(seg.start.x, seg.end.x)
            max_x = max(seg.start.x, seg.end.x)
            min_y = min(seg.start.y, seg.end.y)
            max_y = max(seg.start.y, seg.end.y)
            for apt, tol in anchors:
                if apt.x < min_x - tol or apt.x > max_x + tol or apt.y < min_y - tol or apt.y > max_y + tol:
                    continue
                t, pdist, proj = _project_point_to_segment(apt, seg.start, seg.end)
                if pdist <= tol and 0.01 < t < 0.99:
                    splits_by_seg[(lyr, si)].append((t, proj))

    # Split segments at interior T-junctions where another segment endpoint lands mid-segment
    for lyr, lsegs in segs_by_layer.items():
        if len(lsegs) < 2:
            continue
        end_pts: Set[Tuple[int, int]] = set()
        end_coords: List[Point2D] = []
        for s in lsegs:
            for p in (s.start, s.end):
                kp = _pt_key(p, snap_mm)
                if kp not in end_pts:
                    end_pts.add(kp)
                    end_coords.append(p)
        for si, seg in enumerate(lsegs):
            tol = max(0.025, seg.width_mm * 0.5)
            min_x = min(seg.start.x, seg.end.x) - tol
            max_x = max(seg.start.x, seg.end.x) + tol
            min_y = min(seg.start.y, seg.end.y) - tol
            max_y = max(seg.start.y, seg.end.y) + tol
            for ep in end_coords:
                if ep.x < min_x or ep.x > max_x or ep.y < min_y or ep.y > max_y:
                    continue
                if ep.distance_to(seg.start) <= tol or ep.distance_to(seg.end) <= tol:
                    continue
                t, pdist, proj = _project_point_to_segment(ep, seg.start, seg.end)
                if pdist <= tol and 0.005 < t < 0.995:
                    splits_by_seg[(lyr, si)].append((t, proj))

    # Add copper segment edges with pure-trace EM delay
    layer_node_pts: Dict[str, Dict[Tuple[Any, ...], Point2D]] = defaultdict(dict)
    for lyr, lsegs in segs_by_layer.items():
        for si, seg in enumerate(lsegs):
            tpd = delay_model.segment_delay_ps_per_mm(seg.width_mm, lyr, is_diff=is_diff)
            split_list = splits_by_seg.get((lyr, si))
            pts: List[Point2D] = [seg.start]
            if split_list:
                split_list.sort(key=lambda item: item[0])
                for _, sp in split_list:
                    if sp.distance_to(pts[-1]) > 0.005:
                        pts.append(sp)
            if seg.end.distance_to(pts[-1]) > 0.001 or len(pts) == 1:
                pts.append(seg.end)
            for pa, pb in zip(pts[:-1], pts[1:]):
                sub_len = pa.distance_to(pb)
                if sub_len < 1e-5:
                    continue
                ka = _pt_key(pa, snap_mm)
                kb = _pt_key(pb, snap_mm)
                ua = (lyr, ka[0], ka[1])
                ub = (lyr, kb[0], kb[1])
                layer_node_pts[lyr][ua] = pa
                layer_node_pts[lyr][ub] = pb
                _add_edge(ua, ub, sub_len, sub_len * tpd, False)

    # Add arc edges with pure-trace EM delay
    for arc in net_arcs:
        tpd = delay_model.segment_delay_ps_per_mm(arc.width_mm, arc.layer, is_diff=is_diff)
        ka = _pt_key(arc.start, snap_mm)
        kb = _pt_key(arc.end, snap_mm)
        ua = (arc.layer, ka[0], ka[1])
        ub = (arc.layer, kb[0], kb[1])
        layer_node_pts[arc.layer][ua] = arc.start
        layer_node_pts[arc.layer][ub] = arc.end
        _add_edge(ua, ub, arc.length_mm, arc.length_mm * tpd, False)

    def contact(u, v, distance, layer, *, via=False):
        # Snapping models a copper contact, not a zero-length shortcut
        # through a pad or via annulus. Attribute in-plane travel to the
        # adjoining trace. Vertical delay is counted per layer change.
        tpd = 0.0
        if distance > 1e-9:
            edges = g[v].values() if v in g else ()
            tpd = next((e["delay_ps"]/e["length_mm"] for e in edges
                        if not e["is_via"] and e["length_mm"] > 1e-9), None)
            if tpd is None:
                tpd = delay_model.segment_delay_ps_per_mm(config.se_width(layer), layer, is_diff=is_diff)
        _add_edge(u, v, distance, distance*tpd + (half_via_delay if via else 0), via)

    half_via_delay = 0.5 * delay_model.via_delay_ps
    # Bridge tiny same-layer endpoint gaps (<= 0.045 mm) using bucketed spatial lookup
    merge_tol = 0.045
    for lyr, nmap in layer_node_pts.items():
        if len(nmap) < 2:
            continue
        buckets: Dict[Tuple[int, int], List[Tuple[Tuple[Any, ...], Point2D]]] = defaultdict(list)
        for nd, pt in nmap.items():
            bx = int(math.floor(pt.x / merge_tol))
            by = int(math.floor(pt.y / merge_tol))
            buckets[(bx, by)].append((nd, pt))
        for (bx, by), items in buckets.items():
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nbrs = buckets.get((bx + dx, by + dy))
                    if not nbrs:
                        continue
                    for u, pu in items:
                        for v, pv in nbrs:
                            if u >= v or g.has_edge(u, v):
                                continue
                            if pu.distance_to(pv) <= merge_tol:
                                contact(u, v, pu.distance_to(pv), lyr)

    # Connect vias across all active copper layers touched by this net (uses via.pad_mm!)
    g.graph["via_ps"] = delay_model.via_delay_ps
    layer_transitions = 0
    for vidx, via in enumerate(net_vias):
        v_node = ("VIA", vidx)
        via_snap_r = max(0.05, via.pad_mm * 0.5 + 0.04)
        touched_layers: Set[str] = set()
        for lyr in active_layers:
            nmap = layer_node_pts.get(lyr)
            if not nmap:
                continue
            for nd, pt in nmap.items():
                if pt.distance_to(via.pos) <= via_snap_r:
                    touched_layers.add(lyr)
                    contact(v_node, nd, pt.distance_to(via.pos), lyr, via=True)
        if len(touched_layers) >= 2:
            layer_transitions += 1
        elif len(via.layers) >= 2 and via.layers[0] != via.layers[1] and not net_segs:
            layer_transitions += 1

    # Connect pads across allowed layers and store pad layer metadata for accurate via transition counting
    ref_to_nodes: Dict[str, List[Tuple[Any, ...]]] = defaultdict(list)
    for pidx, pad in enumerate(net_pads):
        p_layers = tuple(lyr for lyr in _COPPER_LAYERS if lyr in pad.layers or "*.Cu" in pad.layers)
        if not p_layers:
            p_layers = ("F.Cu",)
        p_node = ("PAD", pad.footprint_ref, pidx)
        package = delay_model.config.flight_time.pads_ps.get(pad.footprint_ref, {})
        g.add_node(p_node, pad_layers=frozenset(p_layers), package_ps=package.get(pad.number, 0.0))
        snap_r = max(pad.size_mm) * 0.5 + 0.06
        for lyr in p_layers:
            nmap = layer_node_pts.get(lyr)
            if nmap:
                for nd, pt in nmap.items():
                    if pt.distance_to(pad.pos) <= snap_r:
                        contact(p_node, nd, pt.distance_to(pad.pos), lyr)
            # Bridge pad directly to coincident through-hole vias
            for vidx, via in enumerate(net_vias):
                if via.pos.distance_to(pad.pos) <= max(pad.size_mm)*0.5 + via.pad_mm*0.5:
                    contact(p_node, ("VIA", vidx), via.pos.distance_to(pad.pos), lyr, via=True)
        ref_to_nodes[pad.footprint_ref].append(p_node)

    return g, ref_to_nodes, layer_lengths, len(net_vias), layer_transitions


def _count_path_via_transitions(g: nx.Graph, path: Sequence[Tuple[Any, ...]]) -> int:
    """Count real layer-transition vias traversed along a `src -> dst` shortest path.

    Does NOT double-count or falsely count a same-layer pass-through via where both
    sides stay on the same copper layer.
    """
    n = len(path)
    if n < 3:
        return 0
    seen_vias: Set[Tuple[Any, ...]] = set()
    transitions = 0
    for idx in range(1, n - 1):
        nd = path[idx]
        if not nd or nd[0] != "VIA" or nd in seen_vias:
            continue
        prev_nd = path[idx - 1]
        next_nd = path[idx + 1]
        prev_kind = prev_nd[0] if prev_nd else ""
        next_kind = next_nd[0] if next_nd else ""

        if prev_kind in _COPPER_LAYERS and next_kind in _COPPER_LAYERS:
            if prev_kind != next_kind:
                transitions += 1
                seen_vias.add(nd)
        elif prev_kind == "PAD" and next_kind in _COPPER_LAYERS:
            pad_layers = g.nodes[prev_nd].get("pad_layers", frozenset())
            if next_kind not in pad_layers:
                transitions += 1
                seen_vias.add(nd)
        elif prev_kind in _COPPER_LAYERS and next_kind == "PAD":
            pad_layers = g.nodes[next_nd].get("pad_layers", frozenset())
            if prev_kind not in pad_layers:
                transitions += 1
                seen_vias.add(nd)
        elif prev_kind == "PAD" and next_kind == "PAD":
            pl_a = g.nodes[prev_nd].get("pad_layers", frozenset())
            pl_b = g.nodes[next_nd].get("pad_layers", frozenset())
            if not (pl_a & pl_b):
                transitions += 1
                seen_vias.add(nd)
    return transitions


def _shortest_path_delay_len(
    g: nx.Graph,
    src_nodes: Sequence[Tuple[Any, ...]],
    dst_nodes: Sequence[Tuple[Any, ...]],
) -> Optional[Tuple[float, float, int]]:
    """Return `(flight_time_ps, trace_length_mm, path_vias)` for minimum-delay `src -> dst` path.

    Tie-breaks equal-delay paths (common when `via_delay = 0.0`) by shorter trace length
    and fewer via transitions.
    """
    best: Optional[Tuple[float, float, int]] = None
    for s in src_nodes:
        if s not in g:
            continue
        lengths_by_node, paths_by_node = nx.single_source_dijkstra(g, s, weight="delay_ps")
        for d in dst_nodes:
            if d not in lengths_by_node:
                continue
            path = paths_by_node[d]
            # Only source and destination packages are traversed. A tapped
            # DRAM on the way to a different sink adds no internal delay.
            total_delay = g.nodes[s].get("package_ps", 0.0) + g.nodes[d].get("package_ps", 0.0)
            total_len = 0.0
            for a, b in zip(path[:-1], path[1:]):
                edge = g[a][b]
                total_len += float(edge["length_mm"])
                total_delay += float(edge["delay_ps"])
                if edge.get("is_via"):
                    total_delay -= 0.5 * g.graph.get("via_ps", 0.0)
            path_vias = _count_path_via_transitions(g, path)
            total_delay += path_vias * g.graph.get("via_ps", 0.0)
            cand = (total_delay, total_len, path_vias)
            if best is None or (cand[0], cand[1], cand[2]) < (best[0], best[1], best[2]):
                best = cand
    return best


def _count_dangling_stubs(
    g: nx.Graph,
    terminal_nodes: Set[Tuple[Any, ...]],
    *,
    min_stub_len_mm: float = STUB_MIN_LENGTH_MM,
) -> Tuple[int, float, float]:
    """Iteratively prune non-terminal degree-1 branches to measure dangling copper stubs."""
    if g.number_of_nodes() == 0:
        return 0, 0.0, 0.0

    pruned: Set[Tuple[Any, ...]] = set()
    active_deg: Dict[Tuple[Any, ...], int] = {n: g.degree(n) for n in g.nodes()}
    stub_lengths: List[float] = []
    leaves = [n for n, deg in active_deg.items() if deg == 1 and n not in terminal_nodes]
    visited_leaves: Set[Tuple[Any, ...]] = set(leaves)

    queue = list(leaves)
    while queue:
        leaf = queue.pop()
        if leaf in pruned or active_deg.get(leaf, 0) != 1 or leaf in terminal_nodes:
            continue
        chain_len = 0.0
        cur = leaf
        while cur not in terminal_nodes and cur not in pruned:
            nbrs = [nb for nb in g.neighbors(cur) if nb not in pruned]
            if len(nbrs) != 1:
                break
            nxt = nbrs[0]
            chain_len += float(g[cur][nxt].get("length_mm", 0.0))
            pruned.add(cur)
            active_deg[cur] = 0
            active_deg[nxt] = max(0, active_deg[nxt] - 1)
            cur = nxt
        if chain_len >= min_stub_len_mm:
            stub_lengths.append(chain_len)
        if cur not in terminal_nodes and cur not in pruned and active_deg.get(cur, 0) == 1 and cur not in visited_leaves:
            visited_leaves.add(cur)
            queue.append(cur)

    if not stub_lengths:
        return 0, 0.0, 0.0
    return len(stub_lengths), sum(stub_lengths), max(stub_lengths)


def _compute_bend_purity(
    board: BoardModel,
    ddr_ids: Set[int],
    *,
    signal_layers: Sequence[str] = _OUTER_LAYERS,
) -> Tuple[float, int, int]:
    """Return `(bend_obtuse_pct, bend_90_count, bend_acute_count)` across active signal layers."""
    sig_set = set(signal_layers) if signal_layers else set(_OUTER_LAYERS)

    def _bkey(pt: Point2D, snap: float = 0.005) -> Tuple[int, int]:
        return (int(round(pt.x / snap)), int(round(pt.y / snap)))

    pin_keys: Dict[Tuple[int, str], Set[Tuple[int, int]]] = defaultdict(set)
    for v in board.vias:
        if v.net_id in ddr_ids:
            for lyr in sig_set:
                pin_keys[(v.net_id, lyr)].add(_bkey(v.pos))
    for fp in board.footprints.values():
        for p in fp.pads:
            if p.net_id in ddr_ids:
                for lyr in sig_set:
                    if lyr in p.layers or "*.Cu" in p.layers:
                        pin_keys[(p.net_id, lyr)].add(_bkey(p.pos))

    adj: Dict[Tuple[int, str], Dict[Tuple[int, int], List[Tuple[float, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for seg in board.segments:
        if seg.net_id not in ddr_ids or seg.layer not in sig_set or seg.length_mm < 1e-4:
            continue
        dx = seg.end.x - seg.start.x
        dy = seg.end.y - seg.start.y
        adj[(seg.net_id, seg.layer)][_bkey(seg.start)].append((dx, dy))
        adj[(seg.net_id, seg.layer)][_bkey(seg.end)].append((-dx, -dy))

    total = 0
    obtuse = 0
    r90 = 0
    acute = 0
    for (nid, lyr), vmap in adj.items():
        pkeys = pin_keys[(nid, lyr)]
        for vkey, edges in vmap.items():
            if len(edges) != 2 or vkey in pkeys:
                continue
            (x1, y1), (x2, y2) = edges
            l1 = math.hypot(x1, y1)
            l2 = math.hypot(x2, y2)
            if l1 < 1e-4 or l2 < 1e-4:
                continue
            cos_t = max(-1.0, min(1.0, (x1 * x2 + y1 * y2) / (l1 * l2)))
            theta = math.degrees(math.acos(cos_t))
            total += 1
            if theta >= 134.0:
                obtuse += 1
            elif theta >= 88.0:
                r90 += 1
            else:
                acute += 1

    pct = 100.0 if total == 0 else round(100.0 * obtuse / total, 2)
    return pct, r90, acute


def _compute_return_path_coverage_pct(
    board: BoardModel,
    ddr_ids: Set[int],
    *,
    config: Optional[RouterConfig] = None,
    max_dist_mm: float = RETURN_PATH_MAX_DIST_MM,
) -> float:
    """Compute % of HS signal vias with a GND stitching via or GND PTH pad within `<= max_dist_mm`.

    Plane-less 2-layer boards (no inner planes and no copper zones) have no inner-plane
    reference transition penalty and return ``100.0``.
    """
    if _is_planeless_2layer_board(board, config):
        return 100.0
    hs_vias = [v for v in board.vias if v.net_id in ddr_ids]
    if not hs_vias:
        return 100.0

    gnd_ids = board.ddr_groups.gnd_net_ids
    gnd_pts: List[Point] = [Point(v.pos.x, v.pos.y) for v in board.vias if v.net_id in gnd_ids]
    for fp in board.footprints.values():
        for pad in fp.pads:
            if pad.net_id in gnd_ids and pad.pad_type == "thru_hole":
                gnd_pts.append(Point(pad.pos.x, pad.pos.y))
    if not gnd_pts:
        return 0.0

    tree = STRtree(gnd_pts)
    covered = 0
    for v in hs_vias:
        pt = Point(v.pos.x, v.pos.y)
        nearest_idx = int(tree.nearest(pt))
        if float(pt.distance(gnd_pts[nearest_idx])) <= max_dist_mm + 1e-6:
            covered += 1
    return round(100.0 * covered / len(hs_vias), 2)


def _compute_nominal_width_pct(board: BoardModel, config: RouterConfig) -> float:
    """Compute % of open-board active-signal-layer HS wirelength at per-layer nominal SE/diff width."""
    ddr_ids = board.ddr_groups.all_ddr_net_ids
    sig_layers = set(config.stackup.signal_layers) or set(_OUTER_LAYERS)
    open_total = 0.0
    open_nom = 0.0
    for seg in board.segments:
        if seg.net_id not in ddr_ids or seg.layer not in sig_layers or seg.length_mm < 1e-5:
            continue
        if board.segment_in_bga_neckdown_collar(seg):
            continue
        spec = board.ddr_groups.get(seg.net_id)
        target_w = (
            config.diff_width(seg.layer)
            if spec.signal_class.is_differential
            else config.se_width(seg.layer)
        )
        open_total += seg.length_mm
        if abs(seg.width_mm - target_w) <= 0.008:
            open_nom += seg.length_mm
    return 100.0 if open_total <= 0.0 else round(100.0 * open_nom / open_total, 2)


def pair_coupling_pct(board, config, dp, *, gap_tolerance_mm=0.050) -> float:
    """Fraction of exposed positive-rail length at the design gap to the negative rail."""
    sig_layers = set(config.stackup.signal_layers) or set(_OUTER_LAYERS)
    n_idx = SpatialIndex()
    for seg in board.get_segments_by_net(dp.neg_net_id):
        if seg.layer in sig_layers:
            n_idx.add_segment(seg)
    open_len = 0.0
    coupled_len = 0.0
    for seg in board.get_segments_by_net(dp.pos_net_id):
        if seg.layer not in sig_layers or seg.length_mm < 1e-4:
            continue
        if board.segment_in_bga_neckdown_collar(seg):
            continue
        nom_diff_g = config.diff_gap(seg.layer)
        open_len += seg.length_mm
        hits = n_idx.query_nearby(
            seg.layer, seg.to_copper_polygon(), nom_diff_g + gap_tolerance_mm + 0.10
        )
        min_g = min((d for _, d in hits), default=99.0)
        if abs(min_g - nom_diff_g) <= gap_tolerance_mm:
            coupled_len += seg.length_mm
    return 100.0 if open_len <= 0.0 else 100.0 * coupled_len / open_len


def _compute_sk9_diff_coupling(
    board: BoardModel,
    config: RouterConfig,
    via_counts: Dict[int, int],
    *,
    gap_tolerance_mm: float = 0.050,
) -> Tuple[float, float, bool]:
    """Compute `(min_coupled_pct, mean_coupled_pct, sk9_pass)` across CK & DQS diff pairs."""
    all_pairs = list(board.ddr_groups.clock_pairs) + [
        bl.dqs_pair for bl in board.ddr_groups.byte_lanes.values() if bl.dqs_pair is not None
    ]
    if not all_pairs:
        return 100.0, 100.0, True

    coupled_pcts: List[float] = []
    all_via_matched = True
    for dp in all_pairs:
        if via_counts.get(dp.pos_net_id, 0) != via_counts.get(dp.neg_net_id, 0):
            all_via_matched = False
        pct = pair_coupling_pct(board, config, dp, gap_tolerance_mm=gap_tolerance_mm)
        coupled_pcts.append(pct)

    min_pct = round(min(coupled_pcts), 2)
    mean_pct = round(sum(coupled_pcts) / len(coupled_pcts), 2)
    passed = all_via_matched and (min_pct >= SK9_MIN_COUPLED_PCT)
    return min_pct, mean_pct, passed


def _rms(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return math.sqrt(sum(v * v for v in values) / len(values))


def _resolve_stackup_name(stackup: str, board: Optional[BoardModel] = None) -> str:
    s = (stackup or "").strip()
    if s in _VALID_STACKUP_PRESETS:
        # When caller used default 4L stackup without BoardSpec, honor explicit 2L/6L/8L KiCad layer table
        if board is not None and board.layers and s == "JLC04161H-3313":
            cu_cnt = sum(1 for lyr in board.layers if lyr in _COPPER_LAYERS)
            if cu_cnt == 2:
                return "JLC02161H-2L"
            if cu_cnt == 6:
                return "JLC06161H-3313"
            if cu_cnt >= 8:
                return "JLC08161H-3313"
        return s
    su = s.upper()
    if "02161" in su or su.endswith("-2L") or su == "2L":
        return "JLC02161H-2L"
    if "08161" in su or "8L" in su:
        return "JLC08161H-3313"
    if "06161" in su or "6L" in su:
        return "JLC06161H-3313"
    if "7628" in su:
        return "JLC04161H-7628"
    return "JLC04161H-3313"


def _resolve_board_config(board: BoardModel, stackup: str, spec: Optional[BoardSpec]) -> RouterConfig:
    """Build a RouterConfig adapted to the board's DRAM/IC refs, topology, and 2L/4L/6L/8L stackup."""
    topo = spec.topology if spec is not None else "fly_by"
    stk = stackup if (spec is not None and stackup in _VALID_STACKUP_PRESETS) else _resolve_stackup_name(stackup, board)
    ddr_ids = board.ddr_groups.all_ddr_net_ids
    if board.ddr_groups.explicit_source:
        cfg = build_preset_config(stk, "50_100", topo)
        cfg.topology.addr_cmd_ctrl_clock.source_ref = board.ddr_groups.explicit_source
        cfg.topology.addr_cmd_ctrl_clock.dram_order = list(board.ddr_groups.explicit_drams)
        return cfg

    # Resolve source/controller reference when default "U1" is absent (e.g. U_SRC or SOC_CTRL)
    src_ref = "U1"
    if src_ref not in board.footprints and board.footprints:
        if "U_SRC" in board.footprints:
            src_ref = "U_SRC"
        else:
            fp_hs_counts = {
                ref: len({p.net_id for p in fp.pads if p.net_id in ddr_ids})
                for ref, fp in board.footprints.items()
            }
            active_fps = [ref for ref, cnt in fp_hs_counts.items() if cnt > 0]
            if active_fps:
                src_ref = max(
                    active_fps,
                    key=lambda r: (fp_hs_counts[r], len(board.footprints[r].pads), r),
                )

    dram_refs = sorted(
        {
            bl.dram_ref
            for bl in board.ddr_groups.byte_lanes.values()
            if bl.dram_ref in board.footprints and bl.dram_ref != src_ref
        },
        key=lambda ref: (board.footprints[ref].pos.x, board.footprints[ref].pos.y, ref),
    )
    if not dram_refs and board.footprints:
        dram_refs = sorted(
            [
                ref
                for ref, fp in board.footprints.items()
                if ref != src_ref
                and not fp.is_vtt_resistor
                and not fp.is_decoupling_cap
                and any(p.net_id in ddr_ids for p in fp.pads)
                and len(fp.pads) >= 4
            ],
            key=lambda ref: (board.footprints[ref].pos.x, board.footprints[ref].pos.y, ref),
        )

    dram_count = 4 if len(dram_refs) >= 4 else 2
    cfg = build_preset_config(stk, "50_100", topo, dram_count=dram_count)  # type: ignore[arg-type]
    cfg.topology.addr_cmd_ctrl_clock.source_ref = src_ref
    if dram_refs:
        cfg.topology.addr_cmd_ctrl_clock.dram_order = list(dram_refs)
    return cfg


def compute_routing_quality_score_100(
    *,
    drc_ran: bool,
    drc_errors: int,
    drc_unconnected: int,
    paths_expected: int,
    paths_found: int,
    g6_parity_pass: bool,
    g6_parity_max_delta_mm: float,
    total_stub_length_mm: float,
    sk1_worst_diff_pair_ps: float,
    sk1_pass_count: int,
    sk1_total_pairs: int,
    sk2_worst_byte_dq_dqs_ps: float,
    sk2_pass_count: int,
    sk2_total_signals: int,
    sk4_worst_acc_ck_ps: float,
    sk4_pass_count: int,
    sk4_total_paths: int,
    sk9_mean_diff_coupled_pct: float,
    mean_vias_per_net: float,
    return_path_coverage_pct: float,
    inner_plane_hs_segs: int,
    inner_plane_hs_mm: float,
    bend_obtuse_pct: float,
    bend_90_count: int,
    bend_acute_count: int,
    clearance_3w_pct: float,
    nominal_width_pct: float,
    em_metrics: Optional[EmCrosstalkImpedanceMetrics] = None,
) -> float:
    """Compute documented 0..100 composite routing quality score (pure-trace EM skews, 0 ps/via).

    Weights (100 pts when `drc_ran=True`; renormalized over 75 non-DRC pts when `drc_ran=False`):
      - **DRC Cleanliness (25 pts)**: `25 * exp(-0.18 * (errors + unconnected))`
      - **Connectivity, Parity & Stubs (15 pts)**:
        * Path completion (`8 pts`): `8 * (paths_found / paths_expected)`
        * G6 parity (`4 pts`): full 4 pts if `< 0.05 mm`, linear taper to 0 at `5 mm`
        * Stubs (`3 pts`): `3 * exp(-0.25 * total_stub_length_mm)`
      - **EM-Velocity Pure-Trace Skew Closure (25 pts)**:
        * SK-1 intra-pair `<= 2 ps` (`8 pts`): 50% pass ratio + 50% exp excess penalty
        * SK-2 DQ/DM-to-DQS `<= 15 ps` (`7 pts`): 50% pass ratio + 50% exp excess penalty
        * SK-4 ACC-to-CK `<= 25 ps` (`6 pts`): 50% pass ratio + 50% exp excess penalty
        * SK-9 diff pair coupling (`4 pts`): linear with mean coupled `%`
      - **Vias & Return-Path (15 pts)**:
        * Mean vias/net (`6 pts`): full at `<= 2.0`, 0 at `>= 6.0`
        * Return-path stitching within `<= 1.50 mm` (`5 pts`)
        * Solid inner planes (`4 pts`): full if `0` HS inner-plane segs, exp taper otherwise
      - **Geometry & Design Rules (20 pts)**:
        * Bend purity (`7 pts`): `(obtuse%/100) * exp(-0.15 * (bend90 + 2*acute))`
        * 3W spacing compliance (`7 pts`): linear with `clearance_3w_pct`
        * Nominal controlled-impedance width (`6 pts`): linear with `nominal_width_pct`

    When ``em_metrics`` is provided, applies a 10% blend with ``em_metrics.em_si_score_100``.
    """
    path_ratio = paths_found / max(1, paths_expected)
    conn_pts = 8.0 * max(0.0, min(1.0, path_ratio))
    parity_pts = 4.0 if g6_parity_pass else 4.0 * max(0.0, 1.0 - g6_parity_max_delta_mm / 5.0)
    stub_pts = 3.0 * math.exp(-0.25 * max(0.0, total_stub_length_mm))

    sk1_ratio = sk1_pass_count / max(1, sk1_total_pairs)
    sk1_pts = 8.0 * (0.5 * sk1_ratio + 0.5 * math.exp(-0.08 * max(0.0, sk1_worst_diff_pair_ps - SK1_LIMIT_PS)))

    sk2_ratio = sk2_pass_count / max(1, sk2_total_signals)
    sk2_pts = 7.0 * (0.5 * sk2_ratio + 0.5 * math.exp(-0.03 * max(0.0, sk2_worst_byte_dq_dqs_ps - SK2_LIMIT_PS)))

    sk4_ratio = sk4_pass_count / max(1, sk4_total_paths)
    sk4_pts = 6.0 * (0.5 * sk4_ratio + 0.5 * math.exp(-0.02 * max(0.0, sk4_worst_acc_ck_ps - SK4_LIMIT_PS)))

    sk9_pts = 4.0 * max(0.0, min(1.0, sk9_mean_diff_coupled_pct / 100.0))

    via_pts = 6.0 * max(0.0, min(1.0, (6.0 - mean_vias_per_net) / 4.0))
    ret_pts = 5.0 * max(0.0, min(1.0, return_path_coverage_pct / 100.0))
    plane_pts = 4.0 if inner_plane_hs_segs == 0 else 4.0 * math.exp(-0.05 * max(0.0, inner_plane_hs_mm))

    bend_pts = (
        7.0
        * max(0.0, min(1.0, bend_obtuse_pct / 100.0))
        * math.exp(-0.15 * max(0, bend_90_count + 2 * bend_acute_count))
    )
    clr_pts = 7.0 * max(0.0, min(1.0, clearance_3w_pct / 100.0))
    wid_pts = 6.0 * max(0.0, min(1.0, nominal_width_pct / 100.0))

    non_drc_sum = (
        conn_pts + parity_pts + stub_pts
        + sk1_pts + sk2_pts + sk4_pts + sk9_pts
        + via_pts + ret_pts + plane_pts
        + bend_pts + clr_pts + wid_pts
    )

    if drc_ran:
        drc_pts = 25.0 * math.exp(-0.18 * max(0, drc_errors + drc_unconnected))
        base_score = drc_pts + non_drc_sum
    else:
        base_score = non_drc_sum * (100.0 / 75.0)

    if em_metrics is not None:
        final_score = 0.90 * base_score + 0.10 * float(em_metrics.em_si_score_100)
    else:
        final_score = base_score
    return round(max(0.0, min(100.0, final_score)), 3)


def evaluate_routing_quality(
    pcb_path: Union[str, Path],
    stackup: str = "JLC04161H-3313",
    *,
    pro_path: Optional[Union[str, Path]] = None,
    run_drc: bool = True,
    board: Optional[BoardModel] = None,
    spec: Optional[BoardSpec] = None,
    em_metrics: Optional[EmCrosstalkImpedanceMetrics] = None,
    drc_cache_dir: Optional[Union[str, Path]] = None,
    delay_fn: Optional[Callable[..., float]] = None,
    via_delay_ps: float = 0.0,
    flight_time: Optional[FlightTime] = None,
    kicad_cli: Optional[Union[str, Path]] = None,
) -> RoutingQualityMetrics:
    """Evaluate routing quality, cached KiCad 10 DRC, and uncontrolled-via memory specs.

    Defaults to ``via_delay_ps = 0.0`` (vias have no controlled length); every skew
    is reported as pure-trace length ``ΔL (mm)`` [pure-trace EM ``ΔT (ps)``] + ``Δvias``.
    """
    pcb = Path(pcb_path).resolve()
    eff_stackup = stackup or (spec.stackup if spec is not None else "JLC04161H-3313")
    eff_pro = pro_path if pro_path is not None else (spec.pro_path if spec is not None else None)

    if board is None:
        init_stk = _resolve_stackup_name(eff_stackup)
        init_cfg = build_preset_config(
            init_stk,  # type: ignore[arg-type]
            "50_100",
            spec.topology if spec is not None else "fly_by",
        )
        board = read_kicad_pcb(pcb, init_cfg)

    cfg = _resolve_board_config(board, eff_stackup, spec)
    if flight_time is not None:
        cfg.flight_time = flight_time
        via_delay_ps = flight_time.via_ps
    eff_stackup = cfg.stackup.preset
    ddr_ids = board.ddr_groups.all_ddr_net_ids
    src_ref = cfg.topology.addr_cmd_ctrl_clock.source_ref
    dram_refs = list(cfg.topology.addr_cmd_ctrl_clock.dram_order)

    # 1. Read-only SHA-256 cached KiCad 10 DRC
    if run_drc:
        drc = run_cached_kicad_drc(
            pcb,
            pro_path=eff_pro,
            cache_dir=drc_cache_dir,
            kicad_cli=kicad_cli,
        )
    else:
        drc = CachedDRCResult(
            drc_ran=False,
            drc_clean=False,
            drc_errors=0,
            drc_unconnected=0,
            drc_warnings=0,
            drc_as_saved_errors=0,
            drc_as_saved_unconnected=0,
            drc_refilled_errors=0,
            drc_refilled_unconnected=0,
            kicad_version="skipped",
            cache_hit=False,
            cache_key="",
            cache_dir="",
        )

    # 2. Inner-plane HS routing (strictly on configured reference plane layers) & net-level via counts
    plane_layer_set = set(cfg.stackup.plane_layers.keys())
    inner_plane_segs = 0
    inner_plane_mm = 0.0
    for seg in board.segments:
        if seg.net_id in ddr_ids and seg.layer in plane_layer_set and seg.length_mm > 1e-5:
            inner_plane_segs += 1
            inner_plane_mm += seg.length_mm

    via_counts: Dict[int, int] = {nid: 0 for nid in ddr_ids}
    for v in board.vias:
        if v.net_id in via_counts:
            via_counts[v.net_id] += 1
    total_hs_vias = sum(via_counts.values())
    max_vias_per_net = max(via_counts.values(), default=0)
    mean_vias_per_net = round(total_hs_vias / max(1, len(via_counts)), 3)

    # 3. Exact copper graph extraction across ALL 4 layers (0.0 ps/via by default)
    delay_model = _MemoizedEmDelay(
        eff_stackup,
        cfg,
        delay_fn=delay_fn,
        via_delay_ps=via_delay_ps,
    )

    hs_nets_expected = spec.expected_hs_nets if spec is not None else len(ddr_ids)
    hs_nets_routed = 0
    paths_expected = 0
    paths_found = 0
    total_layer_transitions = 0
    total_stub_count = 0
    total_stub_len = 0.0
    max_stub_len = 0.0

    # Per-net sink path metrics: net_name -> {sink_ref: (trace_delay_ps, trace_len_mm, path_vias)}
    sink_paths: Dict[str, Dict[str, Tuple[float, float, int]]] = {}

    for nid in sorted(ddr_ids):
        nspec = board.ddr_groups.get(nid)
        net_segs = board.get_segments_by_net(nid)
        net_arcs = board.get_arcs_by_net(nid)
        if net_segs or net_arcs:
            hs_nets_routed += 1

        g, ref_to_nodes, _llens, _vcnt, ltrans = _build_em_net_graph(
            board, nid, cfg, delay_model, is_diff=nspec.signal_class.is_differential
        )
        total_layer_transitions += ltrans

        src_nodes = ref_to_nodes.get(src_ref, [])
        sink_refs = [r for r in sorted(ref_to_nodes.keys()) if r != src_ref]
        paths_expected += len(sink_refs)

        for_net: Dict[str, Tuple[float, float, int]] = {}
        for sref in sink_refs:
            res = _shortest_path_delay_len(g, src_nodes, ref_to_nodes[sref])
            if res is not None:
                paths_found += 1
                for_net[sref] = res  # (pure_trace_delay_ps, trace_length_mm, path_vias)
        sink_paths[nspec.name] = for_net

        terminals: Set[Tuple[Any, ...]] = set()
        for nodes in ref_to_nodes.values():
            terminals.update(nodes)
        scnt, slen, smax = _count_dangling_stubs(g, terminals)
        total_stub_count += scnt
        total_stub_len += slen
        if smax > max_stub_len:
            max_stub_len = smax

    if spec is not None and paths_expected == 0:
        paths_expected = spec.expected_sink_paths
    connectivity_complete = (paths_expected > 0) and (paths_found >= paths_expected)

    # 4. G6 parity & same-net clearance
    parity = check_copper_graph_length_parity(board, cfg, max_delta_mm=G6_PARITY_LIMIT_MM)
    g6_max_delta = float(parity.get("max_delta_mm", 0.0) or 0.0)
    g6_pass = bool(parity.get("passed", False))

    self_short = check_same_net_self_shorts(board, cfg, min_clearance_mm=0.140)
    raw_min_clr = self_short.get("min_clearance_mm")
    same_net_min_clr = round(float(raw_min_clr), 4) if raw_min_clr is not None else 1.0

    # 5. Authoritative Uncontrolled-Via Memory Specifications (SPEC-1 .. SPEC-5)
    def _path(net_name: str, sink_ref: str) -> Optional[Tuple[float, float, int]]:
        return sink_paths.get(net_name, {}).get(sink_ref)

    # --- SPEC-1: Differential Intra-Pair (CK at each DRAM + DQSx at its DRAM) ---
    sk1_ps_vals: List[float] = []
    sk1_mm_vals: List[float] = []
    sk1_via_diffs: List[int] = []
    sk1_pass_cnt = 0
    sk1_sym_cnt = 0
    sk1_max_vias = 0
    sk1_all_mem_ok = True

    def _eval_diff_pair_check(pos_name: str, neg_name: str, sink_ref: str, via_cap: int) -> None:
        nonlocal sk1_pass_cnt, sk1_sym_cnt, sk1_max_vias, sk1_all_mem_ok
        pp = _path(pos_name, sink_ref)
        pn = _path(neg_name, sink_ref)
        if pp is None or pn is None:
            sk1_all_mem_ok = False
            return
        tp, lp, vp = pp
        tn, ln, vn = pn
        d_ps = abs(tp - tn)
        d_mm = abs(lp - ln)
        dv = abs(vp - vn)
        pv_max = max(vp, vn)
        sk1_ps_vals.append(d_ps)
        sk1_mm_vals.append(d_mm)
        sk1_via_diffs.append(dv)
        if pv_max > sk1_max_vias:
            sk1_max_vias = pv_max
        if d_ps <= SK1_LIMIT_PS + 1e-6:
            sk1_pass_cnt += 1
        if dv == 0:
            sk1_sym_cnt += 1
        if not (d_mm <= SPEC1_DIFF_MM + 1e-6 and dv == 0 and pv_max <= via_cap):
            sk1_all_mem_ok = False

    for cp in board.ddr_groups.clock_pairs:
        for dref in dram_refs:
            _eval_diff_pair_check(cp.pos_name, cp.neg_name, dref, SPEC_ACC_CK_VIA_CAP)
    for bl in sorted(board.ddr_groups.byte_lanes.values(), key=lambda x: x.lane_id):
        if bl.dqs_pair is not None:
            _eval_diff_pair_check(
                bl.dqs_pair.pos_name, bl.dqs_pair.neg_name, bl.dram_ref, SPEC_BYTE_VIA_CAP
            )

    sk1_total = len(sk1_ps_vals)
    sk1_worst_ps = round(max(sk1_ps_vals, default=0.0), 3)
    sk1_rms_ps = round(_rms(sk1_ps_vals), 3)
    sk1_worst_mm = round(max(sk1_mm_vals, default=0.0), 4)
    sk1_rms_mm = round(_rms(sk1_mm_vals), 4)
    sk1_worst_via_diff = max(sk1_via_diffs, default=0)
    sk1_pass = (sk1_total > 0) and (sk1_pass_cnt == sk1_total)
    sk1_mem_spec_pass = (sk1_total > 0) and sk1_all_mem_ok

    # --- SPEC-2: Intra-Byte DQ/DM to DQS ---
    dqs_ref_by_lane: Dict[int, Tuple[str, float, float, int]] = {}  # lane -> (dram, t_dqs, l_dqs, v_dqs_max)
    sk2_ps_vals: List[float] = []
    sk2_mm_vals: List[float] = []
    sk2_via_diffs: List[int] = []
    sk2_pass_cnt = 0
    sk2_via_parity_cnt = 0
    sk2_max_byte_vias = 0
    sk2_ug586_cnt = 0
    sk2_ug933_cnt = 0
    sk2_jedec_cnt = 0
    max_dq_trace_mm = 0.0

    for lane_id, bl in sorted(board.ddr_groups.byte_lanes.items()):
        if bl.dqs_pair is None:
            continue
        pp = _path(bl.dqs_pair.pos_name, bl.dram_ref)
        pn = _path(bl.dqs_pair.neg_name, bl.dram_ref)
        if pp is None or pn is None:
            continue
        tp, lp, vp = pp
        tn, ln, vn = pn
        t_dqs = 0.5 * (tp + tn)
        l_dqs = 0.5 * (lp + ln)
        v_dqs = max(vp, vn)
        sk2_max_byte_vias = max(sk2_max_byte_vias, vp, vn)
        max_dq_trace_mm = max(max_dq_trace_mm, lp, ln)
        dqs_ref_by_lane[lane_id] = (bl.dram_ref, t_dqs, l_dqs, v_dqs)

        members = list(bl.dq_net_ids) + ([bl.dm_net_id] if bl.dm_net_id is not None else [])
        for nid in members:
            sname = board.ddr_groups.get(nid).name
            psig = _path(sname, bl.dram_ref)
            if psig is None:
                continue
            td, ld, vd = psig
            sk2_max_byte_vias = max(sk2_max_byte_vias, vd)
            max_dq_trace_mm = max(max_dq_trace_mm, ld)
            d_ps = abs(td - t_dqs)
            d_mm = abs(ld - l_dqs)
            dv = abs(vd - v_dqs)
            sk2_ps_vals.append(d_ps)
            sk2_mm_vals.append(d_mm)
            sk2_via_diffs.append(dv)
            if d_ps <= SK2_LIMIT_PS + 1e-6:
                sk2_pass_cnt += 1
            if dv == 0:
                sk2_via_parity_cnt += 1
            if d_mm <= SPEC2_UG586_MM + 1e-6:
                sk2_ug586_cnt += 1
            if d_mm <= SPEC2_UG933_MM + 1e-6:
                sk2_ug933_cnt += 1
            if d_mm <= SPEC2_JEDEC_MM + 1e-6:
                sk2_jedec_cnt += 1

    sk2_total = len(sk2_ps_vals)
    sk2_worst_ps = round(max(sk2_ps_vals, default=0.0), 3)
    sk2_rms_ps = round(_rms(sk2_ps_vals), 3)
    sk2_worst_mm = round(max(sk2_mm_vals, default=0.0), 4)
    sk2_rms_mm = round(_rms(sk2_mm_vals), 4)
    sk2_worst_via_diff = max(sk2_via_diffs, default=0)
    sk2_pass = (sk2_total > 0) and (sk2_pass_cnt == sk2_total)
    byte_via_cap_2_pass = (sk2_total > 0) and (sk2_max_byte_vias <= SPEC_BYTE_VIA_CAP)
    sk2_mem_spec_pass = (
        (sk2_total > 0)
        and (sk2_ug933_cnt == sk2_total)
        and (sk2_worst_via_diff == 0)
        and byte_via_cap_2_pass
    )

    # --- SPEC-3: ACC (24 clocked signals, excl. DDR_DRST_B) to CK at EVERY DRAM ---
    # --- SPEC-4: Write-leveling window (CK vs DQS per byte lane on U_k) ---
    sk3_abs_vals_ps: List[float] = []
    wl_deltas_mm: List[float] = []
    wl_via_diffs: List[int] = []

    sk4_ps_vals: List[float] = []
    sk4_mm_vals: List[float] = []
    sk4_via_diffs: List[int] = []
    sk4_pass_cnt = 0
    acc_ck_via_parity_cnt = 0
    acc_ck_max_path_vias = 0
    acc_ck_ug933_cnt = 0
    acc_ck_25ps_cnt = 0
    acc_ck_jedec_cnt = 0
    max_acc_ck_trace_mm = 0.0

    # Strictly exclude async reset nets even if ever grouped near ACC
    rst_ids = set(board.ddr_groups.reset_net_ids)
    clocked_acc_ids = [nid for nid in board.ddr_groups.acc_net_ids if nid not in rst_ids]

    if board.ddr_groups.clock_pairs:
        ck = board.ddr_groups.clock_pairs[0]
        for dref in dram_refs:
            pck_p = _path(ck.pos_name, dref)
            pck_n = _path(ck.neg_name, dref)
            if pck_p is None or pck_n is None:
                continue
            tck_p, lck_p, vck_p = pck_p
            tck_n, lck_n, vck_n = pck_n
            t_ck = 0.5 * (tck_p + tck_n)
            l_ck = 0.5 * (lck_p + lck_n)
            v_ck = max(vck_p, vck_n)
            acc_ck_max_path_vias = max(acc_ck_max_path_vias, vck_p, vck_n)
            max_acc_ck_trace_mm = max(max_acc_ck_trace_mm, lck_p, lck_n)

            for _lane_id, (lane_dram, t_dqs, l_dqs, v_dqs) in sorted(dqs_ref_by_lane.items()):
                if lane_dram != dref:
                    continue
                sk3_abs_vals_ps.append(abs(t_ck - t_dqs))
                wl_deltas_mm.append(l_ck - l_dqs)
                wl_via_diffs.append(abs(v_ck - v_dqs))

            for nid in clocked_acc_ids:
                aname = board.ddr_groups.get(nid).name
                pa = _path(aname, dref)
                if pa is None:
                    continue
                ta, la, va = pa
                acc_ck_max_path_vias = max(acc_ck_max_path_vias, va)
                max_acc_ck_trace_mm = max(max_acc_ck_trace_mm, la)
                d_ps = abs(ta - t_ck)
                d_mm = abs(la - l_ck)
                dv = abs(va - v_ck)
                sk4_ps_vals.append(d_ps)
                sk4_mm_vals.append(d_mm)
                sk4_via_diffs.append(dv)
                if d_ps <= SK4_LIMIT_PS + 1e-6:
                    sk4_pass_cnt += 1
                if dv == 0:
                    acc_ck_via_parity_cnt += 1
                if d_mm <= SPEC3_UG933_MM + 1e-6:
                    acc_ck_ug933_cnt += 1
                if d_mm <= SPEC3_TN4113_MM + 1e-6:
                    acc_ck_25ps_cnt += 1
                if d_mm <= SPEC3_JEDEC_1T_MM + 1e-6:
                    acc_ck_jedec_cnt += 1

    sk3_worst_ps = round(max(sk3_abs_vals_ps, default=0.0), 3)
    wl_min_mm = round(min(wl_deltas_mm, default=0.0), 4)
    wl_max_mm = round(max(wl_deltas_mm, default=0.0), 4)
    wl_worst_via_diff = max(wl_via_diffs, default=0)
    wl_ug933_strict_pass = bool(wl_deltas_mm) and (
        SPEC4_WL_STRICT_MIN_MM - 1e-6 <= wl_min_mm
        and wl_max_mm <= SPEC4_WL_STRICT_MAX_MM + 1e-6
    )
    wl_mig_capture_pass = bool(wl_deltas_mm) and (
        SPEC4_WL_MIG_MIN_MM - 1e-6 <= wl_min_mm
        and wl_max_mm <= SPEC4_WL_MIG_MAX_MM + 1e-6
    )

    sk4_total = len(sk4_ps_vals)
    sk4_worst_ps = round(max(sk4_ps_vals, default=0.0), 3)
    sk4_rms_ps = round(_rms(sk4_ps_vals), 3)
    acc_ck_worst_mm = round(max(sk4_mm_vals, default=0.0), 4)
    acc_ck_rms_mm = round(_rms(sk4_mm_vals), 4)
    acc_ck_worst_via_diff = max(sk4_via_diffs, default=0)
    sk4_pass = (sk4_total > 0) and (sk4_pass_cnt == sk4_total)
    acc_ck_via_cap_4_pass = (sk4_total > 0) and (acc_ck_max_path_vias <= SPEC_ACC_CK_VIA_CAP)
    acc_ck_mem_spec_pass = (
        (sk4_total > 0)
        and (acc_ck_ug933_cnt == sk4_total)
        and acc_ck_via_cap_4_pass
    )

    # --- SPEC-5: Overall verdicts & concise diagnosis ---
    max_len_ok = (
        max_dq_trace_mm <= SPEC5_MAX_DQ_MM + 1e-6
        and max_acc_ck_trace_mm <= SPEC5_MAX_ACC_CK_MM + 1e-6
    )
    stub_ok = max_stub_len <= SPEC5_MAX_STUB_MM + 1e-6
    drc_ok = drc.drc_ran and drc.drc_clean

    meets_ug933_ug586_strict_spec = (
        drc_ok
        and connectivity_complete
        and sk1_mem_spec_pass
        and sk2_mem_spec_pass
        and acc_ck_mem_spec_pass
        and wl_ug933_strict_pass
        and max_len_ok
        and stub_ok
        and byte_via_cap_2_pass
        and acc_ck_via_cap_4_pass
    )
    meets_jedec_ddr3l_1066_window = (
        drc_ok
        and connectivity_complete
        and sk1_mem_spec_pass
        and (sk2_total > 0 and sk2_ug933_cnt == sk2_total and byte_via_cap_2_pass)
        and (sk4_total > 0 and acc_ck_jedec_cnt == sk4_total)
        and wl_mig_capture_pass
        and max_len_ok
    )

    summary_pass: List[str] = []
    summary_fail: List[str] = []
    for tag, ok in (
        ("DRC", drc_ok),
        ("CONN", connectivity_complete),
        ("SPEC1_DIFF", sk1_mem_spec_pass),
        ("SPEC2_BYTE", sk2_mem_spec_pass),
        ("SPEC3_ACC", acc_ck_mem_spec_pass),
        ("SPEC4_WL", wl_ug933_strict_pass),
        ("SPEC5_LEN", max_len_ok),
        ("STUB", stub_ok),
        ("BYTE_VIA<=2", byte_via_cap_2_pass),
        ("ACC_VIA<=4", acc_ck_via_cap_4_pass),
    ):
        (summary_pass if ok else summary_fail).append(tag)
    if meets_ug933_ug586_strict_spec:
        verdict = "PASS_STRICT_UG933_UG586"
    elif meets_jedec_ddr3l_1066_window:
        verdict = "PASS_JEDEC_1066"
    else:
        verdict = "FAIL"
    memory_spec_summary = (
        f"{verdict} | pass=[{','.join(summary_pass) or 'none'}] "
        f"| fail=[{','.join(summary_fail) or 'none'}] "
        f"| ΔL/Δv: SK1={sk1_worst_mm:.2f}mm/{sk1_worst_via_diff}v, "
        f"SK2={sk2_worst_mm:.2f}mm/{sk2_worst_via_diff}v, "
        f"ACC={acc_ck_worst_mm:.2f}mm/{acc_ck_worst_via_diff}v, "
        f"WL=[{wl_min_mm:.1f},{wl_max_mm:.1f}]mm"
    )

    # SK-9: Differential pair coupling % & via parity
    sk9_min_pct, sk9_mean_pct, sk9_pass = _compute_sk9_diff_coupling(board, cfg, via_counts)

    # 6. Return-path coverage, bend purity, 3W spacing, nominal width
    return_path_pct = _compute_return_path_coverage_pct(board, ddr_ids, config=cfg)
    bend_obtuse_pct, bend_90_cnt, bend_acute_cnt = _compute_bend_purity(
        board, ddr_ids, signal_layers=cfg.stackup.signal_layers
    )
    _checked, clearance_3w_pct, _min_clr, _sviol, _nviol = _check_spacing_and_neckdown(board, cfg)
    nominal_width_pct = _compute_nominal_width_pct(board, cfg)

    # 7. Composite 0..100 routing quality score
    quality_score = compute_routing_quality_score_100(
        drc_ran=drc.drc_ran,
        drc_errors=drc.drc_errors,
        drc_unconnected=drc.drc_unconnected,
        paths_expected=paths_expected,
        paths_found=paths_found,
        g6_parity_pass=g6_pass,
        g6_parity_max_delta_mm=g6_max_delta,
        total_stub_length_mm=total_stub_len,
        sk1_worst_diff_pair_ps=sk1_worst_ps,
        sk1_pass_count=sk1_pass_cnt,
        sk1_total_pairs=sk1_total,
        sk2_worst_byte_dq_dqs_ps=sk2_worst_ps,
        sk2_pass_count=sk2_pass_cnt,
        sk2_total_signals=sk2_total,
        sk4_worst_acc_ck_ps=sk4_worst_ps,
        sk4_pass_count=sk4_pass_cnt,
        sk4_total_paths=sk4_total,
        sk9_mean_diff_coupled_pct=sk9_mean_pct,
        mean_vias_per_net=mean_vias_per_net,
        return_path_coverage_pct=return_path_pct,
        inner_plane_hs_segs=inner_plane_segs,
        inner_plane_hs_mm=inner_plane_mm,
        bend_obtuse_pct=bend_obtuse_pct,
        bend_90_count=bend_90_cnt,
        bend_acute_count=bend_acute_cnt,
        clearance_3w_pct=clearance_3w_pct,
        nominal_width_pct=nominal_width_pct,
        em_metrics=em_metrics,
    )

    return RoutingQualityMetrics(
        drc_ran=drc.drc_ran,
        drc_clean=drc.drc_clean,
        drc_errors=drc.drc_errors,
        drc_unconnected=drc.drc_unconnected,
        drc_warnings=drc.drc_warnings,
        drc_as_saved_errors=drc.drc_as_saved_errors,
        drc_as_saved_unconnected=drc.drc_as_saved_unconnected,
        drc_refilled_errors=drc.drc_refilled_errors,
        hs_nets_expected=hs_nets_expected,
        hs_nets_routed=hs_nets_routed,
        paths_expected=paths_expected,
        paths_found=paths_found,
        connectivity_complete=connectivity_complete,
        g6_parity_max_delta_mm=round(g6_max_delta, 4),
        g6_parity_pass=g6_pass,
        same_net_min_clearance_mm=same_net_min_clr,
        stub_count=total_stub_count,
        total_stub_length_mm=round(total_stub_len, 4),
        max_stub_length_mm=round(max_stub_len, 4),
        sk1_worst_diff_pair_ps=sk1_worst_ps,
        sk1_rms_diff_pair_ps=sk1_rms_ps,
        sk1_pass_count=sk1_pass_cnt,
        sk1_total_pairs=sk1_total,
        sk1_pass=sk1_pass,
        sk2_worst_byte_dq_dqs_ps=sk2_worst_ps,
        sk2_rms_byte_dq_dqs_ps=sk2_rms_ps,
        sk2_pass_count=sk2_pass_cnt,
        sk2_total_signals=sk2_total,
        sk2_pass=sk2_pass,
        sk3_worst_dqs_ck_ps=sk3_worst_ps,
        sk3_write_leveling_pass=wl_ug933_strict_pass,
        sk4_worst_acc_ck_ps=sk4_worst_ps,
        sk4_rms_acc_ck_ps=sk4_rms_ps,
        sk4_pass_count=sk4_pass_cnt,
        sk4_total_paths=sk4_total,
        sk4_pass=sk4_pass,
        sk9_min_diff_coupled_pct=sk9_min_pct,
        sk9_mean_diff_coupled_pct=sk9_mean_pct,
        sk9_pass=sk9_pass,
        total_hs_vias=total_hs_vias,
        max_vias_per_net=max_vias_per_net,
        mean_vias_per_net=mean_vias_per_net,
        layer_transitions_total=total_layer_transitions,
        return_path_coverage_pct=return_path_pct,
        inner_plane_hs_mm=round(inner_plane_mm, 4),
        inner_plane_hs_segs=inner_plane_segs,
        bend_obtuse_pct=bend_obtuse_pct,
        bend_90_count=bend_90_cnt,
        bend_acute_count=bend_acute_cnt,
        clearance_3w_pct=round(clearance_3w_pct, 2),
        nominal_width_pct=nominal_width_pct,
        routing_quality_score_100=quality_score,
        pareto_optimal=False,
        # Uncontrolled-via length + authoritative memory specification fields
        via_controlled_length_assumed=bool(abs(via_delay_ps) > 1e-9),
        sk1_worst_diff_pair_mm=sk1_worst_mm,
        sk1_rms_diff_pair_mm=sk1_rms_mm,
        sk1_worst_via_diff=sk1_worst_via_diff,
        sk1_via_symmetric_count=sk1_sym_cnt,
        sk1_max_pair_vias=sk1_max_vias,
        sk1_mem_spec_pass=sk1_mem_spec_pass,
        sk2_worst_byte_dq_dqs_mm=sk2_worst_mm,
        sk2_rms_byte_dq_dqs_mm=sk2_rms_mm,
        sk2_worst_via_diff=sk2_worst_via_diff,
        sk2_via_parity_count=sk2_via_parity_cnt,
        sk2_max_byte_vias=sk2_max_byte_vias,
        sk2_pass_ug586_0p83mm_count=sk2_ug586_cnt,
        sk2_pass_ug933_1p65mm_count=sk2_ug933_cnt,
        sk2_pass_jedec_4p13mm_count=sk2_jedec_cnt,
        sk2_mem_spec_pass=sk2_mem_spec_pass,
        wl_min_ck_minus_dqs_mm=wl_min_mm,
        wl_max_ck_minus_dqs_mm=wl_max_mm,
        wl_worst_via_diff=wl_worst_via_diff,
        wl_ug933_strict_pass=wl_ug933_strict_pass,
        wl_mig_capture_pass=wl_mig_capture_pass,
        acc_ck_worst_mm=acc_ck_worst_mm,
        acc_ck_rms_mm=acc_ck_rms_mm,
        acc_ck_worst_via_diff=acc_ck_worst_via_diff,
        acc_ck_via_parity_count=acc_ck_via_parity_cnt,
        acc_ck_max_path_vias=acc_ck_max_path_vias,
        acc_ck_pass_ug933_1p65mm_count=acc_ck_ug933_cnt,
        acc_ck_pass_25ps_4p13mm_count=acc_ck_25ps_cnt,
        acc_ck_pass_jedec_20mm_count=acc_ck_jedec_cnt,
        acc_ck_mem_spec_pass=acc_ck_mem_spec_pass,
        max_dq_trace_length_mm=round(max_dq_trace_mm, 4),
        max_acc_ck_trace_length_mm=round(max_acc_ck_trace_mm, 4),
        byte_via_cap_2_pass=byte_via_cap_2_pass,
        acc_ck_via_cap_4_pass=acc_ck_via_cap_4_pass,
        meets_ug933_ug586_strict_spec=meets_ug933_ug586_strict_spec,
        meets_jedec_ddr3l_1066_window=meets_jedec_ddr3l_1066_window,
        memory_spec_summary=memory_spec_summary,
    )


def _dominates(
    vec_a: Sequence[float],
    vec_b: Sequence[float],
    *,
    eps: float = 1e-9,
) -> bool:
    """Return True iff normalized minimization vector `vec_a` strictly dominates `vec_b`."""
    all_le = True
    any_lt = False
    for a, b in zip(vec_a, vec_b):
        if a > b + eps:
            all_le = False
            break
        if a < b - eps:
            any_lt = True
    return all_le and any_lt


def compute_pareto_frontier(
    results: Sequence[BoardEvaluationResult],
    objectives: Optional[Sequence[Tuple[str, ObjectiveDirection]]] = None,
) -> List[BoardEvaluationResult]:
    """Perform multi-objective non-dominated sorting (Pareto ranking) across boards."""
    if not results:
        return []
    objs = list(objectives) if objectives is not None else list(DEFAULT_PARETO_OBJECTIVES)
    if not objs:
        return [
            replace(
                r,
                pareto_optimal=True,
                pareto_rank=1,
                routing_quality=replace(r.routing_quality, pareto_optimal=True),
            )
            for r in results
        ]

    vectors: List[Tuple[float, ...]] = []
    for r in results:
        vals: List[float] = []
        for key, direction in objs:
            raw = float(r.get_objective_value(key))
            vals.append(-raw if direction == "max" else raw)
        vectors.append(tuple(vals))

    n = len(results)
    remaining = set(range(n))
    ranks: Dict[int, int] = {}
    current_rank = 1

    while remaining:
        front: List[int] = []
        rem_list = sorted(remaining)
        for i in rem_list:
            dominated = False
            for j in rem_list:
                if i == j:
                    continue
                if _dominates(vectors[j], vectors[i]):
                    dominated = True
                    break
            if not dominated:
                front.append(i)
        for i in front:
            ranks[i] = current_rank
            remaining.remove(i)
        current_rank += 1

    updated: List[BoardEvaluationResult] = []
    for idx, r in enumerate(results):
        rk = ranks[idx]
        is_opt = rk == 1
        updated.append(
            replace(
                r,
                pareto_optimal=is_opt,
                pareto_rank=rk,
                routing_quality=replace(r.routing_quality, pareto_optimal=is_opt),
            )
        )
    return updated


__all__ = [
    "DEFAULT_DRC_CACHE_DIR",
    "CachedDRCResult",
    "run_cached_kicad_drc",
    "compute_routing_quality_score_100",
    "evaluate_routing_quality",
    "compute_pareto_frontier",
]
