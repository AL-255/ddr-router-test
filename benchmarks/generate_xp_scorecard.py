"""Generate honest XP vs Baseline DDR3L benchmark scorecard (Markdown + JSON).

Evaluates KiCad 10 PCBs across all critical SI, DFM, and XP quality metrics:
  - True copper-graph lengths & flight-times (F.Cu/B.Cu vs In1.Cu/In2.Cu + via barrel delay)
  - Anti-self-short check: |sum_L - graph_L| < 0.05 mm on point-to-point byte-lane nets
  - SK-1..SK-9 pass/fail status and exact worst-case margins (ps / mm)
  - Native KiCad 10 DRC (`errors`, `unconnected`, `warnings`)
  - Bend-angle purity (`0` 90°/acute corners, `%` obtuse >= 134°)
  - Via discipline (`total`, `max/net`, `mean/net`, `byte <= 2`, `measles >= 6`)
  - Diff-pair coupling `%` (`CK` + `DQS0..3` at nominal W_diff/Gap_diff + via parity)
  - Controlled-impedance open-board nominal width `%` (`50Ω` SE / `100Ω` diff)
  - `3W/4W/5W` spacing compliance `%`

Default inputs:
  - ``baseline/zynq7020_ddr3_baseline.kicad_pcb``
  - ``examples/zynq7020_ddr3_routed_*.kicad_pcb``

Default outputs:
  - ``benchmarks/benchmark_scorecard.md``
  - ``benchmarks/benchmark_scorecard.json``
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ddr_router.config import build_preset_config
from ddr_router.io.kicad_reader import read_kicad_pcb
from ddr_router.length_tune.delay_model import DelayModel
from ddr_router.model.geometry import Point2D, SpatialIndex, TraceSegment
from ddr_router.verify.hs_auditor import audit_kicad_pcb
from ddr_router.verify.kicad_drc import run_kicad_drc


@dataclass(frozen=True)
class SkewRuleSummary:
    rule_id: str
    passed: bool
    worst_measured_ps: float
    limit_ps: float
    worst_measured_mm: float
    checks_count: int
    failed_count: int


@dataclass(frozen=True)
class DiffPairMetric:
    name: str
    vias_p: int
    vias_n: int
    via_parity_ok: bool
    open_len_mm: float
    coupled_pct: float
    width_ok_pct: float


@dataclass
class BoardScorecardRow:
    label: str
    pcb_path: str
    tier: str
    profile: str
    dram_count: int
    topology: str
    stackup: str
    is_automated: bool
    ddr_net_count: int
    outer_layer_length_mm: float
    inner_plane_seg_count: int
    inner_plane_length_mm: float
    max_abs_sum_minus_graph_mm: float
    worst_sum_minus_graph_net: str
    anti_self_short_ok: bool
    drc_errors: int
    drc_unconnected: int
    drc_warnings: int
    kicad_version: str
    total_bends: int
    right_90_bends: int
    acute_bends: int
    obtuse_pct: float
    total_ddr_vias: int
    max_vias_per_net: int
    mean_vias_per_net: float
    byte_lanes_le2: int
    byte_lanes_total: int
    measles_nets_ge6: int
    diff_coupled_avg_pct: float
    diff_via_parity_ok: bool
    nominal_width_pct: float
    spacing_3w_pct: float
    spacing_violations_count: int
    sk_all_passed: bool
    sk_summary: Dict[str, SkewRuleSummary] = field(default_factory=dict)
    diff_pairs: List[DiffPairMetric] = field(default_factory=list)
    failed_sk_details: List[str] = field(default_factory=list)


def _infer_meta_from_path(pcb_path: Path) -> Tuple[str, str, str, bool]:
    stem = pcb_path.stem.lower()
    if "baseline" in stem:
        return ("baseline", "fly_by", "JLC04161H-3313", False)
    stackup = "JLC04161H-7628" if "7628" in stem else "JLC04161H-3313"
    if "t_topology" in stem or "ttopo" in stem:
        topo = "t_topology"
    elif "daisy" in stem:
        topo = "daisy_chain"
    elif "star" in stem:
        topo = "star"
    elif "multidrop" in stem:
        topo = "multidrop"
    else:
        topo = "fly_by"
    label = (
        stem.replace("kintex7_7k325t_4x_ddr3_xp_", "k7_")
        .replace("kintex7_7k325t_4x_ddr3_routed_", "k7_")
        .replace("zynq7020_ddr3_xp_", "xp_")
        .replace("zynq7020_ddr3_routed_", "")
        .replace("zynq7020_ddr3_", "")
        .replace("zynq7020_", "compact_")
        .replace("_routed_", "_")
    )
    return (label, topo, stackup, True)


def _infer_tier_from_path(pcb_path: Path) -> str:
    s = str(pcb_path).replace("\\", "/").lower()
    if "baseline_codex/" in s:
        return "baseline_codex"
    if "/legacy_v1/" in s or "_orig" in pcb_path.stem.lower():
        return "legacy_v1_matched" if "_matched" in pcb_path.stem.lower() else "legacy_v1_orig"
    if "baseline" in pcb_path.stem.lower():
        return "baseline"
    if "kintex7" in pcb_path.stem.lower() or "7k325t" in pcb_path.stem.lower():
        return "kintex7_xp"
    if "/compact_zynq7020/" in s:
        return "xp_compact"
    return "zynq7020_xp"


def _pt_key(pt: Point2D, snap: float = 0.005) -> Tuple[int, int]:
    return (int(round(pt.x / snap)), int(round(pt.y / snap)))


def _compute_bend_metrics(board, ddr_ids) -> Tuple[int, int, int, float]:
    """Count degree-2 non-pin vertices on F.Cu/B.Cu DDR traces matching G1 gate."""
    pin_keys: Dict[Tuple[int, str], set] = defaultdict(set)
    for v in board.vias:
        if v.net_id in ddr_ids:
            for lyr in ("F.Cu", "B.Cu"):
                pin_keys[(v.net_id, lyr)].add(_pt_key(v.pos))
    for fp in board.footprints.values():
        for p in fp.pads:
            if p.net_id in ddr_ids:
                for lyr in ("F.Cu", "B.Cu"):
                    if lyr in p.layers or "*.Cu" in p.layers:
                        pin_keys[(p.net_id, lyr)].add(_pt_key(p.pos))

    adj: Dict[Tuple[int, str], Dict[Tuple[int, int], List[Tuple[float, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for seg in board.segments:
        if seg.net_id not in ddr_ids or seg.layer not in ("F.Cu", "B.Cu") or seg.length_mm < 1e-4:
            continue
        dx = seg.end.x - seg.start.x
        dy = seg.end.y - seg.start.y
        k0, k1 = _pt_key(seg.start), _pt_key(seg.end)
        adj[(seg.net_id, seg.layer)][k0].append((dx, dy))
        adj[(seg.net_id, seg.layer)][k1].append((-dx, -dy))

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
            l1, l2 = math.hypot(x1, y1), math.hypot(x2, y2)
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
    return total, r90, acute, pct


def evaluate_board_scorecard(
    pcb_path: Path,
    *,
    label: Optional[str] = None,
    topology: Optional[str] = None,
    stackup: Optional[str] = None,
    is_automated: Optional[bool] = None,
    tier: Optional[str] = None,
    run_drc: bool = True,
) -> BoardScorecardRow:
    """Compute complete scorecard metrics for one KiCad 10 PCB."""
    d_label, d_topo, d_stack, d_auto = _infer_meta_from_path(pcb_path)
    lbl = label or d_label
    topo = topology or d_topo
    stk = stackup or d_stack
    auto = d_auto if is_automated is None else is_automated
    board_tier = tier or _infer_tier_from_path(pcb_path)

    cfg = build_preset_config(stk, "50_100", topo)
    board = read_kicad_pcb(pcb_path, cfg)
    ddr_ids = board.ddr_groups.all_ddr_net_ids
    board_drams = sorted(
        {bl.dram_ref for bl in board.ddr_groups.byte_lanes.values() if bl.dram_ref in board.footprints},
        key=lambda ref: (board.footprints[ref].pos.x, ref),
    )
    if board_drams and len(board_drams) > len(cfg.topology.addr_cmd_ctrl_clock.dram_order):
        cfg.topology.addr_cmd_ctrl_clock.dram_order = list(board_drams)
    dram_cnt = len(board_drams)
    profile = "kintex7_4x" if dram_cnt >= 4 else "zynq7020_2x"
    dm = DelayModel(cfg)

    # Outer vs inner-plane copper lengths
    outer_len = 0.0
    inner_segs = 0
    inner_len = 0.0
    segs_by_net: Dict[int, List[TraceSegment]] = defaultdict(list)
    vias_by_net: Dict[int, List] = defaultdict(list)
    for seg in board.segments:
        if seg.net_id not in ddr_ids:
            continue
        segs_by_net[seg.net_id].append(seg)
        if seg.layer in ("F.Cu", "B.Cu"):
            outer_len += seg.length_mm
        elif seg.layer in ("In1.Cu", "In2.Cu"):
            inner_segs += 1
            inner_len += seg.length_mm
    for v in board.vias:
        if v.net_id in ddr_ids:
            vias_by_net[v.net_id].append(v)

    # True copper-graph length vs sum_L anti-self-short check on P2P byte-lane nets
    max_diff_mm = 0.0
    worst_diff_net = ""
    for bl in board.ddr_groups.byte_lanes.values():
        p2p_ids = list(bl.dq_net_ids)
        if bl.dm_net_id is not None:
            p2p_ids.append(bl.dm_net_id)
        if bl.dqs_pair is not None:
            p2p_ids.extend([bl.dqs_pair.pos_net_id, bl.dqs_pair.neg_net_id])
        for nid in p2p_ids:
            nsegs = [s for s in segs_by_net.get(nid, ()) if s.layer in ("F.Cu", "B.Cu")]
            if not nsegs:
                continue
            sum_l = sum(s.length_mm for s in nsegs)
            ft = dm.compute_net_flight_time(board, nid, nsegs, (), vias_by_net.get(nid, ()))
            gl = ft.length_to(bl.dram_ref)
            if gl is None:
                continue
            diff = abs(sum_l - gl)
            if diff >= max_diff_mm:
                max_diff_mm = diff
                worst_diff_net = board.ddr_groups.get(nid).name

    # Bend purity
    total_bends, r90, acute, obtuse_pct = _compute_bend_metrics(board, ddr_ids)

    # Via discipline
    via_counts = {nid: len(vias_by_net.get(nid, ())) for nid in ddr_ids}
    total_vias = sum(via_counts.values())
    max_vias = max(via_counts.values(), default=0)
    mean_vias = round(total_vias / len(via_counts), 2) if via_counts else 0.0
    byte_total = 0
    byte_le2 = 0
    measles = 0
    for nid, cnt in via_counts.items():
        spec = board.ddr_groups.get(nid)
        if spec.signal_class.value in ("DDR_DQ", "DDR_DM", "DDR_DQS"):
            byte_total += 1
            if cnt <= 2:
                byte_le2 += 1
        if cnt >= 6:
            measles += 1

    # Diff-pair coupling & via parity
    nom_diff_w = cfg.diff_width("F.Cu")
    nom_diff_g = cfg.diff_gap("F.Cu")
    all_pairs = list(board.ddr_groups.clock_pairs) + [
        bl.dqs_pair for bl in board.ddr_groups.byte_lanes.values() if bl.dqs_pair is not None
    ]
    pair_metrics: List[DiffPairMetric] = []
    for dp in all_pairs:
        vp = via_counts.get(dp.pos_net_id, 0)
        vn = via_counts.get(dp.neg_net_id, 0)
        n_idx = SpatialIndex()
        for seg in segs_by_net.get(dp.neg_net_id, ()):
            if seg.layer in ("F.Cu", "B.Cu"):
                n_idx.add_segment(seg)
        open_l = 0.0
        coupled_l = 0.0
        w_ok_l = 0.0
        for seg in segs_by_net.get(dp.pos_net_id, ()):
            if seg.layer not in ("F.Cu", "B.Cu") or seg.length_mm < 1e-4:
                continue
            if board.segment_in_bga_neckdown_collar(seg):
                continue
            open_l += seg.length_mm
            if abs(seg.width_mm - nom_diff_w) <= 0.008:
                w_ok_l += seg.length_mm
            hits = n_idx.query_nearby(seg.layer, seg.to_copper_polygon(), nom_diff_g + 0.15)
            min_g = min((d for _, d in hits), default=99.0)
            if abs(min_g - nom_diff_g) <= 0.05:
                coupled_l += seg.length_mm
        c_pct = 100.0 if open_l == 0.0 else round(100.0 * coupled_l / open_l, 1)
        w_pct = 100.0 if open_l == 0.0 else round(100.0 * w_ok_l / open_l, 1)
        pair_metrics.append(
            DiffPairMetric(
                name=dp.name,
                vias_p=vp,
                vias_n=vn,
                via_parity_ok=(vp == vn),
                open_len_mm=round(open_l, 2),
                coupled_pct=c_pct,
                width_ok_pct=w_pct,
            )
        )
    diff_avg_pct = (
        round(sum(pm.coupled_pct for pm in pair_metrics) / len(pair_metrics), 1)
        if pair_metrics
        else 100.0
    )
    diff_parity_ok = all(pm.via_parity_ok for pm in pair_metrics)

    # Open-board controlled-impedance width %
    nom_se_w = cfg.se_width("F.Cu")
    open_tot = 0.0
    open_nom = 0.0
    for seg in board.segments:
        if seg.net_id not in ddr_ids or seg.layer not in ("F.Cu", "B.Cu"):
            continue
        if board.segment_in_bga_neckdown_collar(seg):
            continue
        spec = board.ddr_groups.get(seg.net_id)
        target_w = nom_diff_w if spec.signal_class.is_differential else nom_se_w
        open_tot += seg.length_mm
        if abs(seg.width_mm - target_w) <= 0.008:
            open_nom += seg.length_mm
    nom_width_pct = 100.0 if open_tot == 0.0 else round(100.0 * open_nom / open_tot, 2)

    # Independent HS auditor (3W/4W/5W + SK-1..SK-9)
    hs = audit_kicad_pcb(pcb_path, cfg)
    sk_grouped: Dict[str, List] = defaultdict(list)
    failed_details: List[str] = []
    for c in hs.skew_checks:
        sk_grouped[c.rule_id].append(c)
        if not c.passed:
            failed_details.append(f"{c.rule_id}: {c.description} ({c.measured_ps:.2f}ps vs {c.limit_ps:.1f}ps)")
    sk_summary: Dict[str, SkewRuleSummary] = {}
    for rid, clist in sorted(sk_grouped.items()):
        worst = min(clist, key=lambda x: x.measured_ps) if rid == "SK-4" else max(clist, key=lambda x: x.measured_ps)
        sk_summary[rid] = SkewRuleSummary(
            rule_id=rid,
            passed=all(x.passed for x in clist),
            worst_measured_ps=round(worst.measured_ps, 3),
            limit_ps=round(worst.limit_ps, 3),
            worst_measured_mm=round(worst.measured_mm, 4),
            checks_count=len(clist),
            failed_count=sum(1 for x in clist if not x.passed),
        )

    # KiCad 10 DRC
    drc_err = 0
    drc_unc = 0
    drc_warn = 0
    kicad_ver = "skipped"
    if run_drc:
        drc = run_kicad_drc(pcb_path, refill_zones=True, severity_all=True)
        drc_err = drc.error_count
        drc_unc = drc.unconnected_count
        drc_warn = drc.warning_count
        kicad_ver = drc.kicad_version

    return BoardScorecardRow(
        label=lbl,
        pcb_path=str(pcb_path.resolve()),
        tier=board_tier,
        profile=profile,
        dram_count=dram_cnt,
        topology=topo,
        stackup=stk,
        is_automated=auto,
        ddr_net_count=len(ddr_ids),
        outer_layer_length_mm=round(outer_len, 2),
        inner_plane_seg_count=inner_segs,
        inner_plane_length_mm=round(inner_len, 2),
        max_abs_sum_minus_graph_mm=round(max_diff_mm, 4),
        worst_sum_minus_graph_net=worst_diff_net,
        anti_self_short_ok=(max_diff_mm < 0.05),
        drc_errors=drc_err,
        drc_unconnected=drc_unc,
        drc_warnings=drc_warn,
        kicad_version=kicad_ver,
        total_bends=total_bends,
        right_90_bends=r90,
        acute_bends=acute,
        obtuse_pct=obtuse_pct,
        total_ddr_vias=total_vias,
        max_vias_per_net=max_vias,
        mean_vias_per_net=mean_vias,
        byte_lanes_le2=byte_le2,
        byte_lanes_total=byte_total,
        measles_nets_ge6=measles,
        diff_coupled_avg_pct=diff_avg_pct,
        diff_via_parity_ok=diff_parity_ok,
        nominal_width_pct=nom_width_pct,
        spacing_3w_pct=round(hs.spacing_compliance_pct, 2),
        spacing_violations_count=len(hs.spacing_violations),
        sk_all_passed=all(s.passed for s in sk_summary.values()) if sk_summary else False,
        sk_summary=sk_summary,
        diff_pairs=pair_metrics,
        failed_sk_details=failed_details,
    )


def render_scorecard_markdown(rows: Sequence[BoardScorecardRow]) -> str:
    """Render clean GitHub-flavored Markdown scorecard table grouped by benchmark tiers."""
    lines = [
        "# XP DDR3L Benchmark Scorecard (7-Tier Comparison)",
        "",
        "## Summary Matrix",
        "",
        "| Tier | Board | Profile | Topology | Stackup | KiCad 10 DRC (Err/Unc) | Bends (90°/Acute, %Obtuse) | Vias (Tot / Max / Byte<=2) | Diff Coupled % (Parity) | Nom Width % | 3W % | `|sum_L-graph_L|` | In1/In2 HS | SK-1..SK-9 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        drc_s = f"`{r.drc_errors}/{r.drc_unconnected}`" if r.kicad_version != "skipped" else "skipped"
        bend_s = f"{r.right_90_bends}/{r.acute_bends} ({r.obtuse_pct:.2f}%)"
        via_s = f"{r.total_ddr_vias} / {r.max_vias_per_net} / {r.byte_lanes_le2}/{r.byte_lanes_total}"
        diff_s = f"{r.diff_coupled_avg_pct:.1f}% ({'OK' if r.diff_via_parity_ok else 'MISMATCH'})"
        sg_s = f"{r.max_abs_sum_minus_graph_mm:.3f}mm ({'PASS' if r.anti_self_short_ok else 'FAIL'})"
        in_s = f"{r.inner_plane_seg_count} ({r.inner_plane_length_mm:.1f}mm)"
        sk_s = "PASS" if r.sk_all_passed else f"FAIL ({len(r.failed_sk_details)})"
        lines.append(
            f"| `{r.tier}` | `{r.label}` | `{r.profile}` | `{r.topology}` | `{r.stackup}` | {drc_s} | {bend_s} | {via_s} | "
            f"{diff_s} | {r.nominal_width_pct:.1f}% | {r.spacing_3w_pct:.1f}% | {sg_s} | {in_s} | {sk_s} |"
        )

    lines.extend(["", "## Skew Closure Details (`SK-1..SK-9`)", ""])
    lines.append("| Board | SK-1 (ps) | SK-2 (ps) | SK-3 (ps) | SK-4 min (ps) | SK-5 (ps) | SK-6a (ps) | SK-6b (ps) | SK-9 (mm) |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")

    def _fmt_sk(r: BoardScorecardRow, rid: str, use_mm: bool = False) -> str:
        s = r.sk_summary.get(rid)
        if s is None:
            return "—"
        val = f"{s.worst_measured_mm:.3f}" if use_mm else f"{s.worst_measured_ps:.2f}"
        tag = "PASS" if s.passed else "FAIL"
        return f"{val} ({tag})"

    for r in rows:
        lines.append(
            f"| `{r.label}` | {_fmt_sk(r, 'SK-1')} | {_fmt_sk(r, 'SK-2')} | {_fmt_sk(r, 'SK-3')} | "
            f"{_fmt_sk(r, 'SK-4')} | {_fmt_sk(r, 'SK-5')} | {_fmt_sk(r, 'SK-6a')} | {_fmt_sk(r, 'SK-6b')} | "
            f"{_fmt_sk(r, 'SK-9', use_mm=True)} |"
        )

    lines.extend(["", "## Differential Pair Coupling Details", ""])
    lines.append("| Board | Pair | Vias P/N | Parity | Open Len (mm) | Coupled % | Width OK % |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        for pm in r.diff_pairs:
            lines.append(
                f"| `{r.label}` | `{pm.name}` | {pm.vias_p}/{pm.vias_n} | "
                f"{'OK' if pm.via_parity_ok else 'FAIL'} | {pm.open_len_mm:.2f} | "
                f"{pm.coupled_pct:.1f}% | {pm.width_ok_pct:.1f}% |"
            )

    lines.append("")
    return "\n".join(lines)


def generate_scorecard(
    board_specs: Sequence[Tuple[Path, Optional[str], Optional[str], Optional[str], Optional[bool]]],
    *,
    out_md: Path,
    out_json: Path,
    run_drc: bool = True,
) -> List[BoardScorecardRow]:
    """Evaluate all ``board_specs`` and write Markdown + JSON scorecards."""
    rows = [
        evaluate_board_scorecard(
            path,
            label=lbl,
            topology=topo,
            stackup=stk,
            is_automated=auto,
            run_drc=run_drc,
        )
        for path, lbl, topo, stk, auto in board_specs
    ]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_scorecard_markdown(rows), encoding="utf-8")
    out_json.write_text(
        json.dumps({"boards": [asdict(r) for r in rows]}, indent=2),
        encoding="utf-8",
    )
    return rows


def _discover_default_boards() -> List[Tuple[Path, Optional[str], Optional[str], Optional[str], Optional[bool]]]:
    """Auto-discover all 5 benchmark tiers in canonical comparison order."""
    specs: List[Tuple[Path, Optional[str], Optional[str], Optional[str], Optional[bool]]] = []
    seen: set = set()

    def _add(p: Path, lbl: Optional[str] = None, topo: Optional[str] = None, stk: Optional[str] = None, auto: Optional[bool] = True) -> None:
        rp = p.resolve()
        if rp in seen or not rp.exists():
            return
        seen.add(rp)
        specs.append((p, lbl, topo, stk, auto))

    # Tier 1: Legacy v1 *_orig
    legacy_dir = REPO_ROOT / "examples" / "legacy_v1"
    if legacy_dir.exists():
        for p in sorted(legacy_dir.glob("zynq7020_ddr3_v1_*_orig.kicad_pcb")):
            _add(p)
        # Tier 2: Legacy v1 *_matched
        for p in sorted(legacy_dir.glob("zynq7020_ddr3_v1_*_matched.kicad_pcb")):
            _add(p)

    # Tier 3: Manual baseline
    _add(REPO_ROOT / "baseline" / "zynq7020_ddr3_baseline.kicad_pcb", "baseline", "fly_by", "JLC04161H-3313", False)

    # Tier 4 (read-only reference): baseline_codex/results/*.kicad_pcb
    codex_dir = REPO_ROOT / "baseline_codex" / "results"
    if codex_dir.exists():
        for p in sorted(codex_dir.glob("*.kicad_pcb")):
            lbl = f"codex_{p.stem}"
            topo = "multidrop" if "multidrop" in p.stem.lower() else "fly_by"
            _add(p, lbl, topo, "JLC04161H-3313", True)

    # Tier 5: Zynq-7020 2x DDR3 XP (routed_* or xp_*)
    ex_dir = REPO_ROOT / "examples"
    for pat in ("zynq7020_ddr3_xp_*.kicad_pcb", "zynq7020_ddr3_routed_*.kicad_pcb"):
        for p in sorted(ex_dir.glob(pat)):
            _add(p)

    # Tier 6: Zynq-7020 Compact XP (examples/compact_zynq7020/*_routed*.kicad_pcb)
    compact_dir = ex_dir / "compact_zynq7020"
    if compact_dir.exists():
        for p in sorted(compact_dir.glob("*_routed*.kicad_pcb")):
            _add(p)

    # Tier 7: Kintex-7 7K325T 4x inline DDR3 XP
    for pat in ("kintex7_7k325t_4x_ddr3_xp_*.kicad_pcb", "kintex7_7k325t_4x_ddr3_routed_*.kicad_pcb"):
        for p in sorted(ex_dir.glob(pat)):
            _add(p)

    return specs


def _parse_board_arg(raw: str) -> Tuple[Path, Optional[str], Optional[str], Optional[str], Optional[bool]]:
    if "=" in raw:
        lbl, rest = raw.split("=", 1)
    else:
        lbl, rest = None, raw
    parts = rest.split(":")
    # Rejoin Windows drive letter like C:\...
    if len(parts) >= 2 and len(parts[0]) == 1 and parts[1].startswith(("\\", "/")):
        path_str = f"{parts[0]}:{parts[1]}"
        extra = parts[2:]
    else:
        path_str = parts[0]
        extra = parts[1:]
    topo = extra[0] if len(extra) >= 1 and extra[0] else None
    stk = extra[1] if len(extra) >= 2 and extra[1] else None
    return (Path(path_str), lbl or None, topo, stk, None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate XP DDR3L benchmark scorecard")
    parser.add_argument("--board", action="append", default=[], help="Optional label=path[:topology[:stackup]]")
    parser.add_argument(
        "--out-md",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "benchmark_scorecard.md",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "benchmark_scorecard.json",
    )
    parser.add_argument("--skip-drc", action="store_true")
    args = parser.parse_args()

    specs = [_parse_board_arg(b) for b in args.board] if args.board else _discover_default_boards()
    if not specs:
        raise SystemExit("No boards found to score.")
    rows = generate_scorecard(
        specs,
        out_md=args.out_md,
        out_json=args.out_json,
        run_drc=not args.skip_drc,
    )
    print(f"Wrote {len(rows)} board(s) to:\n  {args.out_md.resolve()}\n  {args.out_json.resolve()}")


if __name__ == "__main__":
    main()
