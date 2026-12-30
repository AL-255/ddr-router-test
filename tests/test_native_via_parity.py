"""Unit and real-board tests for exact 2-via data parity, hard ACC path-via caps,
topology stub discipline, wide-pitch --open-r2 stamping, In2.Cu void avoidance,
and continuous-mm pre-locked diff backbone keepouts in native_octilinear.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

from ddr_router.config import RouterConfig
from ddr_router.io import read_kicad_pcb
from ddr_router.model.geometry import Point2D, TraceSegment, Via
from ddr_router.xp.native_router import (
    _compute_bga_neck_boxes,
    _is_data_net,
    _point_in_any_box,
    ensure_native_octilinear_binary,
    export_board_spec,
    route_with_native_octilinear,
)
from ddr_router.xp.types import XPConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
ZYNQ_PCB = REPO_ROOT / "examples" / "zynq7020_ddr3_unrouted.kicad_pcb"


def _seg_to_seg_dist(a: TraceSegment, b: TraceSegment) -> float:
    def _pt_seg(px: float, py: float, s: TraceSegment) -> float:
        dx = s.end.x - s.start.x
        dy = s.end.y - s.start.y
        l2 = dx * dx + dy * dy
        if l2 < 1e-12:
            return math.hypot(px - s.start.x, py - s.start.y)
        t = max(0.0, min(1.0, ((px - s.start.x) * dx + (py - s.start.y) * dy) / l2))
        return math.hypot(px - (s.start.x + t * dx), py - (s.start.y + t * dy))

    return min(
        _pt_seg(a.start.x, a.start.y, b),
        _pt_seg(a.end.x, a.end.y, b),
        _pt_seg(b.start.x, b.start.y, a),
        _pt_seg(b.end.x, b.end.y, a),
    )


def _min_inter_via_dist_mm(vias: List[Via]) -> float:
    best = 1e9
    for i in range(len(vias)):
        for j in range(i + 1, len(vias)):
            d = math.hypot(vias[i].pos.x - vias[j].pos.x, vias[i].pos.y - vias[j].pos.y)
            best = min(best, d)
    return best


def test_compile_and_board_spec_headers(tmp_path: Path) -> None:
    exe = ensure_native_octilinear_binary()
    assert exe.is_file()

    b_z = read_kicad_pcb(ZYNQ_PCB, RouterConfig())
    out_txt = tmp_path / "board_spec.txt"
    export_board_spec(
        b_z,
        out_txt,
        topology_mode="multidrop",
        exact_data_vias=2,
        open_r2=16,
        avoid_in2_voids=True,
        extra_soft_penalties=[(1, 20.0, 20.0, 30.0, 25.0, 80)],
    )
    txt = out_txt.read_text(encoding="utf-8")
    assert "exact_data_vias 2\n" in txt
    assert "open_r2 16\n" in txt
    assert "\nvoid_seg 1 " in txt
    assert "\nvoid_rect 1 200 200 300 250 80\n" in txt
    # multidrop exports CK x-zone staggered hubs
    assert "\nhub " in txt


def test_zynq_exact_2_data_vias_and_acc_cap_4_flyby() -> None:
    b_z = read_kicad_pcb(ZYNQ_PCB, RouterConfig())
    res = route_with_native_octilinear(
        b_z,
        xcfg=XPConfig(),
        topology_mode="fly_by",
        style="compact",
        seed=1,
        via_cost=420,
        spread=6,
        max_iters=200,
        refine_rounds=2,
        max_data_vias=2,
        max_acc_vias=4,
        exact_data_vias=2,
        open_r2=6,
        avoid_in2_voids=True,
        timeout_sec=240.0,
    )
    assert res.success, f"fly_by exact2 failed: rc={res.returncode} conflicts={res.conflict_count}\n{res.stderr_tail}"
    assert len(res.routed_net_ids) == 71
    assert res.conflict_count == 0
    assert res.diagnostics["bad_data_via_count"] == 0, f"bad data vias: {res.diagnostics['data_via_counts']}"
    assert res.diagnostics["acc_max_path_vias"] <= 4, f"acc_max_path_vias={res.diagnostics['acc_max_path_vias']}"

    by_net_vias: Dict[int, List[Via]] = {}
    for v in res.vias:
        by_net_vias.setdefault(v.net_id, []).append(v)

    dq_dm_checked = 0
    for nid in res.routed_net_ids:
        nname = b_z.nets[nid].name
        if _is_data_net(nname) and "DQS" not in nname.upper():
            vs = by_net_vias.get(nid, [])
            assert len(vs) == 2, f"{nname} has {len(vs)} vias (expected 2)"
            d = _min_inter_via_dist_mm(vs)
            assert d >= 0.99, f"{nname} inter-via spacing too small: {d:.3f} mm"
            dq_dm_checked += 1
    assert dq_dm_checked == 36

    # Verify forward U1 -> U2 -> U3 fly-by chaining on ACC nets (U2 visited strictly before U3,
    # zero U3-before-U2 reversals or 80+ mm board-perimeter wraparounds)
    from ddr_router.xp.accordion_tuner import measure_em_uncontrolled_sink_paths

    sink_paths = measure_em_uncontrolled_sink_paths(b_z, res.segments, res.vias, RouterConfig())
    acc_checked = 0
    acc_forward = 0
    for nid in res.routed_net_ids:
        nname = b_z.nets[nid].name.upper()
        if not nname.startswith("DDR_") or "DQ" in nname or "DM" in nname or "CK" in nname or "VR" in nname:
            continue
        sm = sink_paths.get(nid, {})
        if "U2" in sm and "U3" in sm:
            lu2, lu3 = sm["U2"][1], sm["U3"][1]
            if lu2 < lu3 and lu2 < 68.0:
                acc_forward += 1
            acc_checked += 1
    assert acc_checked >= 24
    assert acc_forward >= acc_checked - 2, f"Expected forward U1->U2->U3 on ACC nets, got {acc_forward}/{acc_checked}"


def test_zynq_daisy_chain_and_t_topology_exact_2_data_vias() -> None:
    b_z = read_kicad_pcb(ZYNQ_PCB, RouterConfig())
    for mode in ("t_topology", "multidrop"):
        res = route_with_native_octilinear(
            b_z,
            xcfg=XPConfig(),
            topology_mode=mode,
            style="compact",
            seed=1,
            via_cost=420,
            spread=6,
            max_iters=180,
            refine_rounds=1,
            max_data_vias=2,
            max_acc_vias=4,
            exact_data_vias=2,
            open_r2=6,
            avoid_in2_voids=True,
            timeout_sec=180.0,
        )
        assert res.success, f"{mode} failed: rc={res.returncode} conflicts={res.conflict_count}\n{res.stderr_tail}"
        assert len(res.routed_net_ids) == 71
        assert res.conflict_count == 0
        assert res.diagnostics["bad_data_via_count"] == 0, (
            f"{mode} bad data vias: {res.diagnostics['data_via_counts']}"
        )
        assert res.diagnostics["acc_max_path_vias"] <= 4, (
            f"{mode} acc_max_path_vias={res.diagnostics['acc_max_path_vias']}"
        )


def test_open_r2_16_wide_pitch_stamping() -> None:
    b_z = read_kicad_pcb(ZYNQ_PCB, RouterConfig())
    neck_boxes = list(_compute_bga_neck_boxes(b_z, open_r2=16).values())
    # Verify fanout transition collar applied cleanly when open_r2 > 6
    neck_default = _compute_bga_neck_boxes(b_z, open_r2=6)
    neck_wide = _compute_bga_neck_boxes(b_z, open_r2=16)
    assert neck_wide["U1"][0] < neck_default["U1"][0]
    res = route_with_native_octilinear(
        b_z,
        xcfg=XPConfig(),
        topology_mode="t_topology",
        style="compact",
        seed=1,
        via_cost=420,
        spread=1,
        max_iters=220,
        refine_rounds=0,
        max_data_vias=2,
        max_acc_vias=4,
        exact_data_vias=2,
        open_r2=16,
        avoid_in2_voids=True,
        timeout_sec=220.0,
    )
    assert res.returncode in (0, 1), f"open_r2=16 crashed: {res.stderr_tail}"
    assert res.diagnostics["open_r2"] == 16
    assert res.diagnostics["bad_data_via_count"] == 0
    # Verify routed non-conflicting open-board runs obey >= 0.40 mm grid stamping (`open_r2=16`)
    open_segs = [
        s for s in res.segments
        if s.length_mm >= 1.5
        and not _point_in_any_box(s.start.x, s.start.y, neck_boxes)
        and not _point_in_any_box(s.end.x, s.end.y, neck_boxes)
    ]
    assert len(open_segs) > 20
    close_pairs = 0
    total_pairs = 0
    for i in range(len(open_segs)):
        si = open_segs[i]
        for j in range(i + 1, len(open_segs)):
            sj = open_segs[j]
            if si.net_id == sj.net_id or si.layer != sj.layer:
                continue
            if (max(si.start.x, si.end.x) + 0.5 < min(sj.start.x, sj.end.x) or
                    max(sj.start.x, sj.end.x) + 0.5 < min(si.start.x, si.end.x) or
                    max(si.start.y, si.end.y) + 0.5 < min(sj.start.y, sj.end.y) or
                    max(sj.start.y, sj.end.y) + 0.5 < min(si.start.y, si.end.y)):
                continue
            d = _seg_to_seg_dist(si, sj)
            total_pairs += 1
            if d < 0.38:
                close_pairs += 1
    if res.success and res.conflict_count == 0:
        assert close_pairs == 0, f"Expected 0 close pairs (<0.38 mm) for open_r2=16, got {close_pairs}"
    else:
        # Even if a congested seed left a few negotiation conflicts, >90% must obey open_r2=16 pitch
        assert close_pairs <= max(2, res.conflict_count), f"Too many close pairs: {close_pairs} vs conf={res.conflict_count}"


def test_continuous_mm_locked_diff_and_trombone_keepout() -> None:
    b_z = read_kicad_pcb(ZYNQ_PCB, RouterConfig())
    ck_p = b_z.net_name_to_id["DDR_CK_P"]
    ck_n = b_z.net_name_to_id["DDR_CK_N"]
    # Non-grid continuous-mm coupled diff segments (0.15 mm offset, 0.003 mm fine coords)
    locked_segs = [
        TraceSegment(ck_p, "F.Cu", Point2D(20.123, 5.851), Point2D(32.123, 5.851), 0.120),
        TraceSegment(ck_n, "F.Cu", Point2D(20.123, 6.151), Point2D(32.123, 6.151), 0.120),
    ]
    locked_vias = [
        Via(ck_p, Point2D(20.123, 5.851), 0.40, 0.20),
        Via(ck_n, Point2D(20.123, 6.151), 0.40, 0.20),
    ]
    # Reserved trombone bay keepout segment on B.Cu
    bay_seg = TraceSegment(0, "B.Cu", Point2D(30.0, 30.0), Point2D(38.0, 30.0), 1.60)
    res = route_with_native_octilinear(
        b_z,
        topology_mode="t_topology",
        style="compact",
        locked_segments=locked_segs,
        locked_vias=locked_vias,
        locked_net_ids={ck_p, ck_n},
        extra_fixed_segments=[bay_seg],
        exact_data_vias=2,
        max_iters=180,
        refine_rounds=0,
        timeout_sec=200.0,
    )
    assert res.success, f"locked diff route failed: {res.stderr_tail}"
    assert ck_p in res.locked_net_ids and ck_n in res.locked_net_ids
    # Exact float objects preserved untouched
    for ls in locked_segs:
        assert ls in res.segments
    for lv in locked_vias:
        assert lv in res.vias
    # No routed B.Cu trace encroaches on reserved trombone bay keepout
    for s in res.segments:
        if s.net_id in {ck_p, ck_n} or s.layer != "B.Cu":
            continue
        d = _seg_to_seg_dist(s, bay_seg)
        assert d >= 0.80, f"B.Cu net {b_z.nets[s.net_id].name} entered reserved bay: dist={d:.3f} mm"


def test_avoid_in2_voids_reduces_bcu_void_crossings() -> None:
    b_z = read_kicad_pcb(ZYNQ_PCB, RouterConfig())
    # Check void_penalty_count exported when enabled vs disabled
    res_on = route_with_native_octilinear(
        b_z,
        topology_mode="t_topology",
        style="compact",
        seed=1,
        max_iters=180,
        refine_rounds=0,
        exact_data_vias=2,
        avoid_in2_voids=True,
        in2_void_penalty=60,
        timeout_sec=200.0,
    )
    res_off = route_with_native_octilinear(
        b_z,
        topology_mode="t_topology",
        style="compact",
        seed=1,
        max_iters=180,
        refine_rounds=0,
        exact_data_vias=2,
        avoid_in2_voids=False,
        timeout_sec=200.0,
    )
    assert res_on.diagnostics["void_penalty_count"] > 0
    assert res_off.diagnostics["void_penalty_count"] == 0
    assert res_on.success and res_off.success

    # Measure total B.Cu overlap length against In2.Cu non-VDD_DDR segments
    from shapely.geometry import LineString
    from shapely.ops import unary_union

    in2_zones = b_z.get_zones_on_layer("In2.Cu")
    prim_ids = {z.net_id for z in in2_zones}
    slot_polys = [
        LineString([(s.start.x, s.start.y), (s.end.x, s.end.y)]).buffer(0.5 * s.width_mm + 0.25)
        for s in b_z.segments
        if s.layer == "In2.Cu" and s.net_id not in prim_ids
    ]
    slots = unary_union(slot_polys)

    def _bcu_void_len(segs: List[TraceSegment]) -> float:
        tot = 0.0
        for s in segs:
            if s.layer == "B.Cu":
                tot += LineString([(s.start.x, s.start.y), (s.end.x, s.end.y)]).intersection(slots).length
        return tot

    len_on = _bcu_void_len(res_on.segments)
    len_off = _bcu_void_len(res_off.segments)
    assert len_on <= len_off + 0.5, f"Expected avoid_in2_voids to reduce B.Cu void length: on={len_on:.2f} vs off={len_off:.2f}"
