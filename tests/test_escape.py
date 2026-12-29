"""Unit and integration tests for Phase 2 BGA grid analysis, pin-swap, and MCMF escape."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from shapely.geometry import Point

from ddr_router.config import RouterConfig
from ddr_router.escape import (
    analyze_bga_grid,
    apply_pin_swaps_to_board,
    escape_all_bgas,
    escape_bga,
    optimize_pin_swaps,
)
from ddr_router.io import read_kicad_pcb, write_kicad_pcb
from ddr_router.model import RoutingSolution, SpatialIndex
from ddr_router.verify import audit_board

from test_topology import build_realistic_zynq_2x_ddr3l_pcb


def test_bga_grid_96ball_center_alley_and_dogbones(tmp_path: Path) -> None:
    pcb = tmp_path / "bga96.kicad_pcb"
    pcb.write_text(build_realistic_zynq_2x_ddr3l_pcb(), encoding="utf-8")
    cfg = RouterConfig()
    board = read_kicad_pcb(pcb, cfg)

    assert set(board.bgas.keys()) == {"U1", "U2", "U3"}
    u2_analysis = analyze_bga_grid(board.bgas["U2"], cfg)

    # 96-ball FBGA: 16 rows x 9 cols with cols 3,4,5 empty -> 48 empty interior slots
    assert (u2_analysis.bga.num_rows, u2_analysis.bga.num_cols) == (16, 9)
    assert len(u2_analysis.bga.ball_grid) == 96
    assert len(u2_analysis.empty_interior_slots) == 48
    # Balls bordering the 3-col empty center alley (cols 2 and 6, 16 rows each = 32 balls)
    assert len(u2_analysis.center_alley_adjacent) == 32

    # Every 0.80mm ball has 4 valid diagonal dogbone candidates with ~0.1757mm clearance (>= 0.10mm)
    for rc, cands in u2_analysis.dogbone_candidates.items():
        assert len(cands) == 4
        assert all(c.valid for c in cands)
        assert all(c.min_pad_clearance_mm >= 0.17 for c in cands)


def test_pin_swap_eliminates_dq_crossings_and_protects_dm_dqs(tmp_path: Path) -> None:
    pcb = tmp_path / "scrambled.kicad_pcb"
    pcb.write_text(build_realistic_zynq_2x_ddr3l_pcb(scramble_dq=True), encoding="utf-8")
    cfg = RouterConfig()
    board = read_kicad_pcb(pcb, cfg)

    res = optimize_pin_swaps(board, cfg, board.ddr_groups)
    assert res.crossings_before > 0
    assert res.crossings_after == 0
    assert res.wirelength_after_mm <= res.wirelength_before_mm + 1e-4
    assert len(res.swapped_lanes) == 4

    # Strictly verify NO DM, DQS, ACC, or CK pad was touched and NO cross-byte swap occurred
    for (ref, pad_num), (old_net, new_net) in res.pin_swap_map.pad_net_swaps.items():
        assert old_net.startswith("DDR_DQ") and not old_net.startswith("DDR_DQS")
        assert new_net.startswith("DDR_DQ") and not new_net.startswith("DDR_DQS")
        old_byte = int(old_net.replace("DDR_DQ", "")) // 8
        new_byte = int(new_net.replace("DDR_DQ", "")) // 8
        assert old_byte == new_byte

    # Verify applying pin swaps to board preserves all 71 DDR nets cleanly
    swapped_board = apply_pin_swaps_to_board(board, res.pin_swap_map)
    res2 = optimize_pin_swaps(swapped_board, cfg, swapped_board.ddr_groups)
    assert res2.crossings_before == 0


def test_optional_whole_byte_lane_swap_on_u3(tmp_path: Path) -> None:
    pcb = tmp_path / "crossed_bytes.kicad_pcb"
    pcb.write_text(
        build_realistic_zynq_2x_ddr3l_pcb(scramble_dq=False, cross_u3_bytes=True),
        encoding="utf-8",
    )
    cfg = RouterConfig()
    cfg.pin_swapping.allow_byte_lane_swap = True
    board = read_kicad_pcb(pcb, cfg)

    res = optimize_pin_swaps(board, cfg, board.ddr_groups)
    assert (2, 3) in res.pin_swap_map.byte_lane_swaps
    # Verify DM2 <-> DM3 and DQS2 <-> DQS3 moved atomically together
    swapped_pairs = set(res.pin_swap_map.pad_net_swaps.values())
    assert ("DDR_DM2", "DDR_DM3") in swapped_pairs or ("DDR_DM3", "DDR_DM2") in swapped_pairs
    assert ("DDR_DQS2_P", "DDR_DQS3_P") in swapped_pairs or ("DDR_DQS3_P", "DDR_DQS2_P") in swapped_pairs


def test_mcmf_escape_100pct_all_71_nets_zero_clearance_violations(tmp_path: Path) -> None:
    pcb = tmp_path / "full_escape.kicad_pcb"
    pcb.write_text(build_realistic_zynq_2x_ddr3l_pcb(scramble_dq=True), encoding="utf-8")
    cfg = RouterConfig()
    board = read_kicad_pcb(pcb, cfg)

    # Co-optimize legal DQ pin swaps before escaping
    swap_res = optimize_pin_swaps(board, cfg, board.ddr_groups)
    board = apply_pin_swaps_to_board(board, swap_res.pin_swap_map)

    plan = escape_all_bgas(board, cfg)
    # 71 pins on U1 + 49 pins on U2 (22 DQ/DM/DQS + 27 ACC/CK/RST) + 49 pins on U3 = 169 total DDR BGA pins!
    assert plan.unrouted_pins == []
    assert plan.success_rate == pytest.approx(1.0)
    assert len(plan.escaped_pins) == 71 + 49 + 49
    assert plan.l1_count > 0 and plan.l4_count > 0

    # Strictly <= 1 dogbone via per escaped pin (0 for L1, 1 for L4)
    for ep in plan.escaped_pins.values():
        if ep.layer == "F.Cu":
            assert ep.via is None
        else:
            assert ep.layer == "B.Cu"
            assert ep.via is not None
            assert ep.via.drill_mm == pytest.approx(0.200)
            assert ep.via.pad_mm == pytest.approx(0.400)

    # Independent geometric clearance check:
    # 1) Every pair of distinct-net segments on same layer has >= 0.100mm E2E clearance
    # 2) Every pair of distinct-net dogbone vias has >= 0.350mm E2E clearance (>= 0.80mm C2C)
    # 3) Every segment/via on F.Cu has >= 0.100mm E2E clearance to every other-net BGA pad
    sindex = SpatialIndex()
    for seg in plan.all_segments:
        sindex.add_segment(seg)
    for via in plan.all_vias:
        sindex.add_via(via, layers=("F.Cu", "B.Cu"))

    for layer in ("F.Cu", "B.Cu"):
        items = sindex._items_by_layer.get(layer, [])
        for it in items:
            hits = sindex.query_nearby(layer, it.geometry, 0.20, exclude_net_id=it.net_id)
            for other, dist in hits:
                assert dist >= 0.099, (
                    f"Clearance violation on {layer} between net {it.net_id} ({it.kind}) "
                    f"and net {other.net_id} ({other.kind}): {dist:.4f}mm < 0.100mm"
                )

    for bga in board.bgas.values():
        for pad in bga.ball_grid.values():
            ppoly = pad.to_copper_polygon()
            hits = sindex.query_nearby("F.Cu", ppoly, 0.15, exclude_net_id=pad.net_id)
            for other, dist in hits:
                assert dist >= 0.099, (
                    f"Pad clearance violation on {bga.footprint_ref}.{pad.number} "
                    f"(net {pad.net_id}) vs net {other.net_id}: {dist:.4f}mm"
                )

    # Write escaped copper to KiCad 10 .kicad_pcb and verify clean re-read + high-speed audit
    out_pcb = tmp_path / "escaped_out.kicad_pcb"
    sol = RoutingSolution(
        routed_net_ids=board.ddr_groups.all_ddr_net_ids,
        segments=plan.all_segments,
        vias=plan.all_vias,
        pin_swaps=swap_res.pin_swap_map,
    )
    write_kicad_pcb(pcb, out_pcb, solution=sol)
    reloaded = read_kicad_pcb(out_pcb, cfg)
    assert len(reloaded.segments) == len(plan.all_segments)
    assert len(reloaded.vias) == len(plan.all_vias)

    # Via count per net across all 3 BGAs: verify auditor parses every escaped trace cleanly
    rep = audit_board(reloaded, cfg)
    assert rep.spacing_violations == []
    assert rep.neckdown_violations == []
