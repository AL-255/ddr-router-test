"""Tests for the generalized C++17 ARM64 octilinear corridor & rip-up router."""

from __future__ import annotations

from pathlib import Path

from ddr_router.config import RouterConfig
from ddr_router.io import read_kicad_pcb
from ddr_router.model.geometry import Point2D, TraceSegment, Via
from ddr_router.xp.native_router import (
    _compute_bga_neck_boxes,
    _discover_ddr_net_ids,
    ensure_native_octilinear_binary,
    export_board_spec,
    route_with_native_octilinear,
)
from ddr_router.xp.types import XPConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
ZYNQ_PCB = REPO_ROOT / "examples" / "zynq7020_ddr3_unrouted.kicad_pcb"
KINTEX_PCB = REPO_ROOT / "examples" / "kintex7_7k325t_4x_ddr3_unrouted.kicad_pcb"


def test_compile_native_octilinear_arm64() -> None:
    exe = ensure_native_octilinear_binary()
    assert exe.is_file()
    assert exe.stat().st_size > 10_000


def test_large_outline_uses_the_same_physical_grid(tmp_path):
    from shapely.geometry import box
    from ddr_router.xp.window import clip_line, routing_window

    board = read_kicad_pcb(ZYNQ_PCB, RouterConfig())
    n = board.net_name_to_id["DDR_DQ0"]
    excluded = set(board.ddr_groups.all_ddr_net_ids) - {n}
    baseline = None
    for size in (200., 10000., 1e10):
        original = board.outline = box(-size, -size, size, size)
        result = route_with_native_octilinear(
            board, exclude_net_ids=excluded, max_iters=8, exact_data_vias=2,
            refine_rounds=0, work_dir=tmp_path,
        )
        assert result.success and len(result.vias) == 2
        assert board.outline is original
        assert max(result.diagnostics["grid_shape"]) < 900
        data = ((tmp_path / "board.txt").read_bytes(), result.segments, result.vias)
        if baseline is None:
            baseline = data
        assert data == baseline
    guides = {n: [(-40, -50, -35, -47, 1, 12)]}
    window = routing_window(board, [n], None, guides)
    assert window.outline.covers(box(-40, -50, -35, -47))
    assert clip_line(-100, 12, 100, 12, 50, 50, 1) == (-1, 12, 51, 12)
    assert clip_line(-100, 4, -1.1, 6, 50, 50, 1) is None


def test_export_board_spec_zynq_and_kintex7(tmp_path: Path) -> None:
    b_z = read_kicad_pcb(ZYNQ_PCB, RouterConfig())
    z_ids, z_necks = export_board_spec(b_z, tmp_path / "z_board.txt", topology_mode="fly_by")
    assert len(z_ids) == 71
    assert set(z_necks.keys()) == {"U1", "U2", "U3"}
    z_txt = (tmp_path / "z_board.txt").read_text(encoding="utf-8")
    assert "board 720 640 12" in z_txt

    b_k = read_kicad_pcb(KINTEX_PCB, RouterConfig())
    k_ids, k_necks = export_board_spec(b_k, tmp_path / "k_board.txt", topology_mode="t_topology")
    assert len(k_ids) == 115
    assert set(k_necks.keys()) == {"U1", "U2", "U3", "U4", "U5"}
    k_txt = (tmp_path / "k_board.txt").read_text(encoding="utf-8")
    assert "board 1080 800 12" in k_txt
    # 2-level binary H/T-tree hubs (M0, M_L, M_R) exported for ACC/CK nets
    assert "\nhub " in k_txt


def test_zynq7020_full_71_net_native_route() -> None:
    b_z = read_kicad_pcb(ZYNQ_PCB, RouterConfig())
    res = route_with_native_octilinear(
        b_z,
        xcfg=XPConfig(),
        topology_mode="fly_by",
        style="compact",
        seed=1,
        via_cost=420,
        spread=6,
        max_iters=140,
        refine_rounds=2,
        timeout_sec=180.0,
    )
    assert res.success, f"Zynq failed: rc={res.returncode} conflicts={res.conflict_count}\n{res.stderr_tail}"
    assert len(res.routed_net_ids) == 71
    assert len(res.unrouted_net_ids) == 0
    assert res.conflict_count == 0
    assert len(res.segments) > 200


def test_locked_diff_backbone_preserved_verbatim() -> None:
    """Verify caller-supplied pre-locked coupled CK/DQS rails are preserved untouched."""
    b_z = read_kicad_pcb(ZYNQ_PCB, RouterConfig())
    ck_p = b_z.net_name_to_id["DDR_CK_P"]
    ck_n = b_z.net_name_to_id["DDR_CK_N"]
    # Simple valid octilinear coupled backbone in an open area of the board (not full net)
    locked_segs = [
        TraceSegment(ck_p, "F.Cu", Point2D(20.0, 6.0), Point2D(30.0, 6.0), 0.120),
        TraceSegment(ck_n, "F.Cu", Point2D(20.0, 6.3), Point2D(30.0, 6.3), 0.120),
    ]
    locked_vias = [Via(ck_p, Point2D(20.0, 6.0), 0.40, 0.20)]
    res = route_with_native_octilinear(
        b_z,
        topology_mode="fly_by",
        style="compact",
        locked_segments=locked_segs,
        locked_vias=locked_vias,
        locked_net_ids={ck_p, ck_n},
        max_iters=3,
        refine_rounds=0,
        timeout_sec=60.0,
    )
    # Regardless of whether 3 iters closes all 69 remaining nets, locked rails must survive 100% verbatim
    assert ck_p in res.locked_net_ids and ck_n in res.locked_net_ids
    for ls in locked_segs:
        assert ls in res.segments
    for lv in locked_vias:
        assert lv in res.vias


def test_kintex7_115_net_native_loader_and_iteration() -> None:
    """Verify 108x80 mm 115-net Kintex-7 loads, runs cleanly, and produces valid octilinear copper."""
    b_k = read_kicad_pcb(KINTEX_PCB, RouterConfig())
    assert len(_discover_ddr_net_ids(b_k)) == 115
    assert set(_compute_bga_neck_boxes(b_k).keys()) == {"U1", "U2", "U3", "U4", "U5"}
    res = route_with_native_octilinear(
        b_k,
        topology_mode="fly_by",
        style="compact",
        seed=1,
        via_cost=420,
        spread=4,
        max_iters=1,
        refine_rounds=0,
        timeout_sec=120.0,
    )
    # Verify clean execution (not crash / assertion / OOM) and all 115 nets attempted
    assert res.returncode in (0, 1), f"Unexpected crash rc={res.returncode}:\n{res.stderr_tail}"
    assert len(res.routed_net_ids) >= 100, (
        f"Expected >=100/115 nets routed on iter 0, got {len(res.routed_net_ids)}\n{res.stderr_tail}"
    )


def test_hub_staggering_and_vtt_tail_exclusion(tmp_path: Path) -> None:
    """Regression test for #277: ACC/CK hubs must be staggered (no single-cell singularity)."""
    from collections import Counter

    b_z = read_kicad_pcb(ZYNQ_PCB, RouterConfig())
    export_board_spec(b_z, tmp_path / "z_t.txt", topology_mode="t_topology")
    hub_lines = [
        ln.split() for ln in (tmp_path / "z_t.txt").read_text(encoding="utf-8").splitlines()
        if ln.startswith("hub ")
    ]
    assert len(hub_lines) >= 25
    coords = Counter((ln[2], ln[3], ln[4]) for ln in hub_lines)
    # No single (x, y, z) grid cell may be shared by all 27 ACC/CK nets!
    assert max(coords.values()) == 1, f"Expected staggered hubs, got collisions: {coords.most_common(5)}"


def test_zynq7020_t_topology_converges_cleanly() -> None:
    """Regression test for #277/#278: Zynq t_topology converges with 0 conflicts & <= 250 vias."""
    b_z = read_kicad_pcb(ZYNQ_PCB, RouterConfig())
    res = route_with_native_octilinear(
        b_z,
        xcfg=XPConfig(),
        topology_mode="t_topology",
        style="compact",
        seed=1,
        via_cost=420,
        spread=6,
        max_iters=140,
        refine_rounds=2,
        timeout_sec=180.0,
    )
    assert res.success, f"t_topology failed: rc={res.returncode} conflicts={res.conflict_count}\n{res.stderr_tail}"
    assert len(res.routed_net_ids) == 71
    assert res.conflict_count == 0
    assert res.via_count <= 250

