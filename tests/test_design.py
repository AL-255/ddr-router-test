"""End-to-end input preparation for arbitrary package and ball names."""

import json
from pathlib import Path

import pytest

from ddr_router import (
    AreaPolicy, Ball, FlightTime, Guide, MemoryDesign, Package, evaluate_ddr, optimize_ddr,
    RouteReport, plot_ddr, route_design,
)
from ddr_router.api import _prepare
from ddr_router.io.kicad_stackup import dielectric_gaps_mm
from ddr_router.xp.pipeline_v2 import _detect_stackup_preset_from_board
from ddr_router.verify.kicad_drc import find_kicad_cli
from ddr_router.xp.accordion_tuner import measure_em_uncontrolled_sink_paths

DESIGN = Path(__file__).parents[1] / "examples/interfaces/custom_x8.yaml"


def test_use_package_map_as_interface(tmp_path):
    from ddr_router import MemoryInterface

    design = MemoryDesign.load(DESIGN)
    assert MemoryInterface.load(DESIGN) == design.interface
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({**design.model_dump(), "typo": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="typo"):
        MemoryInterface.load(bad)


@pytest.mark.parametrize("stackup", ["JLC04161H-3313", "JLC06161H-3313", "JLC08161H-3313"])
def test_package_to_pcb_roundtrip(tmp_path, stackup):
    design = MemoryDesign.load(DESIGN)
    design.interface.stackup = stackup
    pcb = design.write_pcb(tmp_path / "memory.kicad_pcb")
    _, cfg, board = _prepare(pcb, design.interface)
    assert len(board.ddr_groups.all_ddr_net_ids) == 23
    assert board.ddr_groups.byte_lanes[0].dram_ref == "MEM4"
    assert board.ddr_groups.explicit_source == "IC17"
    assert set(cfg.stackup.plane_layers) == {z.layer for z in board.zones}
    assert board.dielectric_gaps_mm == dielectric_gaps_mm(stackup)
    assert _detect_stackup_preset_from_board(board) == stackup
    assert pcb.with_suffix(".kicad_pro").is_file()
    assert board.outline.area == pytest.approx(320)


def test_ball_map_and_rotation(tmp_path):
    design = MemoryDesign.load(DESIGN)
    memory = design.packages["MEM4"]
    design.packages["MEM4"] = Package(value="rotated", body_mm=memory.body_mm,
                                      balls=memory.pad_map(), rotation_deg=90)
    pcb = design.write_pcb(tmp_path / "rotated.kicad_pcb")
    _, _, board = _prepare(pcb, design.interface)
    assert board.footprints["MEM4"].rotation_deg == pytest.approx(90)
    assert len(board.ddr_groups.byte_lanes[0].dq_net_ids) == 8


def test_invalid_package_and_placement(tmp_path):
    with pytest.raises(ValueError, match="outside"):
        Package(value="invalid", body_mm=(2, 2), balls={"J3": Ball(xy_mm=(3, 0))})
    design = MemoryDesign.load(DESIGN)
    design.board_mm = (5, 4)
    with pytest.raises(ValueError, match="too small"):
        design.write_pcb(tmp_path / "small.kicad_pcb")
    design.board_mm = (30, 24)
    for package in design.packages.values():
        package.at_mm = (12, 12)
    with pytest.raises(ValueError, match="Overlapping"):
        design.placement()


@pytest.mark.parametrize("cap", [0, 1])
def test_planar_interface_via_budget(tmp_path, cap):
    try:
        cli = find_kicad_cli()
    except FileNotFoundError:
        pytest.skip("KiCad CLI unavailable")
    design = MemoryDesign.load(DESIGN)
    controller = design.packages[design.interface.controller]
    row = [n for pins in controller.rows.values() for n in pins if n != "-"]
    for package in design.packages.values():
        package.body_mm = (20, 5)
        package.rows = {"A": row}
    design.interface.limits.max_acc_vias = cap
    design.interface.limits.max_byte_vias = cap
    report = route_design(design, tmp_path / "planar.kicad_pcb", kicad_cli=cli)
    assert report.passed, report.failures
    assert report.measurements()["paths"] == 23
    assert report.measurements()["coupled_pct"] >= 90
    _, _, board = _prepare(report.pcb, design.interface)
    assert not board.vias


def test_aligned_channel_plot(tmp_path):
    from ddr_router import route_ddr
    from ddr_router.rl_dataset.schema import RLActionParams

    try:
        cli = find_kicad_cli()
    except FileNotFoundError:
        pytest.skip("KiCad CLI unavailable")
    design = MemoryDesign.load(DESIGN)
    pcb = design.write_pcb(tmp_path / "source.kicad_pcb")
    report = route_ddr(pcb, tmp_path / "routed.kicad_pcb", interface=design.interface,
                       kicad_cli=cli, action_override=RLActionParams(aligned_channel=True),
                       retry_channel=False)
    assert report.passed and report.action.aligned_channel
    guides = report.routing_guides
    assert len({net for net, *_ in guides["channels"]}) == 19
    assert {net for net, *_ in guides["backbone"]} == {"sync+", "sync-", "sample+", "sample-"}
    assert not guides["sketch"]
    from ddr_router.cli import main

    saved = tmp_path / "route.json"
    data = report.to_dict()
    data["pcb"] = "original/location/routed.kicad_pcb"
    saved.write_text(json.dumps(data), encoding="utf-8")
    replay = tmp_path / "moved.svg"
    assert main(["plot-ddr", "--report", str(saved), "--output", str(replay)]) == 0
    assert "Routing guide" in replay.read_text(encoding="utf-8")
    del data["interface"]
    saved.write_text(json.dumps(data), encoding="utf-8")
    assert plot_ddr(RouteReport.load(saved), replay, interface=design.interface) == replay
    target = plot_ddr(report, tmp_path / "views" / "planar.png", interface=design.interface)
    assert target.read_bytes().startswith(b"\x89PNG")
    with pytest.raises(ValueError, match="png"):
        plot_ddr(report, report.pcb, interface=design.interface)
    alias = tmp_path / "alias.png"
    alias.hardlink_to(report.pcb)
    with pytest.raises(ValueError, match="separate"):
        plot_ddr(report, alias, interface=design.interface)


def test_search_prefers_verified_copper_and_saves_context(tmp_path):
    try:
        cli = find_kicad_cli()
    except FileNotFoundError:
        pytest.skip("KiCad CLI unavailable")
    design = MemoryDesign.load(DESIGN)
    policy = AreaPolicy.load()
    before = len(policy.trials)
    result = optimize_ddr(design, tmp_path / "winner.kicad_pcb", attempts=3,
                          channels_mm=(3.5, 2.5), policy=policy, kicad_cli=cli)
    assert len(result.attempts) == 3 and result.passed
    feasible = [(a.measurements["routing_area_mm2"], i)
                for i, a in enumerate(result.attempts) if not a.failures]
    assert len(feasible) >= 2
    assert min(feasible) == (result.best.routing_area_mm2, result.selected)
    audited = evaluate_ddr(result.best.pcb, interface=DESIGN, kicad_cli=cli)
    assert audited.passed and audited.routing_area_mm2 == result.best.routing_area_mm2
    target = plot_ddr(result.best, tmp_path / "winner.pdf", interface=design.interface)
    assert target.read_bytes().startswith(b"%PDF")
    path = tmp_path / "winner.json"
    path.write_text(json.dumps(result.to_dict()), encoding="utf-8")
    restored = RouteReport.load(path)
    assert restored.action == result.best.action and restored.passed
    assert restored.interface == result.best.interface
    assert restored.interface.lanes[0].dq[0] == "b0"
    assert restored.search_runtime_s == result.runtime_s and restored.search_attempts == 3
    svg = plot_ddr(restored, tmp_path / "restored.svg")
    assert "3 attempts" in svg.read_text(encoding="utf-8")
    assert restored.pcb == result.best.pcb and restored.measurements() == result.best.measurements()
    restored.routing_area_mm2 += 1
    with pytest.raises(ValueError, match="area differs"):
        plot_ddr(restored, target, interface=design.interface)
    with pytest.raises(ValueError, match="no recorded routing plan"):
        plot_ddr(audited, target, interface=design.interface)
    checkpoint = tmp_path / "policy.json"
    policy.save(checkpoint)
    reloaded = AreaPolicy.load(checkpoint)
    assert len(reloaded.trials) == before + 3
    assert reloaded.trials[-1].topology == design.interface.topology
    assert reloaded.trials[-1].stackup == design.interface.stackup
    assert reloaded.trials[-1].action == policy.trials[-1].action


def test_search_respects_fixed_placement(tmp_path):
    design = MemoryDesign.load(DESIGN)
    design.board_mm, positions = design.placement()
    for ref, package in design.packages.items():
        package.at_mm = positions[ref]
    with pytest.raises(ValueError, match="fixed placement"):
        optimize_ddr(design, tmp_path / "winner.kicad_pcb", channels_mm=(2.0,))
    path = design.write_pcb(tmp_path / "source.kicad_pcb")
    with pytest.raises(ValueError, match="separate"):
        optimize_ddr(path, path, interface=design.interface)


def test_pin_and_via_flight_time():
    spec = MemoryDesign.load(DESIGN).interface
    path = DESIGN.parents[1] / "verified/custom_4layer.kicad_pcb"
    _, cfg, board = _prepare(path, spec)
    nid = board.net_name_to_id["b0"]
    before = measure_em_uncontrolled_sink_paths(board, board.segments, board.vias, cfg)
    spec.flight_time = FlightTime(via_ps=5, pads_ps={"IC17": {"A1": 12}, "MEM4": {"D1": 8}})
    cfg = spec.bind(board)
    after = measure_em_uncontrolled_sink_paths(board, board.segments, board.vias, cfg)
    for net in (nid, board.net_name_to_id["b1"]):
        ps, mm, count = before[net]["MEM4"]
        delay = ps + 5 * count + (20 if net == nid else 0)
        assert after[net]["MEM4"] == pytest.approx((delay, mm, count))
    report = evaluate_ddr(path, interface=spec)
    assert "dq_dqs_ps" in report.failures
    assert "dq_dqs_mm" not in report.failures
    assert report.flight_time["via_ps"] == 5
    spec.flight_time = FlightTime(pads_ps={"IC17": {"missing": 1}})
    with pytest.raises(ValueError, match="missing"):
        spec.bind(board)
    with pytest.raises(ValueError):
        FlightTime(pads_ps={"IC17": {"A1": float("nan")}})


def test_strobe_guide_steers_both_rails(tmp_path):
    try:
        cli = find_kicad_cli()
    except FileNotFoundError:
        pytest.skip("KiCad CLI unavailable")
    design = MemoryDesign.load(DESIGN)
    design.interface.stackup = "JLC06161H-3313"
    design.interface.guides = [
        Guide(nets=["sample+"], bounds_mm=(5, 5, 9, 15), layer="In3.Cu", penalty=30)
    ]
    report = route_design(design, tmp_path / "guided.kicad_pcb", kicad_cli=cli)
    assert report.passed, report.failures
    _, _, board = _prepare(report.pcb, design.interface)
    guides = report.to_dict()["routing_guides"]
    assert guides["requested"] == [design.interface.guides[0].model_dump(mode="json")]
    assert any(row["group"] == "BYTE0" and row["centerline_mm"] for row in guides["sketch"])
    target = plot_ddr(report, tmp_path / "guide.svg")
    svg = target.read_text(encoding="utf-8")
    assert "User corridor (In3.Cu)" in svg and "Routing guide" in svg and "Routed copper" in svg
    for name in ("sample+", "sample-"):
        assert any(net == name and layer == "In3.Cu" for net, layer, _, _ in guides["backbone"])
        rails = board.get_segments_by_net(board.net_name_to_id[name])
        assert {s.layer for s in rails} == {"F.Cu", "In3.Cu"}


def test_explicit_swaps_are_intra_lane_and_match_written_pads(tmp_path):
    try:
        cli = find_kicad_cli()
    except FileNotFoundError:
        pytest.skip("KiCad CLI unavailable")
    design = MemoryDesign.load(DESIGN)
    row = design.packages["MEM4"].rows["D"]
    row[1], row[7] = row[7], row[1]
    expected = {n: b.net for n, b in design.packages["MEM4"].pad_map().items()}
    assert not design.interface.allow_dq_swaps
    design.interface.allow_dq_swaps = True
    report = route_design(design, tmp_path / "swapped.kicad_pcb", kicad_cli=cli)
    assert report.passed, report.failures
    assert report.pin_swaps == {"MEM4.D2": "b1", "MEM4.D8": "b5"}
    _, _, board = _prepare(report.pcb, design.interface)
    for pad in board.footprints["MEM4"].pads:
        new = report.pin_swaps.get("MEM4." + pad.number, expected[pad.number])
        assert pad.net_name == (new or "")


def test_bridge_respects_pads_and_blocked_drills(tmp_path):
    from ddr_router.xp.accordion_tuner import VectorizedSpace
    from ddr_router.xp.local_bridge import bridge_candidates

    design = MemoryDesign.load(DESIGN)
    source = design.write_pcb(tmp_path / "bridge.kicad_pcb")
    _, cfg, board = _prepare(source, design.interface)
    nid = board.net_name_to_id["b0"]
    space = VectorizedSpace(board, [], [])
    if not space.native:
        pytest.skip("No native clearance library")
    segs, holes = next(bridge_candidates(board, space, cfg, nid))
    assert len(holes) == 2
    assert {seg.layer for seg in segs} == {"F.Cu", "B.Cu"}
    assert {segs[0].start, segs[-1].end} == {p.pos for p in board.get_pads_by_net(nid)}
    assert all(v.pos.distance_to(p.pos) > 0.48 for v in holes for p in board.get_pads_by_net(nid))
    assert sum(s.length_mm for s in segs) == pytest.approx(
        measure_em_uncontrolled_sink_paths(board, segs, holes, cfg)[nid]["MEM4"][1])
    blocked = VectorizedSpace(board, [], [], keepouts=[board.outline])
    assert not list(bridge_candidates(board, blocked, cfg, nid))


def test_short_fold_length_and_clearance(tmp_path):
    import shapely as shp

    from ddr_router.model.geometry import Point2D, TraceSegment
    from ddr_router.xp.accordion_tuner import VectorizedSpace
    from ddr_router.xp.pocket_tuning import pocket_edits
    from ddr_router.xp.sink_trim import _clear
    from ddr_router.xp.types import XPConfig

    design = MemoryDesign.load(DESIGN)
    source = design.write_pcb(tmp_path / "pocket.kicad_pcb")
    _, cfg, board = _prepare(source, design.interface)
    xcfg = XPConfig.from_router_config(cfg)
    a, b = Point2D(6.1, 9.0), Point2D(6.1, 10.5)
    seg = TraceSegment(board.net_name_to_id["b0"], "B.Cu", a, b, 0.14)
    barrier = shp.box(6.35, 8.0, 7.5, 11.5)
    space = VectorizedSpace(board, [seg], [], keepouts=[barrier])
    if space.native is None:
        pytest.skip("No native clearance library")
    dropped, pieces = next(pocket_edits(space, [(0, seg)], 1.48, 0.25, xcfg, _clear))
    assert dropped == {0}
    assert pieces[0].start == a and pieces[-1].end == b
    assert all(p.end == q.start for p, q in zip(pieces, pieces[1:]))
    assert all(p.net_id == seg.net_id and p.layer == seg.layer for p in pieces)
    assert all(p.to_copper_polygon().distance(barrier) >= xcfg.min_clearance_mm for p in pieces)
    assert sum(p.length_mm for p in pieces) - seg.length_mm == pytest.approx(1.48, abs=0.08)
    occupied = VectorizedSpace(board, [seg], [], keepouts=[barrier, shp.box(4.5, 8, 5.85, 11.5)])
    assert not list(pocket_edits(occupied, [(0, seg)], 1.48, 0.25, xcfg, _clear))


def test_cli_plot_cannot_overwrite_other_outputs(tmp_path):
    from ddr_router.cli import main

    plot = str(tmp_path / "duplicate.png")
    pcb = tmp_path / "output.kicad_pcb"
    with pytest.raises(ValueError, match="separate"):
        main(["route-design", "--input", str(DESIGN), "--output", str(pcb),
              "--plot", plot, "--report", plot])
    assert not pcb.exists()


def test_first_pass_ends_bounded_search(tmp_path):
    try:
        cli = find_kicad_cli()
    except FileNotFoundError:
        pytest.skip("KiCad CLI unavailable")
    design = MemoryDesign.load(DESIGN)
    result = optimize_ddr(design, tmp_path / "out.kicad_pcb", attempts=4,
                          first_pass=True, kicad_cli=cli)
    assert result.passed and result.selected == 0
    assert len(result.attempts) == 1
