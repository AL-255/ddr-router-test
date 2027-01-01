"""Public DDR API, design-independent signal selection, and policy tests."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from ddr_router import AreaPolicy, Guide, MemoryInterface, MemoryLimits, Pin, route_ddr
from ddr_router.api import Check, RouteReport, _prepare
from ddr_router.interface import net_name
from ddr_router.io import read_kicad_pcb
from ddr_router.io.sexp_codec import dumps_sexp, loads_sexp
from ddr_router.rl_dataset.generator import extract_rl_state_features
from ddr_router.rl_planner.area_policy import Feedback

DB = Path(__file__).parents[1] / "benchmarks/rl_testcase_db/unrouted"
SOURCE = DB / "ddr6l_zynq_40x43_flyby.kicad_pcb"
STACK = "JLC06161H-3313"


@pytest.fixture
def example():
    board = read_kicad_pcb(SOURCE)
    return board, MemoryInterface.from_board(board, stackup=STACK)


def test_explicit_interface_survives_renaming(tmp_path, example):
    board, spec = example
    signals = board.ddr_groups.all_ddr_net_ids
    rename = {board.nets[n].name: f"/system bus/channel.[{n}]+" for n in signals}
    rename.update(U1="IC27", U2="RAM12", U3="RAM44")

    def remap(obj):
        if isinstance(obj, list):
            return [remap(x) for x in obj]
        if isinstance(obj, dict):
            return {k: remap(v) for k, v in obj.items()}
        return rename.get(obj, obj) if isinstance(obj, str) else obj

    copy = tmp_path / "unknown.kicad_pcb"
    copy.write_text(dumps_sexp(remap(loads_sexp(SOURCE.read_text()))), encoding="utf-8")
    decl = remap(spec.model_dump())
    dq = spec.lanes[0].dq[0]
    n = board.net_name_to_id[dq]
    pin = next(p for p in board.get_pads_by_net(n) if p.footprint_ref == spec.controller)
    decl["lanes"][0]["dq"][0] = {"ref": "IC27", "pad": pin.number}
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(decl), encoding="utf-8")
    parsed, cfg, mapped = _prepare(copy, spec_path)
    assert net_name(mapped, parsed.lanes[0].dq[0]) == rename[dq]
    resolved = parsed.resolved(mapped)
    assert resolved.lanes[0].dq[0] == rename[dq]
    assert isinstance(parsed.lanes[0].dq[0], Pin)
    assert cfg.topology.addr_cmd_ctrl_clock.dram_order == ["RAM12", "RAM44"]
    assert mapped.ddr_groups.explicit_source == "IC27"
    assert set(mapped.ddr_groups.all_ddr_net_ids) == set(signals)
    assert set(mapped.ddr_groups.acc_net_ids) == set(board.ddr_groups.acc_net_ids)
    assert mapped.ddr_groups.reset_net_ids == board.ddr_groups.reset_net_ids
    assert extract_rl_state_features(mapped, stackup_preset=STACK) == extract_rl_state_features(
        board, stackup_preset=STACK)


def test_empty_mask_is_not_inferred(example):
    board, spec = example
    old = spec.lanes[0].dm
    spec.lanes[0].dm = None
    reread = read_kicad_pcb(SOURCE, spec.bind(board))
    assert reread.ddr_groups.byte_lanes[0].dm_net_id is None
    assert board.net_name_to_id[old] not in reread.ddr_groups.all_ddr_net_ids
    assert 0 not in reread.ddr_groups.all_ddr_net_ids


def test_native_exports_receiver_count_independent_of_tail(tmp_path):
    from ddr_router.xp.native_router import export_board_spec

    source = next(DB.glob("ddr6l*kintex*.kicad_pcb"))
    board = read_kicad_pcb(source)
    nid = board.net_name_to_id["DDR_A0"]
    path = tmp_path / "board.txt"
    for terminated in (True, False):
        if not terminated:
            for ref, fp in board.footprints.items():
                if ref.startswith("R"):
                    fp.pads[:] = [p for p in fp.pads if p.net_id != nid]
        export_board_spec(board, path)
        lines = path.read_text(encoding="utf-8").splitlines()
        assert f"receivers {nid} 4" in lines
        net = next(l for l in lines if l.startswith(f"net {nid} ")).split()
        assert int(net[5]) == 5 + int(terminated)


def test_subset_command_and_invalid_binding(example):
    board, spec = example
    # A dedicated chip select may go to a single memory device.
    sel = board.net_name_to_id["DDR_CS_B"]
    fp = board.footprints["U2"]
    fp.pads[:] = [p for p in fp.pads if p.net_id != sel]
    spec.bind(board)
    spec.guides = [Guide(nets=[spec.commands[0]], layer="In1.Cu", bounds_mm=(1, 1, 5, 5))]
    with pytest.raises(ValueError, match="signal layer"):
        spec.bind(board)
    spec.guides = []
    spec.lanes[0].dq[0] = spec.lanes[1].dq[0]
    with pytest.raises(ValueError, match="assigned to multiple"):
        spec.bind(board)
    spec.lanes[0].dq[0] = spec.lanes[2].dq[0]
    with pytest.raises(ValueError, match="must connect"):
        spec.bind(board)
    with pytest.raises(ValueError, match="ambiguous pad"):
        net_name(board, Pin(ref="IC27", pad="unknown"))


def test_strict_parameters(example):
    board, spec = example
    spec.stackup = "JLC08161H-3313"
    with pytest.raises(ValueError, match="PCB has"):
        spec.bind(board)
    with pytest.raises(ValidationError):
        MemoryLimits(dq_dqs_ps=float("nan"))
    with pytest.raises(ValidationError):
        MemoryLimits(min_ck_minus_dqs_mm=1.0, max_ck_minus_dqs_mm=0.0)
    with pytest.raises(ValueError, match="separate"):
        route_ddr(SOURCE, SOURCE)


def test_active_jlc_presets_and_legacy_exclusion(example):
    from ddr_router.cli import build_parser
    parser = build_parser()
    for stack in ("JLC04161H-3313", "JLC06161H-3313", "JLC08161H-3313"):
        args = parser.parse_args(["route", "--stackup", stack, "--input", "in", "--output", "out"])
        assert args.stackup == stack
    with pytest.raises(SystemExit):
        parser.parse_args(["route", "--stackup", "JLC04161H-7628", "--input", "in", "--output", "out"])
    with pytest.raises(ValidationError):
        MemoryInterface.model_validate(dict(example[1].model_dump(), stackup="JLC04161H-7628"))
    assert all(t.stackup != "JLC04161H-7628" for t in AreaPolicy.load().trials)


def test_report_respects_independent_delay_limits():
    checks = [Check("dq_dqs_mm", 1.50, maximum=1.65), Check("dq_dqs_ps", 12, maximum=10)]
    result = RouteReport(SOURCE, STACK, "fly_by", 750, 1720, checks, 1.0)
    assert not result.passed
    assert result.to_dict()["failures"] == ["dq_dqs_ps"]


def test_margin_uses_tightest_enabled_timing_limit():
    from ddr_router.api import _margin_score

    checks = [Check("dq_dqs_mm", 1.6, maximum=2.0), Check("dq_dqs_ps", 9, maximum=10),
              Check("acc_ck_ps", 142), Check("byte_vias", 2, maximum=2)]
    report = RouteReport(SOURCE, STACK, "fly_by", 750, 1720, checks, 1)
    assert _margin_score(report) == pytest.approx(.90)
    report.checks.append(Check("pair_mm", .249, maximum=.25))
    assert _margin_score(report) == pytest.approx(.996)


def test_margin_skips_incomplete_route(example):
    from ddr_router.api import _improve_margin

    board, interface = example
    report = RouteReport(SOURCE, STACK, "fly_by", 750, 1720,
                         [Check("dq_dqs_mm", 1.64, maximum=1.65), Check("paths", 0, 125)], 1)
    assert _improve_margin(report, board, interface.bind(board), interface.limits, 0, None) is report


def test_policy_measured_feedback_and_reloading(example, tmp_path):
    board, _ = example
    state = extract_rl_state_features(board, stackup_preset=STACK)
    policy = AreaPolicy.load()
    assert len(policy.trials) >= 52
    limits = MemoryLimits()
    first = policy.choose(state, limits)
    other = replace(first, via_cost=first.via_cost + 1, strobe_headroom_mm=2.75)
    example_report = Path(__file__).parents[1] / "examples/verified/zynq_6layer.json"
    feedback = Feedback.from_report(json.loads(example_report.read_text()))
    outcome = replace(feedback, area_mm2=700)
    missing = replace(outcome, measurements={**outcome.measurements, "paths": 124})
    assert missing.reward(state, limits) < 0
    assert outcome.reward(state, MemoryLimits(dq_dqs_ps=9.0)) < 1.0
    assert outcome.reward(state, limits) > replace(outcome, area_mm2=800).reward(state, limits)
    assert outcome.reward(state, limits) > replace(outcome, completion=0.8, area_mm2=1).reward(state, limits)
    policy.observe(state, other, outcome)
    model = tmp_path / "bandit.json"
    policy.save(model)
    assert AreaPolicy.load(model).choose(state, limits) == other


def test_cli_json_report(tmp_path, monkeypatch, capsys):
    from ddr_router.cli import build_parser
    fake = RouteReport(SOURCE, STACK, "fly_by", 750, 1720, [Check("pair_mm", 0, maximum=0.25)], 1)
    monkeypatch.setattr("ddr_router.api.evaluate_ddr", lambda *a, **kw: fake)
    dest = tmp_path / "audit.json"
    args = build_parser().parse_args(["check-ddr", "--input", str(SOURCE), "--report", str(dest)])
    assert args.func(args) == 0
    assert json.loads(dest.read_text()) == json.loads(capsys.readouterr().out)


def test_shared_clock_actions_require_multiple_receivers():
    policy = AreaPolicy.load()
    example = next(t for t in policy.trials if t.action.clock_branch_mm is not None)
    subset = AreaPolicy([example])
    shared = subset.choose(example.state, MemoryLimits(), receivers=2)
    single = subset.choose(example.state, MemoryLimits(), receivers=1)
    assert shared.clock_branch_mm == example.action.clock_branch_mm
    assert single.clock_branch_mm is None and single.clock_stem_mm is None
    first_hop = replace(example.action, clock_stem_mm=5.0, clock_branch_mm=None)
    policy = AreaPolicy([replace(example, action=first_hop)])
    assert policy.choose(example.state, MemoryLimits(), receivers=1).clock_stem_mm == 5.0
