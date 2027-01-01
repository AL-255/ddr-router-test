"""Train the packaged bandit from real, retained copper and validate by layout."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

from ddr_router.eval.routing_density import evaluate_routing_density
from ddr_router.interface import MemoryLimits
from ddr_router.io.kicad_reader import read_kicad_pcb
from ddr_router.rl_dataset.generator import surface_access_fraction
from ddr_router.rl_dataset.schema import RLActionParams, RLStateFeatures
from ddr_router.rl_planner.area_policy import AreaPolicy, Feedback, Trial

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "benchmarks/rl_testcase_db"


EXPERIENCE = ROOT / "benchmarks/area_policy/trials.jsonl"


def load_cases() -> dict[str, list[Trial]]:
    cases = defaultdict(list)
    manifest = json.loads((DB / "manifest.json").read_text(encoding="utf-8"))
    meta = {r["case_id"]: r for r in manifest["cases"]}
    access = {key: surface_access_fraction(read_kicad_pcb(ROOT / row["unrouted_pcb_path"]))
              for key, row in meta.items()}

    def context(case_id, raw_state):
        state = RLStateFeatures.from_dict(raw_state)
        return replace(state, surface_access=access.get(case_id, state.surface_access))

    for line in (DB / "rl_routing_dataset.jsonl").read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if not meta[rec["case_id"]]["stackup_preset"].endswith(("-3313", "-2L")):
            continue
        pcb = ROOT / rec["routed_pcb_path"]
        if not pcb.is_file():
            continue
        area = evaluate_routing_density(pcb).routing_alpha_area_mm2
        o = rec["outcome"]
        trial = Trial(
            context(rec["case_id"], rec["state"]), RLActionParams.from_dict(rec["action"]),
            Feedback(area, o["completion_rate"], o["drc_errors"], o["drc_unconnected"],
                     o["sk1_ps"], o["sk2_ps"], o["sk3_ps"], o["worst_multi_next_pct"],
                     o["se_within_10pct_pct"], o["diff_within_10pct_pct"]),
            meta[rec["case_id"]]["stackup_preset"], meta[rec["case_id"]]["topology_mode"],
        )
        cases[rec["case_id"]].append(trial)
    for path in (EXPERIENCE, EXPERIENCE.with_name("observations.jsonl"),
                 EXPERIENCE.with_name("shuffled.jsonl"), EXPERIENCE.with_name("clock.jsonl"),
                 EXPERIENCE.with_name("escapes.jsonl"), EXPERIENCE.with_name("centerline.jsonl"),
                 EXPERIENCE.with_name("first_hop.jsonl")):
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec.get("stackup") and not rec["stackup"].endswith(("-3313", "-2L")):
                continue
            cases[rec["case_id"]].append(Trial(
                context(rec["case_id"], rec["state"]), RLActionParams.from_dict(rec["action"]),
                Feedback(**rec["outcome"]),
                rec.get("stackup") or meta.get(rec["case_id"], {}).get("stackup_preset"),
                rec.get("topology") or meta.get(rec["case_id"], {}).get("topology_mode"),
            ))
    # A rerun of the same action supersedes its earlier measurement.
    return {name: list({replace(t.action, pass_name=""): t for t in rows}.values())
            for name, rows in cases.items()}


def collect(directories: list[Path], output: Path) -> None:
    """Compact measured rollouts, retaining one outcome per layout/action."""
    records = {}
    for folder in directories:
        files = sorted(folder.glob("*/trial*.json"))
        if not files:
            raise ValueError(f"No trial reports in {folder}")
        for path in files:
            rec = json.loads(path.read_text(encoding="utf-8"))
            state = RLStateFeatures.from_dict(rec["trial"]["state"])
            action = RLActionParams.from_dict(rec["report"]["action"])
            outcome = Feedback.from_report(rec["report"])
            outcome.reward(state, MemoryLimits())
            case = path.parent.name
            records[(case, action)] = {"case_id": case, "state": state.to_dict(),
                                       "action": action.to_dict(), "outcome": asdict(outcome)}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(t, separators=(",", ":"), allow_nan=False) + "\n"
                              for t in records.values()), encoding="utf-8")


def validate(cases: dict[str, list[Trial]]) -> dict:
    """Leave a complete layout out. Score only actions actually logged for that layout."""
    limits = MemoryLimits()
    results = {}
    for name, options in cases.items():
        train = [t for k, obs in cases.items() if k != name for t in obs]
        policy = AreaPolicy(train)
        state = options[0].state
        chosen = policy.choose(state, limits, stackup=options[0].stackup, topology=options[0].topology)
        observed = next((t for t in options if t.action.to_dict() | {"pass_name": ""}
                         == chosen.to_dict() | {"pass_name": ""}), None)
        def summary(trial):
            out = trial.outcome
            return {"area_mm2": out.area_mm2, "errors": out.errors, "unconnected": out.unconnected,
                    "clean": out.completion == 1.0 and not (out.errors or out.unconnected),
                    "reward": round(out.reward(state, limits), 5)}
        results[name] = {"layers": state.num_copper_layers,
                         "baseline": summary(options[0]),
                         "selected": summary(observed) if observed else None}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "src/ddr_router/rl_planner/area_policy.json")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--collect", type=Path, nargs="+",
                        help="Rebuild trials.jsonl from these sweep directories before training")
    args = parser.parse_args()
    if args.collect:
        collect(args.collect, EXPERIENCE)
    cases = load_cases()
    trials = [trial for options in cases.values() for trial in options]
    if not trials:
        raise RuntimeError("Missing training PCB files")
    report = validate(cases)
    AreaPolicy(trials).save(args.output)
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{len(trials)} measured outcomes for {len(cases)} layouts")
    for layers in sorted({r["layers"] for r in report.values()}):
        rows = [r for r in report.values() if r["layers"] == layers]
        observed = [r for r in rows if r["selected"]]
        comparable = [r for r in observed if r["baseline"]["clean"] and r["selected"]["clean"]]
        base = sum(r["baseline"]["area_mm2"] for r in comparable)
        selected = sum(r["selected"]["area_mm2"] for r in comparable)
        print(f"{layers}L observed {len(observed)}/{len(rows)}, clean pairs {len(comparable)}, "
              f"total baseline {base:.2f}, policy {selected:.2f} mm^2")


if __name__ == "__main__":
    main()
