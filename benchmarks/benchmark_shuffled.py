"""Compare routing policies on independently shuffled BGA maps.

Each end of a bus is shuffled separately, preserving the two adjacent balls
of each differential pair. The components have different pitch and pad maps.
Keep evaluation seeds separate from training seeds.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from random import Random

from ddr_router import AreaPolicy, ByteLane, MemoryDesign, MemoryInterface, Package, Pair, route_ddr
from ddr_router.rl_dataset.schema import RLActionParams
from ddr_router.search import optimize_ddr

STACKS = ("JLC04161H-3313", "JLC06161H-3313", "JLC08161H-3313")


def shuffled_design(seed: int, width: int, stack: str, *, swaps=False) -> MemoryDesign:
    rng = Random(seed)
    controller, memory = "AP6", "DR15"
    lanes = []
    for i in range(max(1, width // 8)):
        lanes.append(ByteLane(
            memory=memory, dq=[f"bus_{i}[{j}]" for j in range(min(width, 8))],
            dm=f"valid_{i}", dqs=Pair(pos=f"strobe_{i}+", neg=f"strobe_{i}-"),
        ))
    commands = [f"cmd:{j}" for j in range(12 if width < 16 else 22)]
    clock = Pair(pos="clock.p", neg="clock.n")
    interface = MemoryInterface(controller=controller, memories=[memory], clock=clock,
                                lanes=lanes, commands=commands, stackup=stack,
                                allow_dq_swaps=swaps)

    def package(memory_side: bool):
        rows = [["-"] * (9 if width < 16 else 15) for _ in range(6)]
        def populate(x, n, y, nets, pair):
            middle = x + n // 2 - int(memory_side)
            rows[y][middle:middle+2] = [pair.pos, pair.neg]
            free = [(r, c) for r in (y, y+1) for c in range(x, x+n) if rows[r][c] == "-"]
            rng.shuffle(free)
            for net, (r, c) in zip(nets, free, strict=False):
                rows[r][c] = net
        for i, lane in enumerate(lanes):
            populate(1 + 7*i, 7, 0, [*lane.dq, lane.dm], lane.dqs)
        populate(0, len(rows[0]), 2, commands, clock)
        if memory_side:
            rows.reverse()
        pitch = 0.8 if memory_side else 1.0
        return Package(
            value=f"synthetic-{'ram' if memory_side else 'soc'}-x{width}",
            body_mm=(len(rows[0]) * pitch + 1.0, 6 * pitch + 1.0),
            pitch_mm=pitch, diameter_mm=0.38 if memory_side else 0.45,
            rows={chr(65 + i): row for i, row in enumerate(rows)},
        )
    return MemoryDesign(interface=interface, packages={controller: package(False), memory: package(True)},
                        channel_mm=5 + seed % 3)


# Additional escape variants for learning how to recover dense 4-layer buses.
ESCAPES = {
    "narrow": (1.5, 4, 1),
    "offset": (2.0, 4, 13),
    "wide": (1.8, 6, 13),
    "spaced": (2.2, 6, 7),
    "tight": (1.0, 4, 7),
    "roomy": (2.5, 4, 1),
}


# Clock reserve and strobe shape are independent for a point-to-point link.
CLOCK_ESCAPES = {
    "compact": (1.8, 6, 13, 10.0),
    "compact_open": (2.0, 4, 13, 10.0),
    "compact_short": (3.0, 4, 1, 4.0),
}


def run(task):
    folder, seed, width, stack, arm, checkpoint, swaps, attempts, budget = task
    case = f"{stack}_x{width}_{seed}"
    stem = "retry" if arm == "policy" and attempts > 1 else arm
    dest = folder / case / f"{stem}.kicad_pcb"
    design = shuffled_design(seed, width, stack, swaps=swaps)
    source = design.write_pcb(dest.with_name(stem + "_placed.kicad_pcb"))
    policy = AreaPolicy.load(checkpoint) if arm == "policy" else AreaPolicy()
    action = {
        "policy": None, "baseline": RLActionParams(),
        "open": replace(RLActionParams(), open_r2=4, via_cost=300, spread_cost=3),
        "inner": replace(RLActionParams(), strobe_pattern=(1,), inner_layer_bonus=2.0),
        "reserve": RLActionParams(strobe_pattern=(0 if stack.startswith("JLC04") else 1,),
                                  strobe_headroom_mm=1.5),
        "long": RLActionParams(strobe_pattern=(0 if stack.startswith("JLC04") else 1,),
                               strobe_headroom_mm=3.0),
        "deep": RLActionParams(strobe_pattern=(0 if stack.startswith("JLC04") else 2,),
                               strobe_headroom_mm=3.0, open_r2=4, via_cost=300, spread_cost=3),
        **{name: RLActionParams(strobe_pattern=(0,), strobe_headroom_mm=reserve, open_r2=opening,
                                native_seed=seed_value, via_cost=300 if opening == 4 else 420,
                                spread_cost=3 if opening == 4 else 6)
           for name, (reserve, opening, seed_value) in ESCAPES.items()},
        **{name: RLActionParams(strobe_pattern=(0,), strobe_headroom_mm=reserve, open_r2=opening,
                                native_seed=seed_value, via_cost=300 if opening == 4 else 420,
                                spread_cost=3 if opening == 4 else 6, clock_stem_mm=clock,
                                compact_escapes=True)
           for name, (reserve, opening, seed_value, clock) in CLOCK_ESCAPES.items()},
    }[arm]
    if arm == "policy" and attempts > 1:
        report = optimize_ddr(source, dest, interface=design.interface, policy=policy, first_pass=True,
                              native_timeout_s=60, attempts=attempts, search_budget_s=budget)
        row = {"case_id": case, "arm": arm, "report": report.to_dict()}
    else:
        report = route_ddr(source, dest, interface=design.interface, action_override=action,
                           policy=policy, native_timeout_s=60.0)
        row = {"case_id": case, "arm": arm, "trial": asdict(policy.trials[-1]), "report": report.to_dict()}
    row["report"]["pcb"] = dest.name
    dest.with_suffix(".json").write_text(json.dumps(row, allow_nan=False) + "\n", encoding="utf-8")
    print(case, arm, round(report.runtime_s, 2), round(row["report"]["routing_area_mm2"], 2),
          row["report"]["failures"] or "PASS", flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--attempts", type=int, default=1, help="Stop at the first verified policy result")
    parser.add_argument("--search-budget", type=float, default=59.0)
    parser.add_argument("--seeds", nargs="+", type=int, default=[105, 919])
    parser.add_argument("--widths", nargs="+", type=int, choices=(4, 8, 16), default=[4, 8, 16])
    parser.add_argument("--arms", nargs="+", choices=("policy", "baseline", "open", "inner", "reserve", "long", "deep", *ESCAPES, *CLOCK_ESCAPES),
                        default=["baseline", "policy"])
    parser.add_argument("--stacks", nargs="+", choices=STACKS, default=STACKS)
    parser.add_argument("--swaps", action="store_true")
    args = parser.parse_args()
    tasks = [(args.output, seed, width, stack, arm, args.checkpoint, args.swaps, args.attempts, args.search_budget)
             for seed in args.seeds for width in args.widths for stack in args.stacks
             for arm in args.arms if not (arm == "inner" and stack.startswith("JLC04"))]
    if args.jobs == 1:
        rows = list(map(run, tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            rows = list(pool.map(run, tasks))
    if "policy" not in args.arms:
        with (args.output / "shuffled.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps({"case_id": row["case_id"], **row["trial"]},
                                        separators=(",", ":"), allow_nan=False) + "\n")
    summary = {}
    for row in rows:
        report = row["report"]
        item = summary.setdefault(row["case_id"], {})[row["arm"]] = {
            k: report[k] for k in ("runtime_s", "failures", "passed", "routing_area_mm2", "board_area_mm2")
        }
        if "search" in report:
            item["runtime_s"] = report["search"]["runtime_s"]
            item["attempts"] = len(report["search"]["attempts"])
            item["first_pass"] = not report["search"]["attempts"][0]["failures"]
            item["budget_s"] = args.search_budget
            item["attempt_limit"] = args.attempts
    name = "retry.json" if args.attempts > 1 and "policy" in args.arms else "shuffled.json"
    (args.output / name).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    paired = [case for case in summary.values() if set(args.arms) <= case.keys()
              and all(v["passed"] for v in case.values())]
    for arm in args.arms:
        results = [case[arm] for case in summary.values() if arm in case]
        passed = sum(r["passed"] for r in results)
        area = sum(case[arm]["routing_area_mm2"] for case in paired)
        fast = sum(r["passed"] and r["runtime_s"] < 60 for r in results)
        print(f"{arm} {passed}/{len(results)} verified, {fast} verified under 60 s, "
              f"{area:.2f} mm^2 across {len(paired)} common passes")


if __name__ == "__main__":
    main()
