"""Train on synthetic pin maps and compare policies on held-out package layouts.

The training and evaluation designs use different geometries. No evaluation
outcome is fed back into the packaged checkpoint.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

from ddr_router import AreaPolicy, ByteLane, MemoryDesign, MemoryInterface, Package, Pair, route_ddr
from ddr_router.api import _prepare
from ddr_router.rl_dataset.generator import surface_access_fraction
from ddr_router.rl_dataset.schema import RLActionParams

STACKS = {
    "l4": "JLC04161H-3313",
    "l6": "JLC06161H-3313", "l8": "JLC08161H-3313",
}


def package_case(stack: str, layout: str, heldout: bool):
    buried = layout.startswith("matrix")
    width = int(layout.removeprefix("matrix" if buried else "row"))
    lane_width = min(width, 8)
    count = width // lane_width
    pitch = 0.8 if not heldout else (1.0 if width == 4 else 0.9)
    lanes = []
    data = []
    ctrl, mem = ("SOC_7", "MEM_9") if heldout else ("IC5", "RAM1")
    for lane in range(count):
        dq = [f"port{lane}[{j}]" for j in range(lane_width)]
        dqs = Pair(pos=f"edge{lane}.p", neg=f"edge{lane}.n")
        mask = f"wm{lane}"
        lanes.append(ByteLane(memory=mem, dq=dq, dqs=dqs, dm=mask))
        mid = lane_width // 2
        data.extend([*dq[:mid], dqs.pos, dqs.neg, *dq[mid:], mask])
    ck = Pair(pos="timing.p", neg="timing.n")
    cmds = [f"request{i}" for i in range(6 if width == 4 else 10)]
    if heldout:
        cmds.extend(["start", "read"])
    ctrls = [*cmds[:4], ck.pos, ck.neg, *cmds[4:]]
    if buried:
        length = max(len(data), len(ctrls)) + int(heldout)
        def pad(seq):
            n = length - len(seq)
            return ["-"] * (n // 2) + seq + ["-"] * (n - n // 2)
        source = [pad(data), pad(ctrls), ["-"] * length, ["-"] * length]
        memory = source[::-1]
    else:
        source = [data + (["-"] if heldout else []) + ctrls]
        memory = source
    # Explicit package rotation tests coordinate handling independently of
    # the route action. Pads rotate with the package in the PCB file.
    def footprint(rows, value, rotate):
        if rotate:
            rows = [list(reversed(row)) for row in reversed(rows)]
        return Package(
            value=value, pitch_mm=pitch, diameter_mm=0.4 if heldout else 0.38,
            body_mm=(round(len(rows[0]) * pitch + 1.2, 5), 5.5 if heldout else 5.0),
            rotation_deg=180 if rotate else 0,
            rows={chr(65 + i): row for i, row in enumerate(rows)},
        )
    return MemoryDesign(
        interface=MemoryInterface(controller=ctrl, memories=[mem], lanes=lanes,
                                  clock=ck, commands=cmds, stackup=STACKS[stack]),
        packages={ctrl: footprint(source, f"synthetic-controller-{width}", False),
                  mem: footprint(memory, f"synthetic-ddr-{width}", heldout)},
        channel_mm=4.3 if heldout else 5.6,
    )


def run_case(task):
    folder, stack, layout, arm, checkpoint = task
    destination = folder / (stack + "_" + layout) / (arm + ".kicad_pcb")
    log = destination.with_suffix(".json")
    if log.exists() and arm not in ("baseline", "policy"):
        saved = json.loads(log.read_text(encoding="utf-8"))
        if "surface_access" not in saved["trial"]["state"]:
            spec = package_case(stack, layout, False).interface
            _, _, board = _prepare(destination.with_name(arm + "_placed.kicad_pcb"), spec)
            saved["trial"]["state"]["surface_access"] = surface_access_fraction(board)
        return saved
    heldout = arm in ("baseline", "policy")
    design = package_case(stack, layout, heldout)
    source = design.write_pcb(destination.with_name(arm + "_placed.kicad_pcb"))
    action = RLActionParams()
    if arm == "channel":
        action = replace(action, aligned_channel=True)
    elif arm == "planar":
        action = replace(action, surface_data=True, surface_clock=True)
    elif arm == "aperture":
        action = replace(action, open_r2=4, via_cost=300, spread_cost=3)
    elif arm == "inner":
        action = replace(action, strobe_pattern=(1,), inner_layer_bonus=2.0)
    elif arm == "policy":
        action = None
    policy = AreaPolicy.load(checkpoint) if arm == "policy" else AreaPolicy()
    report = route_ddr(source, destination, interface=design.interface, action_override=action,
                       policy=policy, native_timeout_s=60.0, retry_channel=False)
    row = {"case_id": destination.parent.name, "arm": arm,
           "trial": asdict(policy.trials[-1]), "report": report.to_dict()}
    row["report"]["pcb"] = destination.name
    log.write_text(json.dumps(row, allow_nan=False) + "\n", encoding="utf-8")
    print(row["case_id"], arm, round(report.runtime_s, 2), report.routing_area_mm2,
          report.failures or "PASS", flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--layouts", nargs="+", default=["row4", "row8", "matrix4", "matrix8", "matrix16"])
    args = parser.parse_args()
    tasks = []
    for stack in STACKS:
        arms = ["baseline", "policy"]
        if args.collect:
            arms = ["default", "planar", "aperture", "channel"]
            if stack in ("l6", "l8"):
                arms.append("inner")
        tasks.extend((args.output, stack, layout, arm, args.checkpoint)
                     for layout in args.layouts for arm in arms)
    if args.jobs == 1:
        rows = list(map(run_case, tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            rows = list(pool.map(run_case, tasks))
    if args.collect:
        with (args.output / "observations.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps({"case_id": row["case_id"], **row["trial"]},
                                   separators=(",", ":"), allow_nan=False) + "\n")
    else:
        summary = {}
        for row in rows:
            report = row["report"]
            summary.setdefault(row["case_id"], {})[row["arm"]] = {
                k: report[k] for k in ("runtime_s", "failures", "passed", "routing_area_mm2",
                                        "board_area_mm2", "action")
            }
        (args.output / "transfer.json").write_text(json.dumps(summary, indent=2) + "\n",
                                                   encoding="utf-8")
        paired = [case for case in summary.values() if all(v["passed"] for v in case.values())]
        for arm in ("baseline", "policy"):
            passed = sum(case[arm]["passed"] for case in summary.values())
            area = sum(case[arm]["routing_area_mm2"] for case in paired)
            print(f"{arm} {passed}/{len(summary)} verified, {area:.2f} mm^2 across {len(paired)} common passes")


if __name__ == "__main__":
    main()
