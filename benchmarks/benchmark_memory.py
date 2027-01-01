"""Route reference designs via the packaged policy and record checks and wall time."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ddr_router import MemoryDesign, MemoryInterface, route_ddr, route_design

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "benchmarks/rl_testcase_db/unrouted"
SPECS = ROOT / "examples/interfaces"
CASES = {
    "custom_4layer": "JLC04161H-3313",
    "custom_6layer": "JLC06161H-3313",
    "custom_8layer": "JLC08161H-3313",
    "single_6layer": "ddr6l_1dram_condensed_flyby",
    "zynq_4layer": "zynq_4layer_placed",
    "zynq_6layer": "ddr6l_zynq_40x43_flyby",
    "zynq_8layer": "ddr8l_zynq_38x39_t_topology",
}
EXPERIMENTAL = {"kintex7_4layer": "kintex7_4layer_placed"}


def run(name, output):
    dest = output / (name + ".kicad_pcb")
    source = (CASES | EXPERIMENTAL)[name]
    if source.startswith("JLC"):
        design = MemoryDesign.load(SPECS / "custom_x8.yaml")
        design.interface.stackup = source
        report = route_design(design, dest)
    else:
        interface = MemoryInterface.load(SPECS / (name + ".yaml"))
        inputs = ROOT / "examples/experimental" if source.endswith("_placed") else INPUTS
        report = route_ddr(inputs / (source + ".kicad_pcb"), dest, interface=interface)
    data = report.to_dict()
    data["pcb"] = dest.name
    data["under_60_seconds"] = report.runtime_s < 60
    dest.with_suffix(".json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    print(f"{name:17} {report.runtime_s:6.2f} s  {report.routing_area_mm2:8.2f} mm^2  "
          f"{report.measurements()['paths']:3} paths  "
          f"{report.failures or 'PASS'}", flush=True)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", choices=CASES | EXPERIMENTAL, nargs="+", default=list(CASES))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = [run(name, args.output) for name in args.cases]
    return int(any(not r["passed"] or not r["under_60_seconds"] for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
