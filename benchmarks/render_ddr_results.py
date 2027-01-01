"""Regenerate the JLC 3313 results from KiCad copper and benchmark JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from ddr_router import RouteReport, plot_ddr
from ddr_router.api import _prepare
from ddr_router.plot import (CLOCK, CMD, FAIL, INK, LANES, LINE, MUTED, PASS,
                             draw_copper, draw_guides)
from ddr_router.eval.routing_density import evaluate_routing_density
from ddr_router.xp.accordion_tuner import measure_em_uncontrolled_sink_paths

ROOT = Path(__file__).resolve().parents[1]
SPOT = {"DDR_A11": "#ff674d", "DDR_A9": "#ffc248", "DDR_RAS_B": "#e4a2ff", "DDR_CK_P": "#40e5cf", "DDR_CK_N": "#40e5cf"}


def label(fig, x, y, message, size=10, color=INK, bold=False, **kwargs):
    fig.text(x, y, message, fontsize=size, color=color, weight="bold" if bold else "normal", **kwargs)


def legend(fig, items, y):
    handles = [Line2D([], [], color=c, lw=2.8, label=name, ls="--" if "guide" in name else "-")
               for c, name in items]
    fig.legend(handles=handles, ncol=len(items), frameon=False, fontsize=10, labelcolor=INK,
               loc="center", bbox_to_anchor=(0.5, y), handlelength=1.6, columnspacing=1.7)


def save(fig, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def read_case(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    pcb = path.with_name(report["pcb"])
    _, cfg, board = _prepare(pcb, None)
    cfg.topology.addr_cmd_ctrl_clock.mode = report["topology"]
    assert cfg.stackup.preset == report["stackup"]
    paths = measure_em_uncontrolled_sink_paths(board, board.segments, board.vias, cfg)
    groups = board.ddr_groups

    def offsets(ref, pair, nets):
        avg = np.mean([paths[n][ref] for n in (pair.pos_net_id, pair.neg_net_id)], axis=0)
        return {board.nets[n].name: (paths[n][ref] - avg)[:2] for n in nets if n is not None}

    data = {f"B{i}": offsets(l.dram_ref, l.dqs_pair, [*l.dq_net_ids, l.dm_net_id])
            for i, l in sorted(groups.byte_lanes.items())}
    commands = {d: offsets(d, groups.clock_pairs[0], groups.acc_net_ids)
                for d in cfg.topology.addr_cmd_ctrl_clock.dram_order}
    checks = {v["name"]: v for v in report["checks"]}
    for series, prefix in [(data, "dq_dqs"), (commands, "acc_ck")]:
        for idx, unit in enumerate(("ps", "mm")):
            worst = max(abs(v[idx]) for bucket in series.values() for v in bucket.values())
            if abs(worst - checks[f"{prefix}_{unit}"]["measured"]) > 0.02:
                raise ValueError(f"{path} disagrees with the measured {prefix} {unit} skew ({worst})")
    density = evaluate_routing_density(pcb, board=board)
    assert abs(density.routing_alpha_area_mm2 - report["routing_area_mm2"]) < 0.01
    return board, report, checks, data, commands, density


def skew(ax, series, checks, prefix, title, span):
    ps, mm = [checks[f"{prefix}_{u}"]["maximum"] for u in ("ps", "mm")]
    ax.axhspan(-ps, ps, color="#e2f3eb", lw=0)
    ax.axhline(0, color="#a2b3be", lw=0.7)
    for y in (-ps, ps):
        ax.axhline(y, color=PASS, lw=0.65, ls="--")
    ok = total = 0
    for i, bucket in enumerate(series.values()):
        for x, (delay, length) in zip(i + np.linspace(-0.35, 0.35, len(bucket)), bucket.values()):
            passed = abs(delay) <= ps and abs(length) <= mm
            ok += int(passed)
            total += 1
            ax.scatter(x, delay, s=17 if passed else 40, color=PASS if passed else FAIL,
                       marker="o" if passed else "X", lw=0.25, edgecolors="white", zorder=3)
    ax.set(xlim=(-0.5, len(series)-0.5), ylim=(-span, span), yticks=[-ps, 0, ps])
    ax.set_xticks(range(len(series)), list(series))
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9, length=0, pad=4)
    ax.set_title(title, loc="left", fontsize=10, color=INK, pad=6)
    ax.set_title(f"{ok}/{total}", loc="right", fontsize=10, color=PASS if ok == total else FAIL,
                 weight="bold", pad=6)


def compare(cases, output):
    fig = plt.figure(figsize=(14, 14.5))
    label(fig, 0.04, 0.962, "Zynq-7020  /  DDR3 x32", 20, bold=True)
    label(fig, 0.04, 0.937, "JLC 3313   |   71 nets, 125 paths per design   |   All signal layers at the same scale", 11, MUTED)
    legend(fig, [*((c, f"Byte {i}") for i, c in enumerate(LANES[:4])), (CLOCK, "Clock and strobes"),
                 (CMD, "Command copper"), ("#ad3053", "Command guide")], 0.904)
    for i, case in enumerate(cases):
        _, r, checks, data, commands, _ = case
        left = 0.056 + i*0.316
        topology = "Fly-by" if r["topology"] == "fly_by" else "T topology"
        label(fig, left, 0.865, f"{int(r['stackup'][3:5])} layers   /   {topology}", 13, bold=True)
        label(fig, left + 0.268, 0.865, "PASS" if r["passed"] else "FAIL", 11,
              PASS if r["passed"] else FAIL, True, ha="right")
        label(fig, left, 0.841, f"{r['routing_area_mm2']:,.1f} mm² covered     {r['runtime_s']:.1f} s", 11)
        draw_guides(fig.add_axes([left-0.004, 0.561, 0.278, 0.27]), case[0], r["routing_guides"], size=54)
        draw_copper(fig.add_axes([left-0.004, 0.287, 0.278, 0.27]), case[0], case[-1], size=54)
        skew(fig.add_axes([left, 0.187, 0.268, 0.074]), data, checks, "dq_dqs", "Data vs. strobe  (ps)", 12)
        skew(fig.add_axes([left, 0.068, 0.268, 0.078]), commands, checks, "acc_ck", "Command vs. clock  (ps)", 180)
    for y, name in ((0.696, "ROUTING GUIDE"), (0.422, "ROUTED COPPER")):
        label(fig, 0.032, y, name, 10, MUTED, True, rotation=90, va="center")
    label(fig, 0.04, 0.034, "Dashed lines show planned corridors, diamonds mark junctions and solid dark lines show coupled backbones. The guides are advisory.", 9.5, MUTED)
    label(fig, 0.04, 0.019, "Counts require both length and delay to pass. Data limits are ±1.65 mm / 10 ps and command limits are ±20 mm / 125 ps. Gaps use the JLC preset.", 9.5, MUTED)
    save(fig, output / "zynq_comparison.png")


def detail(case, output):
    _, r, checks, _, commands, _ = case
    fig = plt.figure(figsize=(16, 8.1))
    label(fig, 0.033, 0.934, "Four-layer command routing  /  Zynq-7020", 18, bold=True)
    label(fig, 0.033, 0.891, f"{r['stackup']}   |   T topology   |   Component-side view   |   Dashed lines show planned corridors and solid dark lines show coupled backbones", 11, MUTED)
    draw_guides(fig.add_axes([0.01, 0.125, 0.32, 0.695]), case[0], r["routing_guides"])
    label(fig, 0.033, 0.833, "Routing guide", 12, bold=True)
    for i, layer in enumerate(("F.Cu", "B.Cu")):
        x = 0.34 + 0.33*i
        label(fig, x+0.015, 0.833, layer, 12, bold=True)
        draw_copper(fig.add_axes([x, 0.125, 0.32, 0.695]), case[0], case[-1], side=layer, highlight=SPOT)
    legend(fig, [("#ad3053", "Command guide"), (SPOT["DDR_A11"], "A11"), (SPOT["DDR_A9"], "A9"), (SPOT["DDR_RAS_B"], "RAS"), ("#179b8f", "CK pair"), ("#466076", "Other DDR signals")], 0.077)
    details = []
    for net, ref in (("DDR_A11", "U3"), ("DDR_A9", "U3"), ("DDR_RAS_B", "U2")):
        ps, mm = commands[ref][net]
        details.append(f"{net[4:].removesuffix('_B')} at {ref}   {mm:+.2f} mm  /  {ps:+.2f} ps")
    label(fig, 0.5, 0.022, "     ".join(details + ["Limits   ±20 mm  /  ±125 ps"]), 10.0,
          FAIL if not checks["acc_ck_ps"]["passed"] else INK, ha="center")
    save(fig, output / "zynq_4layer_copper.png")


def transfer(output):
    source = ROOT / "benchmarks/area_policy"
    aligned = json.loads((source / "transfer.json").read_text(encoding="utf-8"))
    shuffled = json.loads((source / "holdout" / "shuffled.json").read_text(encoding="utf-8"))
    retried = json.loads((source / "holdout" / "retry.json").read_text(encoding="utf-8"))
    if shuffled.keys() != retried.keys():
        raise ValueError("Use the same shuffled maps for policy and retry results")
    common = {k: v for k, v in aligned.items() if v["baseline"]["passed"] and v["policy"]["passed"]}
    total = {arm: sum(c[arm]["routing_area_mm2"] for c in common.values()) for arm in ("baseline", "policy")}
    change = 100 * (total["policy"] / total["baseline"] - 1)
    fig, (ax, bars) = plt.subplots(1, 2, figsize=(13, 6.8))
    fig.subplots_adjust(left=0.11, right=0.965, top=0.74, bottom=0.20, wspace=0.34)
    label(fig, 0.04, 0.923, "Area policy on unseen package layouts", 18, bold=True)
    label(fig, 0.04, 0.87, "JLC 3313   |   Same input placement and constraints for each policy and fixed-settings pair", 11, MUTED)
    ax.set_title(f"Covered area change   {change:+.2f}% overall", loc="left", fontsize=12, pad=19,
                 weight="bold", color=INK)
    names = []
    ax.axvline(0, lw=0.95, color=MUTED)
    for i, (key, case) in enumerate(common.items()):
        stack, name = key.split("_")
        bank = "Matrix" if name.startswith("matrix") else "Row"
        width = name.removeprefix(bank.lower())
        names.append(f"{stack[1:]}L   {bank} x{width}")
        diff = 100 * (case["policy"]["routing_area_mm2"] / case["baseline"]["routing_area_mm2"] - 1)
        color = PASS if diff < 0 else "#bd5625"
        ax.barh(i, diff, height=0.57, color=color)
        ax.text(diff + (0.21 if diff >= 0 else -0.21), i, f"{diff:+.1f}%", va="center",
                ha="left" if diff >= 0 else "right", fontsize=9, color=color)
        if i and names[i][:2] != names[i-1][:2]:
            ax.axhline(i - 0.5, lw=0.7, color=LINE)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlim(-10.5, 10.5)
    ax.set_xticks([-10, -5, 0, 5, 10], ["−10%", "−5%", "0", "+5%", "+10%"])
    bars.set_title("Shuffled maps passing all checks", loc="left", fontsize=12, pad=19,
                   weight="bold", color=INK)
    series = ((shuffled, "baseline", "#879bae", "Fixed"),
              (shuffled, "policy", "#2668a2", "Learned"),
              (retried, "policy", PASS, "With retries"))
    for j, (cases, key, color, title) in enumerate(series):
        total = sum(v[key]["passed"] for v in cases.values())
        for i, layer in enumerate((4, 6, 8)):
            group = [v[key] for k, v in cases.items() if k.startswith(f"JLC0{layer}")]
            count = sum(v["passed"] for v in group)
            x = i + (j-1)*0.263
            bars.bar(x, count, color=color, width=0.222,
                     label=f"{title}  {total}/{len(cases)}" if i == 0 else None)
            bars.text(x, count+0.1, f"{count}/{len(group)}", ha="center", color=INK, fontsize=10)
    bars.set_xticks(range(3), ["4 layers", "6 layers", "8 layers"])
    bars.set(ylim=(0, 7.8), yticks=[0, 2, 4, 6])
    bars.legend(ncol=3, loc="upper center", frameon=False, labelcolor=INK, fontsize=9,
                handlelength=1.1, columnspacing=1.35)
    bars.set_axisbelow(True)
    bars.grid(axis="y", color=LINE, lw=0.7)
    for panel in (ax, bars):
        panel.tick_params(length=0, labelsize=9, colors=MUTED, pad=5)
        panel.spines[:].set_visible(False)
    results = [v["policy"] for v in retried.values()]
    fast = sum(c["passed"] and c["runtime_s"] < 60 for c in results)
    slowest = max(c["runtime_s"] for c in results)
    label(fig, 0.04, 0.091, f"Area compares {len(common)} aligned layouts passing both settings. Negative values mean less area. Shuffled maps use two held-out seeds per width and stackup.", 9.5, MUTED)
    label(fig, 0.04, 0.051, f"With retries, {fast}/{len(results)} passed in under 60 s. The longest serial run took {slowest:.2f} s including verification. Each search stopped at its first pass.", 9.5, MUTED)
    save(fig, output / "policy_transfer.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/figures")
    args = parser.parse_args()
    paths = [ROOT / "examples/verified/zynq_4layer.json",
             ROOT / "examples/verified/zynq_6layer.json", ROOT / "examples/verified/zynq_8layer.json"]
    cases = [read_case(p) for p in paths]
    compare(cases, args.output)
    detail(cases[0], args.output)
    transfer(args.output)
    for name in ("custom_4layer", "single_6layer", "shuffled_4layer"):
        report = RouteReport.load(ROOT / "examples/verified" / (name + ".json"))
        plot_ddr(report, args.output / (name + ".png"))


if __name__ == "__main__":
    main()
