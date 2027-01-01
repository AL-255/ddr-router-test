"""Guide and copper views for one routed memory interface."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon, Rectangle

from .api import InterfaceInput, RouteReport, _prepare
from .eval.routing_density import evaluate_routing_density

INK, MUTED, LINE = "#112e41", "#4c6476", "#cfdae1"
PASS, FAIL = "#08775a", "#c73225"
LANES = ("#008786", "#2571c7", "#9344af", "#db7016", "#677925", "#b53267", "#6250be", "#357996")
CMD, CLOCK = "#79869a", "#152339"


def _group_color(board, name):
    nid = board.net_name_to_id[name]
    for i, lane in board.ddr_groups.byte_lanes.items():
        if nid in lane.all_net_ids:
            return LANES[i % len(LANES)]
    return "#ad3053"


def draw_guides(ax, board, plan, *, size=None):
    x0, y0, x1, y1 = board.outline.bounds
    cx, cy = (x0+x1)/2, (y0+y1)/2
    size = size or max(x1-x0, y1-y0) + 1.2
    ax.set(xlim=(cx-size/2, cx+size/2), ylim=(cy+size/2, cy-size/2), aspect="equal")
    ax.axis("off")
    outline = ax.fill(*board.outline.exterior.xy, color="#f7f9fb", ec=MUTED, lw=0.65)[0]
    nets = set(board.ddr_groups.all_ddr_net_ids)
    dense = len(plan.get("channels", ())) > 500
    ax.add_collection(LineCollection(
        [(s.start.as_tuple(), s.end.as_tuple()) for s in board.segments if s.net_id in nets],
        color="#d4dfe7", linewidths=0.33, zorder=1.5,
    ))
    for ref, fp in board.footprints.items():
        if len(fp.pads) < 4 or not any(p.net_id in nets for p in fp.pads):
            continue
        pads = [p.pos.as_tuple() for p in fp.pads]
        x, y = np.mean(pads, axis=0)
        if plan.get("channels"):
            # Leave the breakouts and the ends of coupled pairs visible.
            if dense or abs(y - cy) >= abs(x - cx):
                edge = min if y < cy else max
                y = edge(p[1] for p in pads) + (-1 if y < cy else 1) * size * 0.04
            else:
                edge = min if x < cx else max
                x = edge(p[0] for p in pads) + (-1 if x < cx else 1) * size * 0.065
        ax.scatter(*zip(*pads), s=2, color="#b2c5d2", linewidths=0)
        ax.text(x, y, ref, color=MUTED, backgroundcolor="#f7f9fb", ha="center", va="center",
                fontsize=8, weight="bold", zorder=7 if dense else 2)
    pts_per_mm = ax.get_position().width * ax.figure.get_figwidth() * 72 / size
    for guide in plan["requested"]:
        left, top, right, bottom = guide["bounds_mm"]
        ax.add_patch(Rectangle((left, top), right-left, bottom-top, edgecolor="#c33142",
                               ls=":", lw=1.5, fill=False, zorder=4))
    for c in plan["sketch"]:
        is_byte = c["group"].startswith("BYTE")
        color = LANES[int(c["group"][4:]) % len(LANES)] if is_byte else "#ad3053"
        x, y = zip(*c["centerline_mm"])
        line = ax.plot(x, y, lw=pts_per_mm*c["width_mm"], color=color, alpha=0.10 if is_byte else 0.035,
                       solid_capstyle="butt", zorder=2)[0]
        line.set_clip_path(outline)
        ax.plot(x, y, lw=1.65, color=color, ls=(0, (3.5, 1.5)), zorder=5)
        ax.scatter([x[0], x[-1]], [y[0], y[-1]], s=8, color=color, lw=0, zorder=6)
        if c["junction_mm"]:
            ax.scatter(*c["junction_mm"], marker="D", s=21, color=color,
                       edgecolor="white", lw=0.5, zorder=6)
    if plan.get("channels"):
        ax.add_collection(LineCollection(
            [(a, b) for _, _, a, b in plan["channels"]],
            colors=[_group_color(board, net) for net, _, _, _ in plan["channels"]],
            linestyles="dashed", linewidths=min(.65, .11*pts_per_mm) if dense else 1.4, zorder=3,
        ))
    if plan["backbone"]:
        ax.add_collection(LineCollection(
            [(a, b) for _, _, a, b in plan["backbone"]], color=CLOCK, linewidths=0.65, zorder=4,
        ))


def draw_copper(ax, board, density, *, size=None, side=None, highlight=None):
    highlight = highlight or {}
    groups = board.ddr_groups
    x0, y0, x1, y1 = board.outline.bounds
    cx, cy = (x0+x1)/2, (y0+y1)/2
    size = size or max(x1-x0, y1-y0) + 1.2
    ax.set(xlim=(cx-size/2, cx+size/2), ylim=(cy+size/2, cy-size/2), aspect="equal")
    ax.axis("off")
    bg = "#102336" if side else "#f7f9fb"
    ax.fill(*board.outline.exterior.xy, color=bg, ec=MUTED, lw=0.65)
    nets = set(groups.all_ddr_net_ids)
    if side:
        colors = {n: highlight.get(board.nets[n].name, "#466076") for n in nets}
    else:
        for ring in density.alpha_outline.rings:
            ax.fill(*zip(*ring), color="#e7eef5", ec="#8398ab", ls="--", lw=0.65)
        colors = {n: CLOCK if groups.get(n).signal_class.is_differential else CMD for n in nets}
        for i, lane in groups.byte_lanes.items():
            for n in [*lane.dq_net_ids, lane.dm_net_id]:
                colors[n] = LANES[i % len(LANES)]
    pads = [p for fp in board.footprints.values() for p in fp.pads
            if not side or side in p.layers or "*.Cu" in p.layers]
    ax.add_collection(PatchCollection([Polygon(p.to_copper_polygon().exterior.coords) for p in pads],
                                     color="#627b8d" if side else "#aebdcc", lw=0, zorder=1.5))
    tracks = [s for s in board.segments if s.net_id in nets and (not side or s.layer == side)]
    tracks.sort(key=lambda s: (colors[s.net_id] != CMD, colors[s.net_id] == CLOCK)
                if not side else board.nets[s.net_id].name in highlight)
    pts_per_mm = ax.get_position().width * ax.figure.get_figwidth() * 72 / size
    ax.add_collection(LineCollection(
        [(s.start.as_tuple(), s.end.as_tuple()) for s in tracks],
        colors=[colors[s.net_id] for s in tracks], capstyle="round",
        linewidths=[max(0.5, s.width_mm * pts_per_mm) for s in tracks], zorder=2,
    ))
    vias = [v for v in board.vias if v.net_id in nets]
    for drill in (False, True):
        ax.add_collection(PatchCollection(
            [Circle(v.pos.as_tuple(), (v.drill_mm if drill else v.pad_mm)/2) for v in vias],
            color=bg if drill else [colors[v.net_id] for v in vias], lw=0, zorder=3+drill,
        ))
    if side:
        for p in pads:
            if p.net_name in highlight:
                ax.add_patch(Circle(p.pos.as_tuple(), min(p.size_mm)/2, color=highlight[p.net_name], zorder=5))
    scale = 5 if x1 - x0 > 24 else 2 if x1 - x0 > 9 else 1
    x, y = x0 + size * 0.022, y1 - size * 0.022
    color = "white" if side else INK
    ax.plot([x, x + scale], [y, y], lw=2, color=color, zorder=5)
    ax.text(x + scale + 0.01 * size, y, f"{scale} mm", color=color, fontsize=8, va="center", bbox=dict(facecolor=bg, edgecolor="none", pad=0.35))


def render_report(report: RouteReport, output: str | Path, interface: InterfaceInput) -> Path:
    """Render the routing plan and the final PCB at the same physical scale."""
    _, _, board = _prepare(report.pcb, interface)
    if not report.routing_guides:
        raise ValueError("The report has no recorded routing plan")
    if board.outline is None:
        raise ValueError("A guide plot requires a board outline")
    density = evaluate_routing_density(report.pcb, board=board)
    if abs(density.routing_alpha_area_mm2 - report.routing_area_mm2) > 0.01:
        raise ValueError("The PCB routing area differs from the saved report")
    plan = report.routing_guides
    fig = Figure(figsize=(11.5, 7.4), facecolor="white")
    fig.text(0.04, 0.935, f"{report.stackup}   /   {report.topology.replace('_', ' ')}",
             fontsize=18, color=INK, weight="bold")
    fig.text(0.96, 0.935, "PASS" if report.passed else "FAIL", ha="right",
             fontsize=15, color=PASS if report.passed else FAIL, weight="bold")
    m = report.measurements()
    runtime = f"{report.runtime_s:.2f} s"
    if report.search_runtime_s is not None and report.search_attempts:
        unit = "attempt" if report.search_attempts == 1 else "attempts"
        runtime = f"{report.search_runtime_s:.2f} s total  /  {report.search_attempts} {unit}"
    fig.text(0.04, 0.886, f"{m['nets']} nets     {m['paths']} paths     "
             f"{density.routing_alpha_area_mm2:.2f} mm² covered     {runtime}",
             fontsize=11, color=MUTED)
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.035, right=0.965, top=0.815, bottom=0.14, wspace=0.06)
    draw_guides(left, board, plan)
    draw_copper(right, board, density)
    left.set_title("Routing guide", color=INK, weight="bold", pad=10, fontsize=12)
    right.set_title("Routed copper", color=INK, weight="bold", pad=10, fontsize=12)
    items = [Line2D([], [], color=c, lw=2, label=f"Byte {i}") for i, c in
             ((k, LANES[k % len(LANES)]) for k in sorted(board.ddr_groups.byte_lanes))]
    items.extend([Line2D([], [], color=CLOCK, lw=2, label="Clock and strobes"),
                  Line2D([], [], color="#ad3053", ls="--", lw=2, label="Command guide"),
                  Line2D([], [], color=CMD, lw=2, label="Commands and reset")])
    if plan["requested"]:
        layers = sorted({g["layer"] for g in plan["requested"] if g.get("layer")})
        suffix = " (" + ", ".join(layers) + ")" if layers and len(layers) <= 2 else ""
        items.append(Line2D([], [], color="#c33142", ls=":", lw=2, label="User corridor" + suffix))
    fig.legend(handles=items, loc="center", bbox_to_anchor=(0.5, 0.091),
               fontsize=9, ncol=min(7, len(items)), labelcolor=INK, frameon=False)
    message = "Dashed lines show planned channels. Solid dark lines show coupled paths."
    if any(c["junction_mm"] for c in plan["sketch"]):
        message += "   Diamonds mark junctions."
    if plan["requested"]:
        message += "   Dotted boxes show requested corridors."
    fig.text(0.5, 0.023, message, ha="center", color=MUTED, fontsize=9)
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, dpi=180)
    return output
