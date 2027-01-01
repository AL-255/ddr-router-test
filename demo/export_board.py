"""Generate the browser scenarios from the project's KiCad pad maps."""

import json
from pathlib import Path

from ddr_router import MemoryInterface
from ddr_router.api import _prepare

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parent / "examples"


def export(key):
    if key == "zynq":
        spec, cfg, board = _prepare(
            EXAMPLES / "experimental/zynq_4layer_placed.kicad_pcb",
            EXAMPLES / "interfaces/zynq_4layer.yaml",
        )
        action = json.loads((EXAMPLES / "verified/zynq_4layer.json").read_text())["action"]
    elif key == "kintex":
        _, cfg, board = _prepare(EXAMPLES / "kintex7_7k325t_4x_ddr3_unrouted.kicad_pcb", None)
        spec = MemoryInterface.from_board(board, stackup=cfg.stackup.preset, topology="t_topology")
        action = dict(native_seed=1, via_cost=300, spread_cost=2, ortho_layer_bias=0,
                      open_r2=4, exact_data_vias=2)
    else:
        raise ValueError(key)
    groups = [
        dict(key=f"byte{i}", name=f"Byte lane {i}", kind="byte", refs=[lane.memory],
             nets=lane.dq + [lane.dm, lane.dqs.pos, lane.dqs.neg])
        for i, lane in enumerate(spec.lanes)
    ]
    addr = [s for s in spec.commands if s.startswith(("DDR_A", "DDR_BA"))]
    groups.extend([
        dict(key="address", name="Address", nets=addr, kind="bus", refs=spec.memories),
        dict(key="control", name="Command & control", kind="bus", refs=spec.memories,
             nets=[s for s in spec.commands if s not in addr] + spec.resets),
        dict(key="clock", name="Clock", kind="clock", refs=spec.memories,
             nets=[spec.clock.pos, spec.clock.neg]),
    ])
    names = [name for group in groups for name in group["nets"]]
    assert len(set(names)) == len(names) == (71 if key == 'zynq' else 115)
    left, top, right, bottom = board.outline.bounds
    rotate = key == "zynq"
    width, height = right-left, bottom-top
    if rotate:
        width, height = height, width
    edge = bottom
    chips = []
    for ref in [spec.controller, *spec.memories]:
        fp = board.footprints[ref]
        left, top, right, bottom = fp.courtyard.bounds
        # KiCad angles are counterclockwise. Show the Zynq layout in landscape.
        quarter = int(((90 if rotate else 0) - fp.rotation_deg) % 360 // 90)
        x, y = fp.pos.as_tuple()
        w, h = right - left, bottom - top
        if rotate:
            x, y = edge-y, x
            w, h = h, w
        if quarter % 2:
            w, h = h, w
        pads = [[p.number, *p.local_pos.as_tuple(), p.size_mm[0],
                 p.net_name if p.net_name in names else None] for p in fp.pads]
        chips.append(dict(ref=ref, part=fp.value, x=round(x, 4),
                          y=round(y, 4), q=quarter, w=round(w, 4), h=round(h, 4), pads=pads))
    for group in groups:
        for name in group["nets"]:
            refs = [chip["ref"] for chip in chips for pad in chip["pads"] if pad[-1] == name]
            assert refs == [spec.controller, *group["refs"]], (name, refs)
    return dict(scenario=key, width=width, height=height, stackup=cfg.stackup.preset, chips=chips,
                resets=spec.resets,
                groups=groups, action={k: action[k] for k in (
                    "native_seed", "via_cost", "spread_cost", "ortho_layer_bias", "open_r2",
                    "exact_data_vias")}, limits=spec.limits.model_dump())


if __name__ == "__main__":
    for key in ("zynq", "kintex"):
        (HERE / f"{key}.json").write_text(json.dumps(export(key), separators=(",", ":")) + "\n")
