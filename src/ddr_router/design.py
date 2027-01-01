"""Construct a netlisted KiCad DDR breakout from user-supplied pad maps."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Literal

import yaml
from pydantic import Field, model_validator

from .api import RouteReport, route_ddr
from .config.presets import build_preset_config
from .interface import MemoryInterface, _Spec
from .io.kicad_reader import read_kicad_pcb
from .io.kicad_stackup import layers_sexp, stackup_sexp
from .io.kicad_writer import deterministic_uuid
from .io.sexp_codec import Symbol as S, dumps_sexp
from .rl_planner.area_policy import AreaPolicy


class Ball(_Spec):
    """An individual ball, relative to the unrotated package center."""

    xy_mm: tuple[float, float]
    net: str | None = None
    diameter_mm: float | None = Field(None, gt=0)


class Package(_Spec):
    """BGA pad map. A null grid entry omits a ball. A dash means an unused pad."""

    value: str
    body_mm: tuple[float, float]
    diameter_mm: float = Field(0.38, gt=0)
    pitch_mm: float = Field(0.8, gt=0)
    rows: dict[str, list[str | None]] = Field(default_factory=dict)
    balls: dict[str, Ball] = Field(default_factory=dict)
    at_mm: tuple[float, float] | None = None
    rotation_deg: Literal[0, 90, 180, 270] = 0

    @property
    def size(self) -> tuple[float, float]:
        return self.body_mm[::-1] if self.rotation_deg % 180 else self.body_mm

    @model_validator(mode="after")
    def _pad_bounds(self) -> Package:
        if bool(self.rows) == bool(self.balls):
            raise ValueError("Supply either rows or balls for each package")
        if self.rows and len({len(row) for row in self.rows.values()}) != 1:
            raise ValueError("Pad grid rows need equal lengths. Use null for missing balls.")
        pads = self.pad_map()
        if not pads or min(self.body_mm) <= 0:
            raise ValueError("Expected nonempty pad map and positive package size")
        seen = set()
        for pin, pad in pads.items():
            radius = (pad.diameter_mm or self.diameter_mm) / 2
            if any(abs(x) + radius > side / 2 + 1e-6 for x, side in zip(pad.xy_mm, self.body_mm)):
                raise ValueError(f"Ball {pin} is outside the package")
            if pad.xy_mm in seen:
                raise ValueError(f"Duplicate ball position at {pin}")
            seen.add(pad.xy_mm)
        return self

    def pad_map(self) -> dict[str, Ball]:
        if self.balls:
            return self.balls
        result = {}
        for r, (label, row) in enumerate(self.rows.items()):
            y = (r - (len(self.rows) - 1) / 2) * self.pitch_mm
            for col, net in enumerate(row):
                if net is None:
                    continue
                x = (col - (len(row) - 1) / 2) * self.pitch_mm
                number = f"{label}{col + 1}"
                if number in result:
                    raise ValueError(f"Duplicate pad number {number}")
                result[number] = Ball(xy_mm=(round(x, 6), round(y, 6)), net=None if net == "-" else net)
        return result


class MemoryDesign(_Spec):
    """A rectangular breakout, with fixed placement or an automatically sized memory row."""

    interface: MemoryInterface
    packages: dict[str, Package]
    board_mm: tuple[float, float] | None = None
    edge_mm: float = Field(2.5, ge=0.5)
    channel_mm: float = Field(5.0, ge=0.5)
    memory_gap_mm: float = Field(1.5, ge=0.5)

    @classmethod
    def load(cls, path: str | Path) -> MemoryDesign:
        return cls.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))

    @model_validator(mode="after")
    def _layout(self) -> MemoryDesign:
        refs = {self.interface.controller, *self.interface.memories}
        if set(self.packages) != refs:
            raise ValueError(f"Expected package maps for {sorted(refs)}")
        placed = sum(p.at_mm is not None for p in self.packages.values())
        if placed not in (0, len(self.packages)):
            raise ValueError("Specify positions for every package or leave placement automatic")
        if placed and not self.board_mm:
            raise ValueError("Fixed package positions require board_mm")
        self.placement()
        return self

    def placement(self):
        ctrl = self.interface.controller
        memories = self.interface.memories
        sizes = {ref: pkg.size for ref, pkg in self.packages.items()}
        if self.packages[ctrl].at_mm is not None:
            board = self.board_mm
            positions = {r: pkg.at_mm for r, pkg in self.packages.items()}
        else:
            row = sum(sizes[r][0] for r in memories) + (len(memories) - 1) * self.memory_gap_mm
            height = max(sizes[r][1] for r in memories)
            width = max(row, sizes[ctrl][0])
            required = (width + 2 * self.edge_mm,
                        height + sizes[ctrl][1] + self.channel_mm + 2 * self.edge_mm)
            board = self.board_mm or tuple(round(x, 5) for x in required)
            if any(x < y - 1e-6 for x, y in zip(board, required)):
                raise ValueError(f"Board is too small for auto placement. Need {required} mm")
            left = (board[0] - row) / 2
            top = (board[1] - required[1]) / 2 + self.edge_mm
            positions = {ctrl: (board[0] / 2, top + height + self.channel_mm + sizes[ctrl][1] / 2)}
            for ref in memories:
                w, h = sizes[ref]
                positions[ref] = left + w / 2, top + height - h / 2
                left += w + self.memory_gap_mm
        for ref, pos in positions.items():
            if any(x - w / 2 < 0.5 - 1e-6 or x + w / 2 > bound - 0.5 + 1e-6
                   for x, w, bound in zip(pos, sizes[ref], board)):
                raise ValueError(f"{ref} is too close to or outside the board edge")
            for other, dest in positions.items():
                if other != ref and all(abs(a - b) < (u + v) / 2 + 0.49999
                                        for a, b, u, v in zip(pos, dest, sizes[ref], sizes[other])):
                    raise ValueError(f"Overlapping package courtyards at {ref} and {other}")
        return board, positions

    def _board_text(self) -> str:
        dims, positions = self.placement()
        stack = build_preset_config(self.interface.stackup).stackup
        count = len(stack.signal_layers) + len(stack.plane_layers)
        layers = layers_sexp(count)
        layers.extend([[34, "B.Paste", S("user")], [35, "F.Paste", S("user")]])
        ast = [S("kicad_pcb"), [S("version"), 20241229], [S("generator"), "ddr_router"],
               [S("general"), [S("thickness"), stack.board_thickness_mm]], [S("paper"), "A4"],
               layers, [S("setup"), stackup_sexp(stack.preset), [S("pad_to_mask_clearance"), 0.04]]]
        maps = {r: p.pad_map() for r, p in self.packages.items()}
        names = {b.net for balls in maps.values() for b in balls.values() if b.net}
        names.update(plane.net for plane in stack.plane_layers.values())
        nets = {name: i for i, name in enumerate(["", *sorted(names)])}
        ast.extend([[S("net"), i, name] for name, i in nets.items()])

        def uuid(key):
            return [S("uuid"), deterministic_uuid(f"memory_board:{key}")]

        def stroke(width):
            return [S("stroke"), [S("width"), width], [S("type"), S("solid")]]

        ast.append([S("gr_rect"), [S("start"), 0, 0], [S("end"), *dims], stroke(0.05),
                    [S("fill"), S("none")], [S("layer"), "Edge.Cuts"], uuid("edge")])
        for ref, pkg in self.packages.items():
            rot = pkg.rotation_deg
            fp = [S("footprint"), "DDR_Router:BGA_" + ref, [S("layer"), "F.Cu"],
                  uuid(ref), [S("at"), *[round(x, 6) for x in positions[ref]], rot],
                  [S("attr"), S("smd")]]
            for field, value, y in (("Reference", ref, -0.5), ("Value", pkg.value, 0.5)):
                fp.append([S("property"), field, value, [S("at"), 0, y, rot], [S("layer"), "F.Fab"],
                           [S("effects"), [S("font"), [S("size"), 0.7, 0.7], [S("thickness"), 0.1]]],
                           uuid(f"{ref}:{field}")])
            for layer, border in (("F.Fab", 0), ("F.CrtYd", 0.25)):
                x, y = (round(d / 2 + border, 6) for d in pkg.body_mm)
                fp.append([S("fp_rect"), [S("start"), -x, -y], [S("end"), x, y],
                           stroke(0.05), [S("fill"), S("no")], [S("layer"), layer],
                           uuid(f"{ref}:{layer}")])
            for pin, ball in maps[ref].items():
                size = ball.diameter_mm or pkg.diameter_mm
                name = ball.net or ""
                fp.append([S("pad"), pin, S("smd"), S("circle"), [S("at"), *ball.xy_mm, rot],
                           [S("size"), size, size], [S("property"), S("pad_prop_bga")],
                           [S("layers"), "F.Cu", "F.Mask", "F.Paste"],
                           [S("net"), nets[name], name], uuid(f"{ref}:pad:{pin}")])
            ast.append(fp)
        w, h = dims
        for layer, plane in stack.plane_layers.items():
            ast.append([S("zone"), [S("net"), nets[plane.net]], [S("net_name"), plane.net],
                        [S("layer"), layer], uuid(f"plane:{layer}"),
                        [S("hatch"), S("edge"), 0.5], [S("connect_pads"), [S("clearance"), 0.15]],
                        [S("min_thickness"), 0.15],
                        [S("fill"), S("yes"), [S("thermal_gap"), 0.2], [S("thermal_bridge_width"), 0.2]],
                        [S("polygon"), [S("pts"), [S("xy"), 0, 0], [S("xy"), w, 0],
                                        [S("xy"), w, h], [S("xy"), 0, h]]]])
        return dumps_sexp(ast) + "\n"

    def write_pcb(self, output: str | Path) -> Path:
        """Write an unrouted interface and its KiCad project design rules."""
        path = Path(output)
        if path.suffix != ".kicad_pcb":
            raise ValueError("Expected a .kicad_pcb output path")
        text = self._board_text()
        with tempfile.TemporaryDirectory(prefix="ddr_validate_") as tmp:
            raw = Path(tmp) / "design.kicad_pcb"
            raw.write_text(text, encoding="utf-8")
            cfg = self.interface.bind(read_kicad_pcb(raw))
        mfg = cfg.manufacturing
        rules = {"min_clearance": mfg.min_clearance_mm,
                 "min_track_width": mfg.min_trace_width_mm,
                 "min_via_diameter": mfg.min_via_pad_mm,
                 "min_through_hole_diameter": mfg.min_via_drill_mm,
                 "min_via_annular_width": 0.075,
                 "min_copper_edge_clearance": 0.3, "min_hole_clearance": 0.2}
        default = {"name": "Default", "clearance": mfg.min_clearance_mm,
                   "track_width": cfg.se_width(), "via_diameter": mfg.min_via_pad_mm,
                   "via_drill": mfg.min_via_drill_mm, "diff_pair_width": cfg.diff_width(),
                   "diff_pair_gap": cfg.diff_gap()}
        pro = {"board": {"design_settings": {"rules": rules}}, "net_settings": {"classes": [default]}}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        path.with_suffix(".kicad_pro").write_text(json.dumps(pro, indent=2) + "\n", encoding="utf-8")
        return path


def route_design(
    design: MemoryDesign | str | Path, output: str | Path, *,
    policy: AreaPolicy | None = None, portfolio: int = 1,
    native_timeout_s: float = 120.0, kicad_cli: Path | None = None,
) -> RouteReport:
    """Generate a breakout, select a policy action, route and verify in one call."""
    start = perf_counter()
    if not isinstance(design, MemoryDesign):
        design = MemoryDesign.load(design)
    with tempfile.TemporaryDirectory(prefix="ddr_design_") as tmp:
        pcb = design.write_pcb(Path(tmp) / "placed.kicad_pcb")
        report = route_ddr(pcb, output, interface=design.interface, policy=policy, portfolio=portfolio,
                           native_timeout_s=native_timeout_s, kicad_cli=kicad_cli)
    report.runtime_s = perf_counter() - start
    return report
