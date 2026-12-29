"""Shared synthetic KiCad 10 .kicad_pcb fixtures for ddr_router tests."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple


def make_synthetic_ddr_pcb(
    *,
    extra_segments: Optional[List[str]] = None,
    extra_vias: Optional[List[str]] = None,
    extra_footprints: Optional[List[str]] = None,
    include_zones: bool = True,
) -> str:
    """Build a valid KiCad 10 4-layer .kicad_pcb string with 0.8mm BGAs and DDR nets.

    Layout:
      - Board outline: 80mm x 60mm
      - U1 (6x6 0.8mm BGA) at (40, 44), rotated 270 deg
      - U2 (4x4 0.8mm BGA) at (24, 20), rotated 180 deg
      - U3 (4x4 0.8mm BGA) at (56, 20), rotated 180 deg
      - R_VTT1, R_VTT2, R_VTT3 (0402 VTT resistors) near U3
      - C1 (0402 decoupling cap GND <-> VDD_DDR) at (30, 32)
      - Zones: In1.Cu solid GND, In2.Cu VDD_DDR (X in [2, 62]) + VTT island (X in [64, 78])
    """
    nets: List[Tuple[int, str]] = [
        (0, ""),
        (1, "GND"),
        (2, "VDD_DDR"),
        (3, "VTT"),
        (4, "DDR_CK_P"),
        (5, "DDR_CK_N"),
        (6, "DDR_A0"),
        (7, "DDR_A1"),
        (8, "DDR_DQS0_P"),
        (9, "DDR_DQS0_N"),
        (10, "DDR_DQ0"),
        (11, "DDR_DQ1"),
        (12, "DDR_DM0"),
        (13, "DDR_DQS2_P"),
        (14, "DDR_DQS2_N"),
        (15, "DDR_DQ16"),
        (16, "DDR_DRST_B"),
    ]
    net_by_name = {name: nid for nid, name in nets}

    def _bga_pads(rows: int, cols: int, pitch: float, pin_nets: Dict[Tuple[int, int], str]) -> str:
        lines: List[str] = []
        ox = -0.5 * (cols - 1) * pitch
        oy = -0.5 * (rows - 1) * pitch
        row_letters = "ABCDEFGHJKLMNPRT"
        for r in range(rows):
            for c in range(cols):
                lx = ox + c * pitch
                ly = oy + r * pitch
                pnum = f"{row_letters[r]}{c + 1}"
                nname = pin_nets.get((r, c), "GND")
                nid = net_by_name[nname]
                lines.append(
                    f'\t\t(pad "{pnum}" smd circle (at {lx:.3f} {ly:.3f}) '
                    f'(size 0.38 0.38) (layers "F.Cu" "F.Mask") (net {nid} "{nname}"))'
                )
        return "\n".join(lines)

    u1_nets = {
        (0, 0): "DDR_DQ0",
        (0, 1): "DDR_DQ1",
        (0, 2): "DDR_DM0",
        (0, 3): "DDR_DQS0_P",
        (0, 4): "DDR_DQS0_N",
        (1, 0): "DDR_A0",
        (1, 1): "DDR_A1",
        (1, 2): "DDR_CK_P",
        (1, 3): "DDR_CK_N",
        (1, 4): "DDR_DRST_B",
        (2, 0): "DDR_DQ16",
        (2, 1): "DDR_DQS2_P",
        (2, 2): "DDR_DQS2_N",
        (3, 0): "VDD_DDR",
    }
    u2_nets = {
        (0, 0): "DDR_DQ0",
        (0, 1): "DDR_DQ1",
        (0, 2): "DDR_DM0",
        (0, 3): "DDR_DQS0_P",
        (1, 3): "DDR_DQS0_N",
        (3, 0): "DDR_A0",
        (3, 1): "DDR_A1",
        (3, 2): "DDR_CK_P",
        (3, 3): "DDR_CK_N",
        (2, 0): "DDR_DRST_B",
        (2, 2): "VDD_DDR",
    }
    u3_nets = {
        (0, 0): "DDR_DQ16",
        (0, 1): "DDR_DQS2_P",
        (0, 2): "DDR_DQS2_N",
        (3, 0): "DDR_A0",
        (3, 1): "DDR_A1",
        (3, 2): "DDR_CK_P",
        (3, 3): "DDR_CK_N",
        (2, 0): "DDR_DRST_B",
        (2, 2): "VDD_DDR",
    }

    net_lines = "\n".join(f'\t(net {nid} "{name}")' for nid, name in nets)
    seg_block = "\n".join(f"\t{s}" for s in (extra_segments or []))
    via_block = "\n".join(f"\t{v}" for v in (extra_vias or []))
    fp_extra = "\n".join(extra_footprints or [])

    zone_block = ""
    if include_zones:
        zone_block = """
	(zone (net 1) (net_name "GND") (layer "In1.Cu") (uuid "10000000-0000-0000-0000-000000000001")
		(connect_pads (clearance 0.25))
		(min_thickness 0.2)
		(fill yes (thermal_gap 0.3) (thermal_bridge_width 0.3))
		(polygon (pts (xy 1 1) (xy 79 1) (xy 79 59) (xy 1 59)))
	)
	(zone (net 2) (net_name "VDD_DDR") (layer "In2.Cu") (uuid "10000000-0000-0000-0000-000000000002")
		(connect_pads (clearance 0.25))
		(min_thickness 0.2)
		(fill yes (thermal_gap 0.3) (thermal_bridge_width 0.3))
		(polygon (pts (xy 1 1) (xy 62 1) (xy 62 59) (xy 1 59)))
	)
	(zone (net 3) (net_name "VTT") (layer "In2.Cu") (uuid "10000000-0000-0000-0000-000000000003")
		(connect_pads (clearance 0.25))
		(min_thickness 0.2)
		(fill yes (thermal_gap 0.3) (thermal_bridge_width 0.3))
		(polygon (pts (xy 64 1) (xy 79 1) (xy 79 59) (xy 64 59)))
	)
"""

    return f"""(kicad_pcb
	(version 20241229)
	(generator "ddr_router_test")
	(generator_version "0.1")
	(general (thickness 1.6))
	(paper "A4")
	(layers
		(0 "F.Cu" signal)
		(1 "In1.Cu" power)
		(2 "In2.Cu" power)
		(31 "B.Cu" signal)
		(36 "B.SilkS" user "B.Silkscreen")
		(37 "F.SilkS" user "F.Silkscreen")
		(38 "B.Mask" user)
		(39 "F.Mask" user)
		(44 "Edge.Cuts" user)
		(46 "B.CrtYd" user "B.Courtyard")
		(47 "F.CrtYd" user "F.Courtyard")
	)
	(setup
		(pad_to_mask_clearance 0.05)
	)
{net_lines}
	(gr_rect (start 0 0) (end 80 60) (stroke (width 0.1) (type default)) (fill none) (layer "Edge.Cuts"))
	(footprint "Package_BGA:Test_6x6_P0.8mm"
		(layer "F.Cu")
		(at 40 44 270)
		(property "Reference" "U1" (at 0 -4 0) (layer "F.SilkS"))
		(property "Value" "XC7Z020-CLG400" (at 0 4 0) (layer "F.SilkS"))
		(fp_rect (start -2.5 -2.5) (end 2.5 2.5) (stroke (width 0.05) (type solid)) (fill none) (layer "F.CrtYd"))
{_bga_pads(6, 6, 0.80, u1_nets)}
	)
	(footprint "Package_BGA:Test_4x4_P0.8mm"
		(layer "F.Cu")
		(at 24 20 180)
		(property "Reference" "U2" (at 0 -3 0) (layer "F.SilkS"))
		(property "Value" "MT41K256M16TW-107" (at 0 3 0) (layer "F.SilkS"))
		(fp_rect (start -1.7 -1.7) (end 1.7 1.7) (stroke (width 0.05) (type solid)) (fill none) (layer "F.CrtYd"))
{_bga_pads(4, 4, 0.80, u2_nets)}
	)
	(footprint "Package_BGA:Test_4x4_P0.8mm"
		(layer "F.Cu")
		(at 56 20 180)
		(property "Reference" "U3" (at 0 -3 0) (layer "F.SilkS"))
		(property "Value" "MT41K256M16TW-107" (at 0 3 0) (layer "F.SilkS"))
		(fp_rect (start -1.7 -1.7) (end 1.7 1.7) (stroke (width 0.05) (type solid)) (fill none) (layer "F.CrtYd"))
{_bga_pads(4, 4, 0.80, u3_nets)}
	)
	(footprint "Resistor_SMD:R_0402"
		(layer "F.Cu")
		(at 63 18 0)
		(property "Reference" "R_VTT1" (at 0 -1 0) (layer "F.SilkS"))
		(property "Value" "49.9" (at 0 1 0) (layer "F.SilkS"))
		(pad "1" smd rect (at -0.5 0) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 6 "DDR_A0"))
		(pad "2" smd rect (at 0.5 0) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 3 "VTT"))
	)
	(footprint "Resistor_SMD:R_0402"
		(layer "F.Cu")
		(at 63 20 0)
		(property "Reference" "R_VTT2" (at 0 -1 0) (layer "F.SilkS"))
		(property "Value" "49.9" (at 0 1 0) (layer "F.SilkS"))
		(pad "1" smd rect (at -0.5 0) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 4 "DDR_CK_P"))
		(pad "2" smd rect (at 0.5 0) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 3 "VTT"))
	)
	(footprint "Capacitor_SMD:C_0402"
		(layer "F.Cu")
		(at 30 32 0)
		(property "Reference" "C1" (at 0 -1 0) (layer "F.SilkS"))
		(property "Value" "100nF" (at 0 1 0) (layer "F.SilkS"))
		(pad "1" smd rect (at -0.5 0) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 2 "VDD_DDR"))
		(pad "2" smd rect (at 0.5 0) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 1 "GND"))
	)
{fp_extra}
{seg_block}
{via_block}
{zone_block}
)
"""
