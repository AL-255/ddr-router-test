"""Unit and integration tests for Phase 2 multi-topology synthesis."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import pytest

from ddr_router.config import build_preset_config
from ddr_router.io import read_kicad_pcb
from ddr_router.model import BoardModel
from ddr_router.topology import synthesize_topologies


def build_realistic_zynq_2x_ddr3l_pcb(
    *,
    num_drams: int = 2,
    scramble_dq: bool = False,
    cross_u3_bytes: bool = False,
) -> str:
    """Construct a realistic 71-net KiCad 10 PCB matching the baseline physical layout.

    - Board: 110mm x 90mm, 4-layer
    - U1 (12x10 Bank 502 slice of XC7Z020-CLG400, 0.80mm pitch) at (55, 66), rot 270
    - U2, U3 (authentic 96-ball 16x9 DDR3L FBGA with empty cols 4-6, 0.80mm pitch)
      at (34, 32) and (76, 32), rot 180 (optional U4, U5 for 4-DRAM H-tree tests)
    - 26x 0402 VTT resistors (R_VTT1..26) adjacent to the last DRAM
    """
    ddr_net_names: List[str] = (
        ["DDR_CK_P", "DDR_CK_N"]
        + [f"DDR_A{i}" for i in range(15)]
        + [f"DDR_BA{i}" for i in range(3)]
        + ["DDR_RAS_B", "DDR_CAS_B", "DDR_WE_B", "DDR_CS_B", "DDR_CKE", "DDR_ODT", "DDR_DRST_B"]
    )
    for b in range(4):
        ddr_net_names.extend([f"DDR_DQS{b}_P", f"DDR_DQS{b}_N", f"DDR_DM{b}"])
        ddr_net_names.extend([f"DDR_DQ{b * 8 + k}" for k in range(8)])

    all_nets: List[Tuple[int, str]] = [(0, ""), (1, "GND"), (2, "VDD_DDR"), (3, "VTT")]
    for i, name in enumerate(ddr_net_names, start=4):
        all_nets.append((i, name))
    nid = {name: i for i, name in all_nets}

    # --- U1: 12 cols x 8 rows Bank 502 ball grid (0.80mm pitch) ---
    # Rotated 270 deg in KiCad: local +X -> world -Y (UP toward DRAMs), local +Y -> world +X (RIGHT)
    # Place 71 DDR signals across rows 0..3 (cols 0..17 -> wait: 18x5 = 90 balls!)
    u1_rows, u1_cols = 18, 5
    u1_pin_nets: Dict[Tuple[int, int], str] = {}
    # Byte 0 & 1 on left (r=0..5), ACC+CK center (r=6..11), Byte 2 & 3 right (r=12..17)
    b0_list = [f"DDR_DQ{k}" for k in range(8)] + ["DDR_DM0", "DDR_DQS0_P", "DDR_DQS0_N"]
    b1_list = [f"DDR_DQ{8 + k}" for k in range(8)] + ["DDR_DM1", "DDR_DQS1_P", "DDR_DQS1_N"]
    acc_list = (
        ["DDR_CK_P", "DDR_CK_N"]
        + [f"DDR_A{i}" for i in range(15)]
        + [f"DDR_BA{i}" for i in range(3)]
        + ["DDR_RAS_B", "DDR_CAS_B", "DDR_WE_B", "DDR_CS_B", "DDR_CKE", "DDR_ODT", "DDR_DRST_B"]
    )
    b2_list = [f"DDR_DQ{16 + k}" for k in range(8)] + ["DDR_DM2", "DDR_DQS2_P", "DDR_DQS2_N"]
    b3_list = [f"DDR_DQ{24 + k}" for k in range(8)] + ["DDR_DM3", "DDR_DQS3_P", "DDR_DQS3_N"]

    def _fill_block(r_start: int, r_end: int, names: List[str]) -> None:
        idx = 0
        for c in range(u1_cols - 1, -1, -1):  # Outer edge (high col -> world UP) first
            for r in range(r_start, r_end):
                if idx < len(names):
                    u1_pin_nets[(r, c)] = names[idx]
                    idx += 1

    # Note: U1 rot=270 maps local +Y (increasing r) -> world -X (LEFT), so r=15..17 is LEFT and r=0..2 is RIGHT
    _fill_block(0, 3, b3_list)
    _fill_block(3, 6, b2_list)
    _fill_block(6, 12, acc_list)
    _fill_block(12, 15, b1_list)
    _fill_block(15, 18, b0_list)

    def _emit_grid_pads(
        rows: int,
        cols: int,
        pin_map: Dict[Tuple[int, int], str],
        skip_cols: set[int] = set(),
    ) -> str:
        pitch = 0.80
        ox = -0.5 * (cols - 1) * pitch
        oy = -0.5 * (rows - 1) * pitch
        row_chars = "ABCDEFGHJKLMNPRTUVWY"
        lines: List[str] = []
        for r in range(rows):
            for c in range(cols):
                if c in skip_cols:
                    continue
                lx = ox + c * pitch
                ly = oy + r * pitch
                name = pin_map.get((r, c), "GND")
                pnum = f"{row_chars[r]}{c + 1}"
                lines.append(
                    f'\t\t(pad "{pnum}" smd circle (at {lx:.3f} {ly:.3f}) '
                    f'(size 0.38 0.38) (layers "F.Cu" "F.Mask") (net {nid[name]} "{name}"))'
                )
        return "\n".join(lines)

    # --- 96-ball DDR3L FBGA (16 rows x 9 cols, empty center alley cols 3,4,5 -> 0-indexed) ---
    def _make_dram_map(low_byte: int, high_byte: int) -> Dict[Tuple[int, int], str]:
        m: Dict[Tuple[int, int], str] = {}
        # Rows 0..7 (A..H): DQ/DM/DQS (rotated 180 -> faces DOWN toward U1)
        # Rows 8..15 (J..T): ACC/CK/RST (faces UP)
        lb_dq = [f"DDR_DQ{low_byte * 8 + k}" for k in range(8)]
        hb_dq = [f"DDR_DQ{high_byte * 8 + k}" for k in range(8)]
        if scramble_dq:
            lb_dq = [lb_dq[i] for i in (5, 2, 7, 0, 4, 1, 6, 3)]
            hb_dq = [hb_dq[i] for i in (6, 3, 1, 7, 2, 5, 0, 4)]

        # Wing cols 0,1,2 -> high byte (or swapped); wing cols 6,7,8 -> low byte
        left_cols = [0, 1, 2]
        right_cols = [6, 7, 8]
        # Place DQS/DM/DQ in rows 0..7 (22 signals across 48 wing balls -> plenty of GND/VDD balls)
        l_sigs = [f"DDR_DQS{high_byte}_P", f"DDR_DQS{high_byte}_N", f"DDR_DM{high_byte}"] + hb_dq
        r_sigs = [f"DDR_DQS{low_byte}_P", f"DDR_DQS{low_byte}_N", f"DDR_DM{low_byte}"] + lb_dq
        idx = 0
        for r in range(8):
            for c in left_cols:
                if idx < len(l_sigs) and (r + c) % 2 == 0:
                    m[(r, c)] = l_sigs[idx]
                    idx += 1
        for r in range(8):
            for c in left_cols:
                if idx < len(l_sigs) and (r, c) not in m:
                    m[(r, c)] = l_sigs[idx]
                    idx += 1
        idx = 0
        for r in range(8):
            for c in right_cols:
                if idx < len(r_sigs) and (r + c) % 2 == 0:
                    m[(r, c)] = r_sigs[idx]
                    idx += 1
        for r in range(8):
            for c in right_cols:
                if idx < len(r_sigs) and (r, c) not in m:
                    m[(r, c)] = r_sigs[idx]
                    idx += 1

        # ACC + CK + DRST_B (27 nets) across rows 8..15 (48 wing balls)
        acc_idx = 0
        for r in range(8, 16):
            for c in (0, 1, 2, 6, 7, 8):
                if acc_idx < len(acc_list) and (r % 2 == 0 or c in (0, 2, 6, 8)):
                    m[(r, c)] = acc_list[acc_idx]
                    acc_idx += 1
        return m

    # With U2/U3 rotated 180 deg, local cols 0..2 -> world +X (RIGHT), cols 6..8 -> world -X (LEFT)
    # So high_byte sits RIGHT and low_byte sits LEFT: natural (uncrossed) is (0, 1) on U2 and (2, 3) on U3!
    u2_map = _make_dram_map(0, 1)
    u3_map = _make_dram_map(3, 2) if cross_u3_bytes else _make_dram_map(2, 3)

    dram_specs: List[Tuple[str, float, float, Dict[Tuple[int, int], str]]] = [
        ("U2", 34.0, 32.0, u2_map),
        ("U3", 76.0, 32.0, u3_map),
    ]
    if num_drams == 4:
        dram_specs = [
            ("U2", 22.0, 32.0, u2_map),
            ("U3", 44.0, 32.0, u3_map),
            ("U4", 66.0, 32.0, {k: v for k, v in u2_map.items() if v in acc_list}),
            ("U5", 88.0, 32.0, {k: v for k, v in u3_map.items() if v in acc_list}),
        ]

    fp_blocks: List[str] = []
    fp_blocks.append(
        f"""\t(footprint "Package_BGA:Xilinx_CLG400_Bank502"
\t\t(layer "F.Cu")
\t\t(at 55 66 270)
\t\t(property "Reference" "U1" (at 0 -8 0) (layer "F.SilkS"))
\t\t(property "Value" "XC7Z020-CLG400" (at 0 8 0) (layer "F.SilkS"))
\t\t(fp_rect (start -2.4 -7.6) (end 2.4 7.6) (stroke (width 0.05) (type solid)) (fill none) (layer "F.CrtYd"))
{_emit_grid_pads(u1_rows, u1_cols, u1_pin_nets)}
\t)"""
    )
    for dref, dx, dy, dmap in dram_specs:
        fp_blocks.append(
            f"""\t(footprint "Package_BGA:FBGA-96_8x14mm_P0.8mm"
\t\t(layer "F.Cu")
\t\t(at {dx:.1f} {dy:.1f} 180)
\t\t(property "Reference" "{dref}" (at 0 -8 0) (layer "F.SilkS"))
\t\t(property "Value" "MT41K256M16TW-107" (at 0 8 0) (layer "F.SilkS"))
\t\t(fp_rect (start -4.0 -7.0) (end 4.0 7.0) (stroke (width 0.05) (type solid)) (fill none) (layer "F.CrtYd"))
{_emit_grid_pads(16, 9, dmap, skip_cols={3, 4, 5})}
\t)"""
        )

    # 26 VTT termination resistors (CK_P/N + 24 ACC nets) placed <= 8mm from last DRAM
    last_x = dram_specs[-1][1]
    vtt_targets = [n for n in acc_list if n != "DDR_DRST_B"]
    for i, nname in enumerate(vtt_targets):
        rx = last_x + 6.0 if i < 13 else last_x - 6.0
        ry = 20.0 + (i % 13) * 1.1
        fp_blocks.append(
            f"""\t(footprint "Resistor_SMD:R_0402"
\t\t(layer "F.Cu")
\t\t(at {rx:.2f} {ry:.2f} 0)
\t\t(property "Reference" "R_VTT{i + 1}" (at 0 -0.6 0) (layer "F.SilkS"))
\t\t(property "Value" "49.9" (at 0 0.6 0) (layer "F.SilkS"))
\t\t(pad "1" smd rect (at -0.5 0) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net {nid[nname]} "{nname}"))
\t\t(pad "2" smd rect (at 0.5 0) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 3 "VTT"))
\t)"""
        )

    net_lines = "\n".join(f'\t(net {i} "{name}")' for i, name in all_nets)
    fps = "\n".join(fp_blocks)
    return f"""(kicad_pcb
\t(version 20241229)
\t(generator "ddr_router_test")
\t(generator_version "0.1")
\t(general (thickness 1.6))
\t(paper "A4")
\t(layers
\t\t(0 "F.Cu" signal)
\t\t(1 "In1.Cu" power)
\t\t(2 "In2.Cu" power)
\t\t(31 "B.Cu" signal)
\t\t(37 "F.SilkS" user "F.Silkscreen")
\t\t(39 "F.Mask" user)
\t\t(44 "Edge.Cuts" user)
\t\t(47 "F.CrtYd" user "F.Courtyard")
\t)
\t(setup (pad_to_mask_clearance 0.05))
{net_lines}
\t(gr_rect (start 0 0) (end 110 90) (stroke (width 0.1) (type default)) (fill none) (layer "Edge.Cuts"))
{fps}
)
"""


def test_flyby_topology_71_nets(tmp_path: Path) -> None:
    pcb = tmp_path / "flyby.kicad_pcb"
    pcb.write_text(build_realistic_zynq_2x_ddr3l_pcb(), encoding="utf-8")
    cfg = build_preset_config("JLC04161H-3313", "50_100", "fly_by")
    board = read_kicad_pcb(pcb, cfg)

    trees = synthesize_topologies(board, board.ddr_groups, cfg)
    assert len(trees) == 71

    # Verify all 44 byte-lane nets are point_to_point
    p2p_count = sum(1 for t in trees.values() if t.topology_mode == "point_to_point")
    assert p2p_count == 44

    # Verify all 26 ACC + CK nets are fly_by with U1 -> U2 -> U3 -> VTT and stub <= 2.0mm
    fb_trees = [t for t in trees.values() if t.topology_mode == "fly_by"]
    assert len(fb_trees) == 26
    for tree in fb_trees:
        kinds = [n.kind for n in tree.nodes.values()]
        assert kinds.count("source_pin") == 1
        assert kinds.count("dram_pin") == 2
        assert kinds.count("vtt_pin") == 1
        for edge in tree.edges:
            if tree.nodes[edge.child_id].kind == "dram_pin":
                stub_dist = tree.nodes[edge.parent_id].pos.distance_to(
                    tree.nodes[edge.child_id].pos
                )
                assert stub_dist <= cfg.topology.addr_cmd_ctrl_clock.max_stub_length_mm + 1e-4
                assert edge.max_stub_mm == pytest.approx(2.0)

    # Verify DDR_DRST_B is multidrop with 5.0mm stub budget
    rst_id = board.net_name_to_id["DDR_DRST_B"]
    assert trees[rst_id].topology_mode == "multidrop"


def test_t_topology_balanced_and_staggered_2_and_4_drams(tmp_path: Path) -> None:
    pcb = tmp_path / "ttopo.kicad_pcb"
    pcb.write_text(build_realistic_zynq_2x_ddr3l_pcb(num_drams=2), encoding="utf-8")
    cfg = build_preset_config("JLC04161H-3313", "50_100", "t_topology")
    board = read_kicad_pcb(pcb, cfg)

    trees = synthesize_topologies(board, board.ddr_groups, cfg)
    t_trees = [t for t in trees.values() if t.topology_mode == "t_topology"]
    assert len(t_trees) == 26

    split_pts = []
    for tree in t_trees:
        splits = [n for n in tree.nodes.values() if n.kind == "steiner_branch"]
        assert len(splits) == 1
        m = splits[0]
        split_pts.append(m.pos)
        # Split node must be equidistant to U2 and U3 (exact bisector)
        bal_edges = [e for e in tree.edges if e.parent_id == m.node_id]
        assert len(bal_edges) == 2
        assert bal_edges[0].balance_group_id == bal_edges[1].balance_group_id
        d0 = m.pos.distance_to(tree.nodes[bal_edges[0].child_id].pos)
        d1 = m.pos.distance_to(tree.nodes[bal_edges[1].child_id].pos)
        assert abs(d0 - d1) <= 0.02

    # Verify the 26 split points are staggered (never collapsed to one coordinate)
    min_pair = min(
        split_pts[i].distance_to(split_pts[j])
        for i in range(len(split_pts))
        for j in range(i + 1, len(split_pts))
    )
    assert min_pair >= 0.40  # >= ~3W stagger spacing

    # 4-DRAM recursive H-tree test
    pcb4 = tmp_path / "htree4.kicad_pcb"
    pcb4.write_text(build_realistic_zynq_2x_ddr3l_pcb(num_drams=4), encoding="utf-8")
    cfg4 = build_preset_config("JLC04161H-3313", "50_100", "t_topology")
    cfg4.topology.addr_cmd_ctrl_clock.dram_order = ["U2", "U3", "U4", "U5"]
    board4 = read_kicad_pcb(pcb4, cfg4)
    trees4 = synthesize_topologies(board4, board4.ddr_groups, cfg4)
    a0_tree = trees4[board4.net_name_to_id["DDR_A0"]]
    # 4 leaves -> 3 internal binary split nodes (root + 2 sub-splits)
    assert sum(1 for n in a0_tree.nodes.values() if n.kind == "steiner_branch") == 3
    assert sum(1 for n in a0_tree.nodes.values() if n.kind == "dram_pin") == 4


def test_daisy_chain_star_and_multidrop_topologies(tmp_path: Path) -> None:
    pcb = tmp_path / "multi_topo.kicad_pcb"
    pcb.write_text(build_realistic_zynq_2x_ddr3l_pcb(), encoding="utf-8")

    # 1. Daisy-chain: zero Steiner nodes, direct pin-to-pin chain
    cfg_d = build_preset_config("JLC04161H-3313", "50_100", "daisy_chain")
    board_d = read_kicad_pcb(pcb, cfg_d)
    trees_d = synthesize_topologies(board_d, board_d.ddr_groups, cfg_d)
    a0_d = trees_d[board_d.net_name_to_id["DDR_A0"]]
    assert a0_d.topology_mode == "daisy_chain"
    assert sum(1 for n in a0_d.nodes.values() if n.kind == "steiner_branch") == 0
    assert all(e.max_stub_mm in (0.0, 12.0) for e in a0_d.edges)

    # 2. Star: staggered hub + balanced spokes
    cfg_s = build_preset_config("JLC04161H-3313", "50_100", "star")
    board_s = read_kicad_pcb(pcb, cfg_s)
    trees_s = synthesize_topologies(board_s, board_s.ddr_groups, cfg_s)
    star_trees = [t for t in trees_s.values() if t.topology_mode == "star"]
    assert len(star_trees) == 26
    hubs = [
        next(n.pos for n in t.nodes.values() if n.kind == "steiner_branch")
        for t in star_trees
    ]
    assert min(
        hubs[i].distance_to(hubs[j])
        for i in range(len(hubs))
        for j in range(i + 1, len(hubs))
    ) >= 0.40
    for t in star_trees:
        hub = next(n for n in t.nodes.values() if n.kind == "steiner_branch")
        spokes = [e for e in t.edges if e.parent_id == hub.node_id]
        assert len(spokes) == 2
        assert spokes[0].balance_group_id == spokes[1].balance_group_id

    # 3. Multidrop: bounded rectilinear Steiner spine
    cfg_m = build_preset_config("JLC04161H-3313", "50_100", "multidrop")
    board_m = read_kicad_pcb(pcb, cfg_m)
    trees_m = synthesize_topologies(board_m, board_m.ddr_groups, cfg_m)
    a0_m = trees_m[board_m.net_name_to_id["DDR_A0"]]
    assert a0_m.topology_mode == "multidrop"
    for e in a0_m.edges:
        if a0_m.nodes[e.child_id].kind == "dram_pin":
            d = a0_m.nodes[e.parent_id].pos.distance_to(a0_m.nodes[e.child_id].pos)
            assert d <= cfg_m.topology.addr_cmd_ctrl_clock.max_stub_length_mm + 1e-4
