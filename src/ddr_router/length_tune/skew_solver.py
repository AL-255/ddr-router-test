"""Topology-aware DDR3L length & skew closure engine (SK-1..SK-9).

Solves all high-speed DDR timing constraints in strict dependency order:
  1. SK-1: Intra-pair differential skew (<= +/-2 ps) on CK and DQS[3:0]
  2. SK-9: T-topology / Star branch symmetry (<= +/-0.50 mm) per ACC/CK net
  3. SK-4: Write-leveling monotonicity (CK >= DQS per byte lane; tunes CK + ACC
           together when CK is naturally shorter than a byte lane's DQS)
  4. SK-3: Topology-aware ACC -> CK flight-time matching at EVERY DRAM load
           (<= +/-10 ps) across Fly-by, T-topology, Daisy-chain, Star, Multidrop
  5. SK-2 & SK-5: Intra-byte DQ/DM -> DQS matching (<= +/-10 ps) + byte-to-byte
           DQS spread control (<= 250 ps)
  6. SK-6 / SK-7 / SK-8: Preserves tap stubs, VTT tails, and audits max delays

Returns an updated ``RoutingSolution`` alongside a structured ``TuningReport``
including explicit ``MeanderStarvation`` records for any nets needing a
global/detailed detour pass.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from shapely.geometry.base import BaseGeometry

from ..config.schema import RouterConfig
from ..model.board import BoardModel
from ..model.geometry import TraceArc, TraceSegment, Via
from ..model.netlist import DiffPairSpec
from ..model.solution import RoutingSolution
from .delay_model import DelayModel, NetFlightTime
from .meander_synth import (
    ObstacleIndex,
    synthesize_diff_pair_meander,
    synthesize_se_meander,
)
from .phase_bump import PhaseBumpResult, compensate_diff_pair_skew


@dataclass(frozen=True)
class MeanderStarvation:
    """Actionable detour request when free space cannot absorb required length."""

    net_id: int
    net_name: str
    branch_label: str
    required_extra_mm: float
    achieved_extra_mm: float
    deficit_mm: float
    deficit_ps: float
    reason: str


@dataclass
class NetTuningSummary:
    """Before/after length and flight-time record for a single DDR net."""

    net_id: int
    net_name: str
    signal_class: str
    via_count: int
    initial_total_length_mm: float
    final_total_length_mm: float
    added_length_mm: float
    initial_sink_delays_ps: Dict[str, float] = field(default_factory=dict)
    final_sink_delays_ps: Dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class SkewClosureCheck:
    """Pass/fail result for one SK-1..SK-9 timing constraint."""

    rule_id: str
    description: str
    passed: bool
    measured_ps: float
    limit_ps: float
    measured_mm: float
    detail: str


@dataclass
class TuningReport:
    """Structured report returned by the length & skew tuning engine."""

    topology_mode: str
    stackup_preset: str
    passed: bool
    phase_bumps_inserted: int
    meanders_inserted: int
    checks: List[SkewClosureCheck] = field(default_factory=list)
    phase_bump_results: List[PhaseBumpResult] = field(default_factory=list)
    starved_nets: List[MeanderStarvation] = field(default_factory=list)
    net_summaries: Dict[str, NetTuningSummary] = field(default_factory=dict)

    @property
    def needs_detour(self) -> bool:
        return len(self.starved_nets) > 0

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


def solution_from_board(board: BoardModel) -> RoutingSolution:
    """Construct a ``RoutingSolution`` from existing copper segments/vias on ``board``."""
    return RoutingSolution(
        routed_net_ids=set(board.ddr_groups.all_ddr_net_ids),
        segments=list(board.segments),
        arcs=list(board.arcs),
        vias=list(board.vias),
    )


def _find_vtt_refs(board: BoardModel, ft: NetFlightTime, config: RouterConfig) -> List[str]:
    prefix = config.topology.addr_cmd_ctrl_clock.vtt_termination.resistor_prefix.upper()
    return [
        r
        for r in ft.branches
        if r.upper().startswith(prefix)
        or (r in board.footprints and board.footprints[r].is_vtt_resistor)
    ]


class SkewSolver:
    """Topology-aware DDR3L length & skew closure engine."""

    def __init__(
        self,
        config: Optional[RouterConfig] = None,
        *,
        package_delays_ps: Optional[Dict[str, float]] = None,
        keepouts: Sequence[BaseGeometry] = (),
        max_meander_amplitude_mm: float = 5.0,
    ) -> None:
        self.config = config if config is not None else RouterConfig()
        self.delay_model = DelayModel(self.config, package_delays_ps=package_delays_ps)
        self.keepouts = tuple(keepouts)
        self.max_meander_amplitude_mm = max_meander_amplitude_mm

    def solve(
        self,
        board: BoardModel,
        solution: RoutingSolution,
    ) -> Tuple[RoutingSolution, TuningReport]:
        """Tune lengths and intra-pair phases on ``solution`` to satisfy SK-1..SK-9."""
        cfg = self.config
        budgets = cfg.skew_budgets
        topo_mode = cfg.topology.addr_cmd_ctrl_clock.mode
        dram_refs = list(cfg.topology.addr_cmd_ctrl_clock.dram_order)

        # Clone solution and partition segments/arcs/vias by net_id for fast in-memory updates
        out_sol = copy.deepcopy(solution)
        segs_by_net: Dict[int, List[TraceSegment]] = {}
        other_segs: List[TraceSegment] = []
        ddr_ids = board.ddr_groups.all_ddr_net_ids
        for seg in out_sol.segments:
            if seg.net_id in ddr_ids:
                segs_by_net.setdefault(seg.net_id, []).append(seg)
            else:
                other_segs.append(seg)

        arcs_by_net: Dict[int, List[TraceArc]] = {}
        for arc in out_sol.arcs:
            arcs_by_net.setdefault(arc.net_id, []).append(arc)

        vias_by_net: Dict[int, List[Via]] = {}
        for via in out_sol.vias:
            vias_by_net.setdefault(via.net_id, []).append(via)

        obstacles = ObstacleIndex(
            board,
            out_sol,
            cfg,
            keepouts=self.keepouts,
        )

        def _net_ft(nid: int) -> NetFlightTime:
            return self.delay_model.compute_net_flight_time(
                board,
                nid,
                segs_by_net.get(nid, ()),
                arcs_by_net.get(nid, ()),
                vias_by_net.get(nid, ()),
            )

        def _all_fts() -> Dict[int, NetFlightTime]:
            return {nid: _net_ft(nid) for nid in sorted(ddr_ids)}

        # Snapshot initial timing
        initial_fts = _all_fts()

        phase_bump_results: List[PhaseBumpResult] = []
        starved: List[MeanderStarvation] = []
        meanders_inserted = 0

        # Tight internal tolerances so we stay well inside JEDEC/UG933 limits
        se_tol_ps = min(2.0, 0.25 * min(budgets.dq_to_dqs_ps, budgets.acc_to_ck_ps))
        diff_tol_ps = min(1.5, 0.25 * min(budgets.dq_to_dqs_ps, budgets.acc_to_ck_ps))
        branch_tol_mm = min(0.15, 0.35 * cfg.topology.addr_cmd_ctrl_clock.max_branch_mismatch_mm)

        # Helper to meander a single SE net on a specific subset of segments
        def _tune_se_net(
            nid: int,
            cand_indices: Sequence[int],
            delta_ps: float,
            branch_label: str,
        ) -> float:
            nonlocal meanders_inserted
            if delta_ps <= se_tol_ps * 0.5:
                return 0.0
            n_segs = segs_by_net.get(nid, [])
            if not n_segs or not cand_indices:
                spec = board.ddr_groups.get(nid)
                req_mm = self.delay_model.length_for_delay_mm(delta_ps, "F.Cu", is_diff=False)
                starved.append(
                    MeanderStarvation(
                        net_id=nid,
                        net_name=spec.name,
                        branch_label=branch_label,
                        required_extra_mm=round(req_mm, 4),
                        achieved_extra_mm=0.0,
                        deficit_mm=round(req_mm, 4),
                        deficit_ps=round(delta_ps, 3),
                        reason="No eligible segments on branch for SE meandering",
                    )
                )
                return 0.0

            # Pick dominant layer of eligible segments for mm conversion
            dom_layer = n_segs[cand_indices[0]].layer
            req_mm = self.delay_model.length_for_delay_mm(delta_ps, dom_layer, is_diff=False)
            tol_mm = max(0.02, self.delay_model.length_for_delay_mm(se_tol_ps * 0.4, dom_layer, is_diff=False))
            updated, res = synthesize_se_meander(
                n_segs,
                cand_indices,
                req_mm,
                obstacles,
                cfg,
                max_amplitude_mm=self.max_meander_amplitude_mm,
                tolerance_mm=tol_mm,
            )
            segs_by_net[nid] = updated
            if res.waves_inserted > 0:
                meanders_inserted += res.waves_inserted
            if not res.success and res.remaining_extra_mm > tol_mm:
                spec = board.ddr_groups.get(nid)
                def_ps = self.delay_model.trace_delay_ps(
                    res.remaining_extra_mm, res.layer, is_diff=False
                )
                starved.append(
                    MeanderStarvation(
                        net_id=nid,
                        net_name=spec.name,
                        branch_label=branch_label,
                        required_extra_mm=round(req_mm, 4),
                        achieved_extra_mm=round(res.achieved_extra_mm, 4),
                        deficit_mm=round(res.remaining_extra_mm, 4),
                        deficit_ps=round(def_ps, 3),
                        reason=res.note or "Meander-starved on SE branch",
                    )
                )
            return self.delay_model.trace_delay_ps(res.achieved_extra_mm, res.layer, is_diff=False)

        # Helper to meander a differential pair on a specific subset of segments
        def _tune_diff_pair(
            dp: DiffPairSpec,
            pos_indices: Optional[Sequence[int]],
            neg_indices: Optional[Sequence[int]],
            delta_ps: float,
            branch_label: str,
        ) -> float:
            nonlocal meanders_inserted
            if delta_ps <= diff_tol_ps * 0.5:
                return 0.0
            p_segs = segs_by_net.get(dp.pos_net_id, [])
            n_segs = segs_by_net.get(dp.neg_net_id, [])
            if not p_segs or not n_segs:
                return 0.0

            dom_layer = p_segs[pos_indices[0]].layer if pos_indices else p_segs[0].layer
            req_mm = self.delay_model.length_for_delay_mm(delta_ps, dom_layer, is_diff=True)
            tol_mm = max(0.02, self.delay_model.length_for_delay_mm(diff_tol_ps * 0.4, dom_layer, is_diff=True))

            new_p, new_n, res = synthesize_diff_pair_meander(
                p_segs,
                n_segs,
                req_mm,
                obstacles,
                cfg,
                pos_allowed_indices=set(pos_indices) if pos_indices is not None else None,
                neg_allowed_indices=set(neg_indices) if neg_indices is not None else None,
                max_amplitude_mm=self.max_meander_amplitude_mm,
                tolerance_mm=tol_mm,
            )
            segs_by_net[dp.pos_net_id] = new_p
            segs_by_net[dp.neg_net_id] = new_n
            if res.waves_inserted > 0:
                meanders_inserted += res.waves_inserted
            if not res.success and res.remaining_extra_mm > tol_mm:
                def_ps = self.delay_model.trace_delay_ps(
                    res.remaining_extra_mm, res.layer, is_diff=True
                )
                starved.append(
                    MeanderStarvation(
                        net_id=dp.pos_net_id,
                        net_name=dp.name,
                        branch_label=branch_label,
                        required_extra_mm=round(req_mm, 4),
                        achieved_extra_mm=round(res.achieved_extra_mm, 4),
                        deficit_mm=round(res.remaining_extra_mm, 4),
                        deficit_ps=round(def_ps, 3),
                        reason=res.note or "Meander-starved on diff pair",
                    )
                )
            return self.delay_model.trace_delay_ps(res.achieved_extra_mm, res.layer, is_diff=True)

        # =====================================================================
        # STEP 1: Intra-pair differential phase equalization (SK-1 <= +/-2 ps)
        # =====================================================================
        def _equalize_all_diff_pairs() -> None:
            for bl in board.ddr_groups.byte_lanes.values():
                if bl.dqs_pair is None:
                    continue
                dp = bl.dqs_pair
                if dp.pos_net_id not in segs_by_net or dp.neg_net_id not in segs_by_net:
                    continue
                new_p, new_n, res_list = compensate_diff_pair_skew(
                    board,
                    dp,
                    segs_by_net[dp.pos_net_id],
                    segs_by_net[dp.neg_net_id],
                    arcs_by_net.get(dp.pos_net_id, ()),
                    arcs_by_net.get(dp.neg_net_id, ()),
                    vias_by_net.get(dp.pos_net_id, ()),
                    vias_by_net.get(dp.neg_net_id, ()),
                    self.delay_model,
                    obstacles,
                    cfg,
                    dram_refs=[bl.dram_ref],
                    topology_mode="point_to_point",
                )
                segs_by_net[dp.pos_net_id] = new_p
                segs_by_net[dp.neg_net_id] = new_n
                phase_bump_results.extend(res_list)

            for ck in board.ddr_groups.clock_pairs:
                if ck.pos_net_id not in segs_by_net or ck.neg_net_id not in segs_by_net:
                    continue
                new_p, new_n, res_list = compensate_diff_pair_skew(
                    board,
                    ck,
                    segs_by_net[ck.pos_net_id],
                    segs_by_net[ck.neg_net_id],
                    arcs_by_net.get(ck.pos_net_id, ()),
                    arcs_by_net.get(ck.neg_net_id, ()),
                    vias_by_net.get(ck.pos_net_id, ()),
                    vias_by_net.get(ck.neg_net_id, ()),
                    self.delay_model,
                    obstacles,
                    cfg,
                    dram_refs=dram_refs,
                    topology_mode=topo_mode,
                )
                segs_by_net[ck.pos_net_id] = new_p
                segs_by_net[ck.neg_net_id] = new_n
                phase_bump_results.extend(res_list)

        _equalize_all_diff_pairs()

        # =====================================================================
        # STEP 2: Compute natural byte-lane targets & CK write-leveling floors
        # =====================================================================
        byte_targets_ps: Dict[int, float] = {}
        byte_dram: Dict[int, str] = {}
        for lane_id, bl in sorted(board.ddr_groups.byte_lanes.items()):
            if bl.dqs_pair is None:
                continue
            ft_p = _net_ft(bl.dqs_pair.pos_net_id)
            ft_n = _net_ft(bl.dqs_pair.neg_net_id)
            tp = ft_p.delay_to(bl.dram_ref)
            tn = ft_n.delay_to(bl.dram_ref)
            if tp is None or tn is None:
                continue
            lane_delays = [0.5 * (tp + tn)]
            for nid in list(bl.dq_net_ids) + ([bl.dm_net_id] if bl.dm_net_id is not None else []):
                d_ps = _net_ft(nid).delay_to(bl.dram_ref)
                if d_ps is not None:
                    lane_delays.append(d_ps)
            byte_targets_ps[lane_id] = max(lane_delays)
            byte_dram[lane_id] = bl.dram_ref

        # Enforce SK-5 (byte-to-byte DQS spread <= max_byte_to_byte_spread_ps)
        if len(byte_targets_ps) >= 2:
            peak_byte = max(byte_targets_ps.values())
            min_allowed_byte = peak_byte - budgets.max_byte_to_byte_spread_ps + 5.0
            for lid, val in list(byte_targets_ps.items()):
                if val < min_allowed_byte:
                    byte_targets_ps[lid] = min_allowed_byte

        # Required minimum CK arrival at each DRAM to satisfy write-leveling SK-4 (CK >= DQS)
        ck_floor_by_dram: Dict[str, float] = {}
        for lid, target_ps in byte_targets_ps.items():
            dref = byte_dram[lid]
            req_ck = target_ps + max(0.0, budgets.ck_minus_dqs_min_ps)
            if dref not in ck_floor_by_dram or req_ck > ck_floor_by_dram[dref]:
                ck_floor_by_dram[dref] = req_ck

        # =====================================================================
        # STEP 3: Topology-aware ACC + CK matching (SK-3, SK-4, SK-9)
        # =====================================================================
        ck_pair: Optional[DiffPairSpec] = (
            board.ddr_groups.clock_pairs[0] if board.ddr_groups.clock_pairs else None
        )
        acc_ids = [nid for nid in board.ddr_groups.acc_net_ids if nid in segs_by_net]

        def _ck_delay(dref: str) -> Optional[float]:
            if ck_pair is None:
                return None
            tp = _net_ft(ck_pair.pos_net_id).delay_to(dref)
            tn = _net_ft(ck_pair.neg_net_id).delay_to(dref)
            if tp is None or tn is None:
                return None
            return 0.5 * (tp + tn)

        present_drams: List[str] = []
        if ck_pair is not None:
            for dref in dram_refs:
                if _ck_delay(dref) is not None:
                    present_drams.append(dref)
        elif acc_ids:
            ft0 = _net_ft(acc_ids[0])
            present_drams = [dref for dref in dram_refs if dref in ft0.branches]

        if topo_mode in {"t_topology", "star"} and len(present_drams) >= 2:
            # 3A. First close SK-9 branch symmetry (M -> U2 vs M -> U3) tightly on BOTH legs of CK and every ACC net!
            strict_branch_tol = min(0.20, 0.45 * branch_tol_mm)
            if ck_pair is not None:
                ft_cp = _net_ft(ck_pair.pos_net_id)
                ft_cn = _net_ft(ck_pair.neg_net_id)
                branch_p: Dict[str, float] = {}
                branch_n: Dict[str, float] = {}
                for dref in present_drams:
                    excl_p = ft_cp.exclusive_branch_segment_indices(dref, present_drams)
                    excl_n = ft_cn.exclusive_branch_segment_indices(dref, present_drams)
                    branch_p[dref] = sum(segs_by_net[ck_pair.pos_net_id][i].length_mm for i in excl_p)
                    branch_n[dref] = sum(segs_by_net[ck_pair.neg_net_id][i].length_mm for i in excl_n)
                max_bl = max(0.5 * (branch_p[d] + branch_n[d]) for d in present_drams)
                for dref in present_drams:
                    avg_bl = 0.5 * (branch_p[dref] + branch_n[dref])
                    worst_leg_gap = max(
                        max(branch_p.values()) - branch_p[dref],
                        max(branch_n.values()) - branch_n[dref],
                    )
                    gap_mm = max(max_bl - avg_bl, 0.0)
                    if gap_mm > strict_branch_tol or worst_leg_gap > strict_branch_tol:
                        ft_cp = _net_ft(ck_pair.pos_net_id)
                        ft_cn = _net_ft(ck_pair.neg_net_id)
                        excl_p = ft_cp.exclusive_branch_segment_indices(dref, present_drams)
                        excl_n = ft_cn.exclusive_branch_segment_indices(dref, present_drams)
                        target_add = max(gap_mm, 0.5 * worst_leg_gap)
                        gap_ps = self.delay_model.trace_delay_ps(target_add, "F.Cu", is_diff=True)
                        _tune_diff_pair(ck_pair, excl_p, excl_n, gap_ps, f"branch:{dref}")
                # Re-equalize P/N on each branch so both legs individually satisfy SK-1 AND SK-9
                _equalize_all_diff_pairs()

            for nid in acc_ids:
                ft = _net_ft(nid)
                if not all(d in ft.branches for d in present_drams):
                    continue
                b_lens = {
                    d: sum(
                        segs_by_net[nid][i].length_mm
                        for i in ft.exclusive_branch_segment_indices(d, present_drams)
                    )
                    for d in present_drams
                }
                max_bl = max(b_lens.values())
                for dref in present_drams:
                    gap_mm = max_bl - b_lens[dref]
                    if gap_mm > strict_branch_tol:
                        ft = _net_ft(nid)
                        excl = ft.exclusive_branch_segment_indices(dref, present_drams)
                        gap_ps = self.delay_model.trace_delay_ps(gap_mm, "F.Cu", is_diff=False)
                        _tune_se_net(nid, excl, gap_ps, f"branch:{dref}")

            # 3B. Now compute unified arrival target >= write-leveling floor, CK, and all ACCs
            target_candidates: List[float] = []
            for dref in present_drams:
                if dref in ck_floor_by_dram:
                    ck_now = _ck_delay(dref)
                    if ck_now is None or ck_now < ck_floor_by_dram[dref]:
                        target_candidates.append(ck_floor_by_dram[dref] + 5.0)
                    else:
                        target_candidates.append(ck_floor_by_dram[dref])
                ck_d = _ck_delay(dref)
                if ck_d is not None:
                    target_candidates.append(ck_d)
                for nid in acc_ids:
                    ad = _net_ft(nid).delay_to(dref)
                    if ad is not None:
                        target_candidates.append(ad)

            if target_candidates:
                t_star = max(target_candidates)
                # Tune CK on shared trunk U1 -> M so both DRAMs move together preserving SK-9!
                if ck_pair is not None:
                    ck_delays = {d: _ck_delay(d) for d in present_drams}
                    valid_ck = [v for v in ck_delays.values() if v is not None]
                    if valid_ck:
                        common_delta = t_star - max(valid_ck)
                        if common_delta > diff_tol_ps:
                            ft_cp = _net_ft(ck_pair.pos_net_id)
                            ft_cn = _net_ft(ck_pair.neg_net_id)
                            trunk_p = ft_cp.shared_trunk_segment_indices(present_drams)
                            trunk_n = ft_cn.shared_trunk_segment_indices(present_drams)
                            _tune_diff_pair(ck_pair, trunk_p, trunk_n, common_delta, "trunk")

                # Recompute actual CK arrival at each DRAM
                ck_actual = {d: _ck_delay(d) for d in present_drams}
                ref_by_dram = {
                    d: (ck_actual[d] if ck_actual[d] is not None else t_star)
                    for d in present_drams
                }

                # If CK branches differ slightly in delay (e.g. 3D via-pair on 1 branch = +21ps),
                # nudge the faster CK branch by up to 0.35mm (staying strictly inside SK-9 0.50mm)
                # to shrink the CK@U2 vs CK@U3 arrival spread before matching ACC nets!
                if ck_pair is not None and len(present_drams) == 2:
                    d0, d1 = present_drams[0], present_drams[1]
                    t0, t1 = ref_by_dram[d0], ref_by_dram[d1]
                    if abs(t0 - t1) > 12.0:
                        faster = d0 if t0 < t1 else d1
                        ft_cp = _net_ft(ck_pair.pos_net_id)
                        ft_cn = _net_ft(ck_pair.neg_net_id)
                        excl_p = ft_cp.exclusive_branch_segment_indices(faster, present_drams)
                        excl_n = ft_cn.exclusive_branch_segment_indices(faster, present_drams)
                        # Only add up to remaining SK-9 headroom (0.38mm max mismatch)
                        lp0 = sum(segs_by_net[ck_pair.pos_net_id][i].length_mm for i in excl_p)
                        slower = d1 if faster == d0 else d0
                        lp1 = sum(
                            segs_by_net[ck_pair.pos_net_id][i].length_mm
                            for i in ft_cp.exclusive_branch_segment_indices(slower, present_drams)
                        )
                        headroom_mm = max(0.0, (branch_tol_mm - 0.12) - max(0.0, lp0 - lp1))
                        if headroom_mm > 0.05:
                            add_ps = self.delay_model.trace_delay_ps(headroom_mm, "F.Cu", is_diff=True)
                            _tune_diff_pair(ck_pair, excl_p, excl_n, add_ps, f"branch_via_comp:{faster}")
                            ck_actual = {d: _ck_delay(d) for d in present_drams}
                            ref_by_dram = {
                                d: (ck_actual[d] if ck_actual[d] is not None else t_star)
                                for d in present_drams
                            }

                # Tune every ACC net: center shared trunk on midpoint of per-DRAM deficits,
                # then apply tiny bounded branch trim (<= SK-9 headroom) if needed!
                for nid in acc_ids:
                    ft = _net_ft(nid)
                    deficits = {
                        d: ref_by_dram[d] - ft.delay_to(d)
                        for d in present_drams
                        if ft.delay_to(d) is not None
                    }
                    if not deficits:
                        continue
                    trunk_delta = 0.5 * (min(deficits.values()) + max(deficits.values()))
                    if trunk_delta > se_tol_ps * 0.5:
                        trunk_segs = ft.shared_trunk_segment_indices(present_drams)
                        if trunk_segs:
                            _tune_se_net(nid, trunk_segs, trunk_delta, "trunk")
                    ft = _net_ft(nid)
                    b_lens_now = {
                        d: sum(
                            segs_by_net[nid][i].length_mm
                            for i in ft.exclusive_branch_segment_indices(d, present_drams)
                        )
                        for d in present_drams
                    }
                    min_b = min(b_lens_now.values())
                    for d in present_drams:
                        d_now = ft.delay_to(d)
                        if d_now is None:
                            continue
                        rem = ref_by_dram[d] - d_now
                        if rem > se_tol_ps:
                            # Cap branch trim so SK-9 (max_bl - min_bl <= branch_tol_mm) is preserved
                            headroom_mm = max(0.0, (branch_tol_mm - 0.10) - (b_lens_now[d] - min_b))
                            max_add_ps = self.delay_model.trace_delay_ps(headroom_mm, "F.Cu", is_diff=False)
                            add_ps = min(rem, max_add_ps)
                            if add_ps > se_tol_ps * 0.4:
                                excl = ft.exclusive_branch_segment_indices(d, present_drams)
                                if excl:
                                    _tune_se_net(nid, excl, add_ps, f"branch:{d}")

        elif present_drams:
            # Fly-by / Daisy-chain / Multidrop (or single-DRAM): solve hop-by-hop U1->U2, U2->U3...
            for hop_idx, dref in enumerate(present_drams):
                # Compute target at this DRAM hop: must beat write-leveling floor, CK, and all ACCs
                cands: List[float] = []
                ck_now = _ck_delay(dref)
                if ck_now is not None:
                    cands.append(ck_now)
                if dref in ck_floor_by_dram:
                    if ck_now is None or ck_now < ck_floor_by_dram[dref]:
                        cands.append(ck_floor_by_dram[dref] + 5.0)
                    else:
                        cands.append(ck_floor_by_dram[dref])
                for nid in acc_ids:
                    ad = _net_ft(nid).delay_to(dref)
                    if ad is not None:
                        cands.append(ad)
                if not cands:
                    continue

                t_target = max(cands)

                # 1. Tune CK on this hop if CK < t_target
                if ck_pair is not None and ck_now is not None:
                    delta_ck = t_target - ck_now
                    if delta_ck > diff_tol_ps * 0.5:
                        ft_cp = _net_ft(ck_pair.pos_net_id)
                        ft_cn = _net_ft(ck_pair.neg_net_id)
                        hops_p = ft_cp.flyby_hop_segment_indices(
                            present_drams, vtt_refs=_find_vtt_refs(board, ft_cp, cfg)
                        )
                        hops_n = ft_cn.flyby_hop_segment_indices(
                            present_drams, vtt_refs=_find_vtt_refs(board, ft_cn, cfg)
                        )
                        _tune_diff_pair(
                            ck_pair,
                            hops_p.get(dref, []),
                            hops_n.get(dref, []),
                            delta_ck,
                            f"hop:{dref}",
                        )
                        # If exclusive hop couldn't absorb the CK shortfall (e.g. decoupled B.Cu
                        # bridge on U3 branch), raise CK's shared trunk and re-match earlier hops.
                        ck_after = _ck_delay(dref)
                        if (
                            hop_idx > 0
                            and ck_after is not None
                            and (t_target - ck_after) > 3.0 * se_tol_ps
                        ):
                            trunk_p = hops_p.get(present_drams[0], [])
                            trunk_n = hops_n.get(present_drams[0], [])
                            rem_ck = t_target - ck_after
                            _tune_diff_pair(
                                ck_pair,
                                trunk_p,
                                trunk_n,
                                rem_ck,
                                f"hop_trunk:{dref}",
                            )
                            # Re-tune ACC nets on earlier DRAM hops using EXCLUSIVE branch segments
                            # so we don't also lengthen their shared trunk into `dref`!
                            for prev_dref in present_drams[:hop_idx]:
                                prev_ck = _ck_delay(prev_dref)
                                if prev_ck is None:
                                    continue
                                for nid in acc_ids:
                                    ft = _net_ft(nid)
                                    ad_prev = ft.delay_to(prev_dref)
                                    if ad_prev is not None and (prev_ck - ad_prev) > se_tol_ps * 0.5:
                                        excl_a = ft.exclusive_branch_segment_indices(
                                            prev_dref, present_drams
                                        )
                                        if not excl_a:
                                            hops_a = ft.flyby_hop_segment_indices(
                                                present_drams, vtt_refs=_find_vtt_refs(board, ft, cfg)
                                            )
                                            excl_a = hops_a.get(prev_dref, [])
                                        _tune_se_net(
                                            nid,
                                            excl_a,
                                            prev_ck - ad_prev,
                                            f"hop_rebalance:{prev_dref}",
                                        )

                ck_actual = _ck_delay(dref)
                hop_ref_ps = ck_actual if ck_actual is not None else t_target

                # 2. Tune every ACC net on this hop to match CK@dref
                for nid in acc_ids:
                    ft = _net_ft(nid)
                    ad = ft.delay_to(dref)
                    if ad is None:
                        continue
                    delta_acc = hop_ref_ps - ad
                    if delta_acc > se_tol_ps * 0.5:
                        hops = ft.flyby_hop_segment_indices(
                            present_drams, vtt_refs=_find_vtt_refs(board, ft, cfg)
                        )
                        _tune_se_net(nid, hops.get(dref, []), delta_acc, f"hop:{dref}")

        # =====================================================================
        # STEP 4: Intra-byte DQ/DM -> DQS tuning (SK-2 <= +/-10 ps, SK-5)
        # =====================================================================
        for lane_id, bl in sorted(board.ddr_groups.byte_lanes.items()):
            if bl.dqs_pair is None or lane_id not in byte_targets_ps:
                continue
            dp = bl.dqs_pair
            dref = bl.dram_ref
            target_ps = byte_targets_ps[lane_id]

            # Cap target below CK@dref so we never violate SK-4 write-leveling
            ck_d = _ck_delay(dref)
            if ck_d is not None:
                max_safe_dqs = ck_d - budgets.ck_minus_dqs_min_ps - 1.0
                if target_ps > max_safe_dqs:
                    target_ps = max(
                        max_safe_dqs,
                        0.5
                        * (
                            (_net_ft(dp.pos_net_id).delay_to(dref) or 0.0)
                            + (_net_ft(dp.neg_net_id).delay_to(dref) or 0.0)
                        ),
                    )

            # 1. Meander DQS pair as a coupled diff pair if shorter than byte target
            tp = _net_ft(dp.pos_net_id).delay_to(dref)
            tn = _net_ft(dp.neg_net_id).delay_to(dref)
            if tp is None or tn is None:
                continue
            t_dqs = 0.5 * (tp + tn)
            if target_ps - t_dqs > diff_tol_ps * 0.5:
                ft_dp = _net_ft(dp.pos_net_id)
                ft_dn = _net_ft(dp.neg_net_id)
                _tune_diff_pair(
                    dp,
                    ft_dp.branches[dref].segment_indices,
                    ft_dn.branches[dref].segment_indices,
                    target_ps - t_dqs,
                    f"BYTE{lane_id}",
                )
                tp = _net_ft(dp.pos_net_id).delay_to(dref) or tp
                tn = _net_ft(dp.neg_net_id).delay_to(dref) or tn
                t_dqs = 0.5 * (tp + tn)

            # 2. Meander every DQ and DM in this byte lane to match DQS
            lane_se_ids = list(bl.dq_net_ids) + (
                [bl.dm_net_id] if bl.dm_net_id is not None else []
            )
            for nid in lane_se_ids:
                ft = _net_ft(nid)
                td = ft.delay_to(dref)
                if td is None:
                    continue
                delta = t_dqs - td
                if delta > se_tol_ps * 0.5:
                    _tune_se_net(
                        nid,
                        ft.branches[dref].segment_indices,
                        delta,
                        f"BYTE{lane_id}",
                    )

        # =====================================================================
        # STEP 5: Final micro phase-bump verification pass & report generation
        # =====================================================================
        # Re-check intra-pair skew on CK and DQS pairs in case diff meanders left > 1.5 ps
        for bl in board.ddr_groups.byte_lanes.values():
            if bl.dqs_pair is None:
                continue
            dp = bl.dqs_pair
            if dp.pos_net_id in segs_by_net and dp.neg_net_id in segs_by_net:
                tp = _net_ft(dp.pos_net_id).delay_to(bl.dram_ref)
                tn = _net_ft(dp.neg_net_id).delay_to(bl.dram_ref)
                if tp is not None and tn is not None and abs(tp - tn) > budgets.intra_pair_diff_ps * 0.8:
                    new_p, new_n, res_list = compensate_diff_pair_skew(
                        board,
                        dp,
                        segs_by_net[dp.pos_net_id],
                        segs_by_net[dp.neg_net_id],
                        arcs_by_net.get(dp.pos_net_id, ()),
                        arcs_by_net.get(dp.neg_net_id, ()),
                        vias_by_net.get(dp.pos_net_id, ()),
                        vias_by_net.get(dp.neg_net_id, ()),
                        self.delay_model,
                        obstacles,
                        cfg,
                        dram_refs=[bl.dram_ref],
                        topology_mode="point_to_point",
                    )
                    segs_by_net[dp.pos_net_id] = new_p
                    segs_by_net[dp.neg_net_id] = new_n
                    phase_bump_results.extend(res_list)

        for ck in board.ddr_groups.clock_pairs:
            if ck.pos_net_id in segs_by_net and ck.neg_net_id in segs_by_net:
                needs_fix = False
                for dref in present_drams:
                    tp = _net_ft(ck.pos_net_id).delay_to(dref)
                    tn = _net_ft(ck.neg_net_id).delay_to(dref)
                    if tp is not None and tn is not None and abs(tp - tn) > budgets.intra_pair_diff_ps * 0.8:
                        needs_fix = True
                        break
                if needs_fix:
                    new_p, new_n, res_list = compensate_diff_pair_skew(
                        board,
                        ck,
                        segs_by_net[ck.pos_net_id],
                        segs_by_net[ck.neg_net_id],
                        arcs_by_net.get(ck.pos_net_id, ()),
                        arcs_by_net.get(ck.neg_net_id, ()),
                        vias_by_net.get(ck.pos_net_id, ()),
                        vias_by_net.get(ck.neg_net_id, ()),
                        self.delay_model,
                        obstacles,
                        cfg,
                        dram_refs=present_drams,
                        topology_mode=topo_mode,
                    )
                    segs_by_net[ck.pos_net_id] = new_p
                    segs_by_net[ck.neg_net_id] = new_n
                    phase_bump_results.extend(res_list)

        # Reassemble updated RoutingSolution
        final_segments: List[TraceSegment] = list(other_segs)
        for nid in sorted(segs_by_net.keys()):
            final_segments.extend(segs_by_net[nid])
        out_sol.segments = final_segments

        # Compute final timing & evaluate SK-1..SK-9 checks
        final_fts = _all_fts()
        checks = self._evaluate_sk_checks(board, final_fts, present_drams, segs_by_net)

        summaries: Dict[str, NetTuningSummary] = {}
        for nid in sorted(ddr_ids):
            init_ft = initial_fts[nid]
            fin_ft = final_fts[nid]
            summaries[fin_ft.net_name] = NetTuningSummary(
                net_id=nid,
                net_name=fin_ft.net_name,
                signal_class=fin_ft.signal_class.value,
                via_count=fin_ft.via_count,
                initial_total_length_mm=round(init_ft.total_length_mm, 4),
                final_total_length_mm=round(fin_ft.total_length_mm, 4),
                added_length_mm=round(fin_ft.total_length_mm - init_ft.total_length_mm, 4),
                initial_sink_delays_ps={
                    k: round(v.total_delay_ps, 3) for k, v in init_ft.branches.items()
                },
                final_sink_delays_ps={
                    k: round(v.total_delay_ps, 3) for k, v in fin_ft.branches.items()
                },
            )

        bumps_count = sum(r.bumps_inserted for r in phase_bump_results)
        all_passed = all(c.passed for c in checks) and not starved
        report = TuningReport(
            topology_mode=topo_mode,
            stackup_preset=cfg.stackup.preset,
            passed=all_passed,
            phase_bumps_inserted=bumps_count,
            meanders_inserted=meanders_inserted,
            checks=checks,
            phase_bump_results=phase_bump_results,
            starved_nets=starved,
            net_summaries=summaries,
        )
        return out_sol, report

    def _evaluate_sk_checks(
        self,
        board: BoardModel,
        fts: Dict[int, NetFlightTime],
        present_drams: Sequence[str],
        segs_by_net: Dict[int, List[TraceSegment]],
    ) -> List[SkewClosureCheck]:
        """Evaluate SK-1 through SK-9 on final flight times."""
        cfg = self.config
        budgets = cfg.skew_budgets
        se_ps_mm = self.delay_model.delay_ps_per_mm("F.Cu", is_diff=False)
        diff_ps_mm = self.delay_model.delay_ps_per_mm("F.Cu", is_diff=True)
        topo_mode = cfg.topology.addr_cmd_ctrl_clock.mode
        checks: List[SkewClosureCheck] = []

        # SK-1: Intra-pair diff skew
        all_pairs = list(board.ddr_groups.clock_pairs) + [
            bl.dqs_pair for bl in board.ddr_groups.byte_lanes.values() if bl.dqs_pair is not None
        ]
        for dp in all_pairs:
            sinks = (
                list(present_drams)
                if dp.signal_class.value == "DDR_CK"
                else [board.ddr_groups.byte_lanes[dp.byte_lane_id].dram_ref]
                if dp.byte_lane_id is not None and dp.byte_lane_id in board.ddr_groups.byte_lanes
                else [None]
            )
            for sref in sinks:
                tp = fts[dp.pos_net_id].delay_to(sref) if dp.pos_net_id in fts else None
                tn = fts[dp.neg_net_id].delay_to(sref) if dp.neg_net_id in fts else None
                if tp is None or tn is None:
                    continue
                skew = abs(tp - tn)
                tag = f"{dp.name}@{sref}" if sref else dp.name
                checks.append(
                    SkewClosureCheck(
                        rule_id="SK-1",
                        description=f"Intra-pair diff skew ({tag})",
                        passed=skew <= budgets.intra_pair_diff_ps + 1e-6,
                        measured_ps=round(skew, 3),
                        limit_ps=budgets.intra_pair_diff_ps,
                        measured_mm=round(skew / diff_ps_mm, 4),
                        detail=f"{dp.pos_name}={tp:.2f}ps vs {dp.neg_name}={tn:.2f}ps",
                    )
                )

        # SK-2: Intra-byte DQ/DM -> DQS
        dqs_by_lane: Dict[int, Tuple[str, float]] = {}
        for lid, bl in sorted(board.ddr_groups.byte_lanes.items()):
            if bl.dqs_pair is None:
                continue
            tp = fts[bl.dqs_pair.pos_net_id].delay_to(bl.dram_ref) if bl.dqs_pair.pos_net_id in fts else None
            tn = fts[bl.dqs_pair.neg_net_id].delay_to(bl.dram_ref) if bl.dqs_pair.neg_net_id in fts else None
            if tp is None or tn is None:
                continue
            t_dqs = 0.5 * (tp + tn)
            dqs_by_lane[lid] = (bl.dram_ref, t_dqs)

            worst_s = 0.0
            worst_n = ""
            checked = False
            for nid in list(bl.dq_net_ids) + ([bl.dm_net_id] if bl.dm_net_id is not None else []):
                if nid not in fts:
                    continue
                td = fts[nid].delay_to(bl.dram_ref)
                if td is None:
                    continue
                checked = True
                if abs(td - t_dqs) >= worst_s:
                    worst_s = abs(td - t_dqs)
                    worst_n = fts[nid].net_name
            if checked:
                checks.append(
                    SkewClosureCheck(
                        rule_id="SK-2",
                        description=f"Intra-byte DQ/DM-to-DQS (BYTE{lid})",
                        passed=worst_s <= budgets.dq_to_dqs_ps + 1e-6,
                        measured_ps=round(worst_s, 3),
                        limit_ps=budgets.dq_to_dqs_ps,
                        measured_mm=round(worst_s / se_ps_mm, 4),
                        detail=f"Worst {worst_n}: delta={worst_s:.2f}ps vs DQS{lid}={t_dqs:.2f}ps",
                    )
                )

        # SK-3 & SK-4: ACC -> CK per DRAM and write-leveling CK >= DQS
        if board.ddr_groups.clock_pairs:
            ck = board.ddr_groups.clock_pairs[0]
            for dref in present_drams:
                tp = fts[ck.pos_net_id].delay_to(dref) if ck.pos_net_id in fts else None
                tn = fts[ck.neg_net_id].delay_to(dref) if ck.neg_net_id in fts else None
                if tp is None or tn is None:
                    continue
                t_ck = 0.5 * (tp + tn)

                worst_acc = 0.0
                worst_acc_n = ""
                checked_acc = False
                for nid in board.ddr_groups.acc_net_ids:
                    if nid not in fts:
                        continue
                    ta = fts[nid].delay_to(dref)
                    if ta is None:
                        continue
                    checked_acc = True
                    if abs(ta - t_ck) >= worst_acc:
                        worst_acc = abs(ta - t_ck)
                        worst_acc_n = fts[nid].net_name
                if checked_acc:
                    checks.append(
                        SkewClosureCheck(
                            rule_id="SK-3",
                            description=f"ACC-to-CK skew at {dref}",
                            passed=worst_acc <= budgets.acc_to_ck_ps + 1e-6,
                            measured_ps=round(worst_acc, 3),
                            limit_ps=budgets.acc_to_ck_ps,
                            measured_mm=round(worst_acc / se_ps_mm, 4),
                            detail=f"Worst {worst_acc_n}: delta={worst_acc:.2f}ps vs CK@{dref}={t_ck:.2f}ps",
                        )
                    )

                for lid, (ldram, t_dqs) in sorted(dqs_by_lane.items()):
                    if ldram != dref:
                        continue
                    margin = t_ck - t_dqs
                    ok = (
                        budgets.ck_minus_dqs_min_ps - 1e-6
                        <= margin
                        <= budgets.ck_minus_dqs_max_ps + 1e-6
                    )
                    checks.append(
                        SkewClosureCheck(
                            rule_id="SK-4",
                            description=f"Write leveling CK >= DQS{lid} ({dref})",
                            passed=ok,
                            measured_ps=round(margin, 3),
                            limit_ps=budgets.ck_minus_dqs_min_ps,
                            measured_mm=round(margin / se_ps_mm, 4),
                            detail=f"CK@{dref}={t_ck:.2f}ps - DQS{lid}={t_dqs:.2f}ps = {margin:+.2f}ps",
                        )
                    )

        # SK-5: Byte-to-byte DQS spread
        if len(dqs_by_lane) >= 2:
            vals = [t for _, t in dqs_by_lane.values()]
            spread = max(vals) - min(vals)
            checks.append(
                SkewClosureCheck(
                    rule_id="SK-5",
                    description="Byte-to-byte DQS spread",
                    passed=spread <= budgets.max_byte_to_byte_spread_ps + 1e-6,
                    measured_ps=round(spread, 3),
                    limit_ps=budgets.max_byte_to_byte_spread_ps,
                    measured_mm=round(spread / diff_ps_mm, 4),
                    detail=f"min={min(vals):.2f}ps, max={max(vals):.2f}ps",
                )
            )

        # SK-6: Absolute max delays
        max_dq = 0.0
        max_acc = 0.0
        for ft in fts.values():
            if not ft.branches:
                continue
            peak = max(b.total_delay_ps for b in ft.branches.values())
            if ft.signal_class.value in {"DDR_DQ", "DDR_DM", "DDR_DQS"}:
                max_dq = max(max_dq, peak)
            elif ft.signal_class.value in {"DDR_ACC", "DDR_CK"}:
                max_acc = max(max_acc, peak)
        if max_dq > 0:
            checks.append(
                SkewClosureCheck(
                    rule_id="SK-6a",
                    description="Max DQ/DM/DQS flight delay",
                    passed=max_dq <= budgets.max_dq_delay_ps + 1e-6,
                    measured_ps=round(max_dq, 3),
                    limit_ps=budgets.max_dq_delay_ps,
                    measured_mm=round(max_dq / se_ps_mm, 4),
                    detail=f"peak={max_dq:.2f}ps <= {budgets.max_dq_delay_ps:.1f}ps",
                )
            )
        if max_acc > 0:
            checks.append(
                SkewClosureCheck(
                    rule_id="SK-6b",
                    description="Max ACC/CK flight delay",
                    passed=max_acc <= budgets.max_acc_ck_delay_ps + 1e-6,
                    measured_ps=round(max_acc, 3),
                    limit_ps=budgets.max_acc_ck_delay_ps,
                    measured_mm=round(max_acc / se_ps_mm, 4),
                    detail=f"peak={max_acc:.2f}ps <= {budgets.max_acc_ck_delay_ps:.1f}ps",
                )
            )

        # SK-9: T-topology / Star branch symmetry
        if topo_mode in {"t_topology", "star"} and len(present_drams) >= 2:
            max_mis_mm = cfg.topology.addr_cmd_ctrl_clock.max_branch_mismatch_mm
            check_ids = list(board.ddr_groups.acc_net_ids)
            for ck in board.ddr_groups.clock_pairs:
                check_ids.extend([ck.pos_net_id, ck.neg_net_id])
            worst_mis_mm = 0.0
            worst_name = ""
            checked_sym = False
            for nid in check_ids:
                ft = fts.get(nid)
                if ft is None or not all(d in ft.branches for d in present_drams):
                    continue
                blens = [
                    sum(
                        segs_by_net[nid][i].length_mm
                        for i in ft.exclusive_branch_segment_indices(d, present_drams)
                    )
                    for d in present_drams
                ]
                mis = max(blens) - min(blens)
                checked_sym = True
                if mis >= worst_mis_mm:
                    worst_mis_mm = mis
                    worst_name = ft.net_name
            if checked_sym:
                checks.append(
                    SkewClosureCheck(
                        rule_id="SK-9",
                        description=f"{topo_mode} branch symmetry",
                        passed=worst_mis_mm <= max_mis_mm + 1e-4,
                        measured_ps=round(worst_mis_mm * se_ps_mm, 3),
                        limit_ps=round(max_mis_mm * se_ps_mm, 3),
                        measured_mm=round(worst_mis_mm, 4),
                        detail=f"Worst {worst_name}: branch mismatch={worst_mis_mm:.3f}mm (limit {max_mis_mm:.2f}mm)",
                    )
                )

        return checks


def tune_routing_solution(
    board: BoardModel,
    solution: RoutingSolution,
    config: Optional[RouterConfig] = None,
    *,
    package_delays_ps: Optional[Dict[str, float]] = None,
    keepouts: Sequence[BaseGeometry] = (),
    max_meander_amplitude_mm: float = 5.0,
) -> Tuple[RoutingSolution, TuningReport]:
    """Convenience functional entry point for topology-aware DDR length & skew tuning."""
    solver = SkewSolver(
        config=config,
        package_delays_ps=package_delays_ps,
        keepouts=keepouts,
        max_meander_amplitude_mm=max_meander_amplitude_mm,
    )
    return solver.solve(board, solution)
