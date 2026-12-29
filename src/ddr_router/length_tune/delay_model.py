"""Exact per-net and per-branch DDR flight-time calculator.

Combines outer-layer microstrip propagation delays (single-ended vs odd-mode
differential), through-hole via z-axis propagation delay (~10.5 ps/via), and
optional Xilinx/vendor die-to-ball package flight-time CSV imports.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import networkx as nx

from ..config.schema import RouterConfig
from ..model.board import BoardModel
from ..model.geometry import Point2D, TraceArc, TraceSegment, Via
from ..model.netlist import SignalClass
from ..model.solution import RoutingSolution


@dataclass(frozen=True)
class BranchFlightTime:
    """Exact flight-time breakdown from source pin to a single sink footprint."""

    net_id: int
    net_name: str
    source_ref: str
    sink_ref: str
    length_mm: float
    layer_lengths_mm: Dict[str, float]
    via_count: int
    trace_delay_ps: float
    via_delay_ps: float
    package_delay_ps: float
    total_delay_ps: float
    segment_indices: Tuple[int, ...] = ()
    arc_indices: Tuple[int, ...] = ()
    # Ordered (segment_index, reversed_flag) along source -> sink path
    directed_segments: Tuple[Tuple[int, bool], ...] = ()
    node_path: Tuple[Tuple[str, int, int], ...] = ()


@dataclass
class NetFlightTime:
    """Complete flight-time and branch-decomposition report for one DDR net."""

    net_id: int
    net_name: str
    signal_class: SignalClass
    is_diff: bool
    total_length_mm: float
    layer_lengths_mm: Dict[str, float] = field(default_factory=dict)
    via_count: int = 0
    package_delay_ps: float = 0.0
    branches: Dict[str, BranchFlightTime] = field(default_factory=dict)

    def delay_to(self, sink_ref: Optional[str] = None) -> Optional[float]:
        """Return total flight time (ps) to ``sink_ref`` (or primary sink if None)."""
        if sink_ref is not None:
            b = self.branches.get(sink_ref)
            return b.total_delay_ps if b is not None else None
        if not self.branches:
            return None
        return next(iter(self.branches.values())).total_delay_ps

    def length_to(self, sink_ref: Optional[str] = None) -> Optional[float]:
        """Return copper path length (mm) to ``sink_ref``."""
        if sink_ref is not None:
            b = self.branches.get(sink_ref)
            return b.length_mm if b is not None else None
        if not self.branches:
            return None
        return next(iter(self.branches.values())).length_mm

    def shared_trunk_segment_indices(self, sink_refs: Sequence[str]) -> List[int]:
        """Return segment indices shared by ALL specified sink paths (in path order)."""
        present = [self.branches[r] for r in sink_refs if r in self.branches]
        if not present:
            return []
        shared_set = set(present[0].segment_indices)
        for br in present[1:]:
            shared_set &= set(br.segment_indices)
        return [idx for idx in present[0].segment_indices if idx in shared_set]

    def exclusive_branch_segment_indices(
        self,
        target_sink: str,
        other_sinks: Sequence[str],
    ) -> List[int]:
        """Return segment indices on ``target_sink``'s path not shared with ``other_sinks``."""
        target_br = self.branches.get(target_sink)
        if target_br is None:
            return []
        excluded: Set[int] = set()
        for ref in other_sinks:
            if ref != target_sink and ref in self.branches:
                excluded.update(self.branches[ref].segment_indices)
        return [idx for idx in target_br.segment_indices if idx not in excluded]

    def flyby_hop_segment_indices(
        self,
        dram_order: Sequence[str],
        vtt_refs: Sequence[str] = (),
    ) -> Dict[str, List[int]]:
        """Partition a fly-by/daisy/multidrop net into tunable hop segments per DRAM.

        For ``dram_order = ["U2", "U3"]``:
          - ``"U2"`` gets trunk segments from ``U1`` up to the ``U2`` tap (excluding any
            short tap stub going only into ``U2`` when downstream ``U3``/VTT exists!).
          - ``"U3"`` gets segments from the ``U2`` tap to the ``U3`` tap (excluding any
            VTT tail after ``U3`` and any short tap stub into ``U3`` if VTT exists).
        """
        present_drams = [r for r in dram_order if r in self.branches]
        if not present_drams:
            return {}

        # Downstream anchor for distinguishing trunk vs tap stub
        present_vtts = [r for r in vtt_refs if r in self.branches]
        hops: Dict[str, List[int]] = {}
        already_used: Set[int] = set()

        for i, dref in enumerate(present_drams):
            br = self.branches[dref]
            downstream = present_drams[i + 1 :] + present_vtts
            if downstream:
                # Prefer segments shared with at least one downstream sink (trunk only,
                # never lengthening a fly-by tap stub!).
                downstream_union: Set[int] = set()
                for ds in downstream:
                    downstream_union.update(self.branches[ds].segment_indices)
                hop_segs = [
                    idx
                    for idx in br.segment_indices
                    if idx not in already_used and idx in downstream_union
                ]
                # Fallback for daisy-chain where segments enter/exit through pad without
                # shared trunk overlap: include non-used segments of this branch
                if not hop_segs:
                    hop_segs = [
                        idx for idx in br.segment_indices if idx not in already_used
                    ]
            else:
                hop_segs = [idx for idx in br.segment_indices if idx not in already_used]

            hops[dref] = hop_segs
            already_used.update(br.segment_indices)

        return hops


def load_package_delays_csv(csv_path: Union[str, Path]) -> Dict[str, float]:
    """Load Xilinx / vendor package die-to-ball flight-time delays (ps) from CSV.

    Supports:
      - Simple schema: ``net,delay_ps`` (or ``signal`` / ``pin`` / ``Pin Name``)
      - Min/max range schema: ``min_delay_ps,max_delay_ps``
      - Xilinx Vivado package-pin delay CSV export:
        ``Pin,Pin Name,Min Trace Delay (ps),Max Trace Delay (ps)`` (comment lines
        starting with ``#`` are skipped automatically).
      - Optional ``footprint``/``ref`` column: also stores ``"{ref}.{pin}"`` keys
        when present alongside net/signal names.
    """
    delays: Dict[str, float] = {}
    lines: List[str] = []
    with Path(csv_path).open("r", encoding="utf-8", newline="") as fh:
        for raw_line in fh:
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            lines.append(raw_line)

    if not lines:
        return delays

    reader = csv.DictReader(lines)
    if reader.fieldnames is None:
        return delays

    # Normalize column lookup case-insensitively
    for row in reader:
        norm = {k.strip().lower(): (v.strip() if v is not None else "") for k, v in row.items() if k}

        key = (
            norm.get("net")
            or norm.get("net_name")
            or norm.get("signal")
            or norm.get("signal name")
            or norm.get("pin name")
            or norm.get("pin_name")
            or norm.get("pin")
            or ""
        )
        if not key:
            continue

        val_ps: Optional[float] = None
        for col in ("delay_ps", "package_delay_ps", "flight_time_ps", "trace delay (ps)"):
            if norm.get(col):
                val_ps = float(norm[col])
                break
        if val_ps is None:
            min_v = (
                norm.get("min_delay_ps")
                or norm.get("min trace delay (ps)")
                or norm.get("min_ps")
            )
            max_v = (
                norm.get("max_delay_ps")
                or norm.get("max trace delay (ps)")
                or norm.get("max_ps")
            )
            if min_v and max_v:
                val_ps = 0.5 * (float(min_v) + float(max_v))
            elif min_v:
                val_ps = float(min_v)
            elif max_v:
                val_ps = float(max_v)

        if val_ps is None:
            continue

        delays[key] = val_ps
        # Also index by ref.pin when both footprint ref and pin number are given
        ref = norm.get("ref") or norm.get("footprint") or ""
        pin = norm.get("pin") or norm.get("ball") or ""
        if ref and pin:
            delays[f"{ref}.{pin}"] = val_ps

    return delays


def _snap_key(pt: Point2D, tol_mm: float = 0.025) -> Tuple[int, int]:
    return (int(round(pt.x / tol_mm)), int(round(pt.y / tol_mm)))


def _point_to_segment_projection(
    pt: Point2D, a: Point2D, b: Point2D
) -> Tuple[float, float]:
    """Return ``(t_param, perp_dist_mm)`` of ``pt`` projected onto segment ``a->b``."""
    dx = b.x - a.x
    dy = b.y - a.y
    len_sq = dx * dx + dy * dy
    if len_sq < 1e-12:
        return 0.0, pt.distance_to(a)
    t = ((pt.x - a.x) * dx + (pt.y - a.y) * dy) / len_sq
    proj = Point2D(a.x + t * dx, a.y + t * dy)
    return t, pt.distance_to(proj)


class DelayModel:
    """Exact DDR3/DDR3L flight-time and propagation-delay calculator."""

    def __init__(
        self,
        config: Optional[RouterConfig] = None,
        *,
        package_delays_ps: Optional[Dict[str, float]] = None,
    ) -> None:
        self.config = config if config is not None else RouterConfig()
        self.package_delays_ps: Dict[str, float] = {}
        if self.config.skew_budgets.package_delay_csv:
            self.package_delays_ps.update(
                load_package_delays_csv(self.config.skew_budgets.package_delay_csv)
            )
        if package_delays_ps:
            self.package_delays_ps.update(package_delays_ps)

    def delay_ps_per_mm(self, layer: str = "F.Cu", is_diff: bool = False) -> float:
        """Return propagation delay (ps/mm) for a given signal layer and mode."""
        return self.config.delay_ps_per_mm(layer, is_diff=is_diff)

    def trace_delay_ps(
        self, length_mm: float, layer: str = "F.Cu", is_diff: bool = False
    ) -> float:
        """Convert physical trace length (mm) to propagation delay (ps)."""
        return length_mm * self.delay_ps_per_mm(layer, is_diff=is_diff)

    def length_for_delay_mm(
        self, delay_ps: float, layer: str = "F.Cu", is_diff: bool = False
    ) -> float:
        """Convert a target delay delta (ps) into required copper length (mm)."""
        return delay_ps / self.delay_ps_per_mm(layer, is_diff=is_diff)

    def via_delay_ps(self, via_count: int) -> float:
        """Compute total via z-axis propagation delay (ps) for ``via_count`` vias."""
        if not self.config.skew_budgets.include_via_z_delay:
            return 0.0
        return via_count * self.config.stackup.propagation.via_z_delay_ps

    def segment_delay_ps(self, seg: TraceSegment, is_diff: bool = False) -> float:
        """Return propagation delay (ps) of a single ``TraceSegment``."""
        return seg.length_mm * self.delay_ps_per_mm(seg.layer, is_diff=is_diff)

    def package_delay_for_net(
        self,
        net_name: str,
        *,
        source_pad_key: Optional[str] = None,
        sink_pad_key: Optional[str] = None,
    ) -> float:
        """Lookup package delay (ps) by net name and/or explicit ``ref.pin`` keys."""
        if net_name in self.package_delays_ps:
            total = self.package_delays_ps[net_name]
            # Add sink pin delay only if explicitly keyed separately from net name
            if sink_pad_key and sink_pad_key in self.package_delays_ps:
                total += self.package_delays_ps[sink_pad_key]
            return total
        total = 0.0
        if source_pad_key and source_pad_key in self.package_delays_ps:
            total += self.package_delays_ps[source_pad_key]
        if sink_pad_key and sink_pad_key in self.package_delays_ps:
            total += self.package_delays_ps[sink_pad_key]
        return total

    def compute_net_flight_time(
        self,
        board: BoardModel,
        net_id: int,
        segments: Sequence[TraceSegment],
        arcs: Sequence[TraceArc] = (),
        vias: Sequence[Via] = (),
        *,
        source_ref: Optional[str] = None,
        snap_tol_mm: float = 0.025,
    ) -> NetFlightTime:
        """Compute exact per-branch flight time and segment paths for one net.

        ``segments``, ``arcs``, and ``vias`` should be the net-filtered sequences
        (their indices in ``segments`` are recorded in ``BranchFlightTime.segment_indices``).
        """
        spec = board.ddr_groups.get(net_id)
        is_diff = spec.signal_class.is_differential
        src_ref = source_ref or self.config.topology.addr_cmd_ctrl_clock.source_ref
        sig_layers = set(self.config.stackup.signal_layers)

        g = nx.Graph()
        layer_lengths: Dict[str, float] = {}

        def _add_edge(
            u: Tuple[str, int, int],
            v: Tuple[str, int, int],
            *,
            length_mm: float,
            delay_ps: float,
            is_via: bool,
            layer: str,
            seg_idx: Optional[int] = None,
            arc_idx: Optional[int] = None,
            forward_u: Optional[Tuple[str, int, int]] = None,
        ) -> None:
            if u == v:
                return
            if g.has_edge(u, v):
                if delay_ps < g[u][v]["delay_ps"]:
                    g[u][v].update(
                        length_mm=length_mm,
                        delay_ps=delay_ps,
                        is_via=is_via,
                        layer=layer,
                        seg_idx=seg_idx,
                        arc_idx=arc_idx,
                        forward_u=forward_u,
                    )
            else:
                g.add_edge(
                    u,
                    v,
                    length_mm=length_mm,
                    delay_ps=delay_ps,
                    is_via=is_via,
                    layer=layer,
                    seg_idx=seg_idx,
                    arc_idx=arc_idx,
                    forward_u=forward_u,
                )

        # Collect all junction points per layer (endpoints, vias, pads) so T-junctions
        # landing in the interior of a long segment still connect cleanly.
        junction_pts_by_layer: Dict[str, List[Point2D]] = {}
        for seg in segments:
            if seg.layer in sig_layers:
                junction_pts_by_layer.setdefault(seg.layer, []).extend([seg.start, seg.end])
        for via in vias:
            for lyr in via.layers:
                if lyr in sig_layers:
                    junction_pts_by_layer.setdefault(lyr, []).append(via.pos)
        net_pads = board.get_pads_by_net(net_id)
        for pad in net_pads:
            for lyr in self.config.stackup.signal_layers:
                if lyr in pad.layers or "*.Cu" in pad.layers:
                    junction_pts_by_layer.setdefault(lyr, []).append(pad.pos)

        for idx, seg in enumerate(segments):
            if seg.layer not in sig_layers:
                continue
            seg_len = seg.length_mm
            layer_lengths[seg.layer] = layer_lengths.get(seg.layer, 0.0) + seg_len
            tpd = self.delay_ps_per_mm(seg.layer, is_diff=is_diff)

            # Find any interior T-junction points lying on this segment
            splits: List[Tuple[float, Point2D]] = [(0.0, seg.start), (1.0, seg.end)]
            if seg_len > 2.0 * snap_tol_mm:
                for pt in junction_pts_by_layer.get(seg.layer, ()):
                    t, perp = _point_to_segment_projection(pt, seg.start, seg.end)
                    if 1e-4 < t < 1.0 - 1e-4 and perp <= max(snap_tol_mm, 0.03):
                        if pt.distance_to(seg.start) > snap_tol_mm and pt.distance_to(seg.end) > snap_tol_mm:
                            splits.append((t, pt))
            splits.sort(key=lambda item: item[0])

            # Deduplicate closely spaced split parameters
            dedup: List[Point2D] = [splits[0][1]]
            for _, pt in splits[1:]:
                if pt.distance_to(dedup[-1]) > snap_tol_mm * 0.5:
                    dedup.append(pt)
            if dedup[-1].distance_to(seg.end) > 1e-6:
                dedup[-1] = seg.end

            for p0, p1 in zip(dedup[:-1], dedup[1:]):
                sub_len = p0.distance_to(p1)
                k0 = _snap_key(p0, snap_tol_mm)
                k1 = _snap_key(p1, snap_tol_mm)
                u = (seg.layer, k0[0], k0[1])
                v = (seg.layer, k1[0], k1[1])
                _add_edge(
                    u,
                    v,
                    length_mm=sub_len,
                    delay_ps=sub_len * tpd,
                    is_via=False,
                    layer=seg.layer,
                    seg_idx=idx,
                    forward_u=u,
                )

        for idx, arc in enumerate(arcs):
            if arc.layer not in sig_layers:
                continue
            arc_len = arc.length_mm
            layer_lengths[arc.layer] = layer_lengths.get(arc.layer, 0.0) + arc_len
            tpd = self.delay_ps_per_mm(arc.layer, is_diff=is_diff)
            k0 = _snap_key(arc.start, snap_tol_mm)
            k1 = _snap_key(arc.end, snap_tol_mm)
            u = (arc.layer, k0[0], k0[1])
            v = (arc.layer, k1[0], k1[1])
            _add_edge(
                u,
                v,
                length_mm=arc_len,
                delay_ps=arc_len * tpd,
                is_via=False,
                layer=arc.layer,
                arc_idx=idx,
                forward_u=u,
            )

        via_ps = self.via_delay_ps(1)
        for via in vias:
            k = _snap_key(via.pos, snap_tol_mm)
            u = (via.layers[0], k[0], k[1])
            v = (via.layers[1], k[0], k[1])
            _add_edge(
                u,
                v,
                length_mm=0.0,
                delay_ps=via_ps,
                is_via=True,
                layer="via",
            )

        # Snap close segment endpoints on the same layer (eliminates quantization bucket-boundary
        # disconnections when adjacent segments meet across a snap_tol_mm/2 rounding seam).
        layer_nodes: Dict[str, List[Tuple[str, int, int]]] = {}
        for nd in list(g.nodes()):
            layer_nodes.setdefault(nd[0], []).append(nd)

        merge_tol = max(2.0 * snap_tol_mm, 0.06)
        for lyr, nodes in layer_nodes.items():
            tpd_lyr = self.delay_ps_per_mm(lyr, is_diff=is_diff)
            n_cnt = len(nodes)
            for i in range(n_cnt):
                u = nodes[i]
                for j in range(i + 1, n_cnt):
                    v = nodes[j]
                    if g.has_edge(u, v):
                        continue
                    dx = (v[1] - u[1]) * snap_tol_mm
                    dy = (v[2] - u[2]) * snap_tol_mm
                    if abs(dx) > merge_tol or abs(dy) > merge_tol:
                        continue
                    d = math.hypot(dx, dy)
                    if 0.0 < d <= merge_tol:
                        _add_edge(
                            u,
                            v,
                            length_mm=0.0,
                            delay_ps=0.0,
                            is_via=False,
                            layer=lyr,
                        )

        for via in vias:
            k = _snap_key(via.pos, snap_tol_mm)
            via_snap_r = via.pad_mm / 2.0 + 0.03
            for lyr in via.layers:
                vnode = (lyr, k[0], k[1])
                for existing in layer_nodes.get(lyr, ()):
                    if existing == vnode:
                        continue
                    dx = (existing[1] - k[0]) * snap_tol_mm
                    dy = (existing[2] - k[1]) * snap_tol_mm
                    if math.hypot(dx, dy) <= via_snap_r:
                        _add_edge(vnode, existing, length_mm=0.0, delay_ps=0.0, is_via=False, layer=lyr)

        ref_to_nodes: Dict[str, List[Tuple[str, int, int]]] = {}
        ref_to_pad_key: Dict[str, str] = {}
        for pad in net_pads:
            pad_layers = [
                lyr
                for lyr in self.config.stackup.signal_layers
                if lyr in pad.layers or "*.Cu" in pad.layers
            ]
            if not pad_layers:
                pad_layers = ["F.Cu"]
            k = _snap_key(pad.pos, snap_tol_mm)
            snap_r = max(pad.size_mm) / 2.0 + 0.05
            for lyr in pad_layers:
                pnode = (lyr, k[0], k[1])
                g.add_node(pnode)
                for existing in layer_nodes.get(lyr, ()):
                    if existing == pnode:
                        continue
                    dx = (existing[1] - k[0]) * snap_tol_mm
                    dy = (existing[2] - k[1]) * snap_tol_mm
                    if math.hypot(dx, dy) <= snap_r:
                        _add_edge(
                            pnode,
                            existing,
                            length_mm=0.0,
                            delay_ps=0.0,
                            is_via=False,
                            layer=lyr,
                        )
                ref_to_nodes.setdefault(pad.footprint_ref, []).append(pnode)
            ref_to_pad_key[pad.footprint_ref] = f"{pad.footprint_ref}.{pad.number}"

        src_nodes = ref_to_nodes.get(src_ref, [])
        src_pad_key = ref_to_pad_key.get(src_ref)
        branches: Dict[str, BranchFlightTime] = {}

        for ref, dst_nodes in ref_to_nodes.items():
            if ref == src_ref:
                continue
            best_path: Optional[List[Tuple[str, int, int]]] = None
            best_delay = math.inf
            for s in src_nodes:
                if s not in g:
                    continue
                for d in dst_nodes:
                    if d not in g:
                        continue
                    try:
                        path = nx.shortest_path(g, s, d, weight="delay_ps")
                    except nx.NetworkXNoPath:
                        continue
                    d_ps = sum(float(g[a][b]["delay_ps"]) for a, b in zip(path[:-1], path[1:]))
                    if d_ps < best_delay:
                        best_delay = d_ps
                        best_path = path

            if best_path is None:
                continue

            total_len = 0.0
            trace_ps = 0.0
            v_cnt = 0
            b_layer_lens: Dict[str, float] = {}
            seg_indices: List[int] = []
            directed_segs: List[Tuple[int, bool]] = []
            arc_indices: List[int] = []
            seen_segs: Set[int] = set()
            seen_arcs: Set[int] = set()

            for a, b in zip(best_path[:-1], best_path[1:]):
                ed = g[a][b]
                elen = float(ed["length_mm"])
                eps = float(ed["delay_ps"])
                total_len += elen
                if ed["is_via"]:
                    v_cnt += 1
                else:
                    trace_ps += eps
                    if elen > 0:
                        lyr = str(ed["layer"])
                        b_layer_lens[lyr] = b_layer_lens.get(lyr, 0.0) + elen
                sidx = ed.get("seg_idx")
                if sidx is not None and sidx not in seen_segs:
                    seen_segs.add(int(sidx))
                    seg_indices.append(int(sidx))
                    is_rev = ed.get("forward_u") != a
                    directed_segs.append((int(sidx), is_rev))
                aidx = ed.get("arc_idx")
                if aidx is not None and aidx not in seen_arcs:
                    seen_arcs.add(int(aidx))
                    arc_indices.append(int(aidx))

            v_ps = self.via_delay_ps(v_cnt)
            pkg_ps = self.package_delay_for_net(
                spec.name,
                source_pad_key=src_pad_key,
                sink_pad_key=ref_to_pad_key.get(ref),
            )
            branches[ref] = BranchFlightTime(
                net_id=net_id,
                net_name=spec.name,
                source_ref=src_ref,
                sink_ref=ref,
                length_mm=total_len,
                layer_lengths_mm=b_layer_lens,
                via_count=v_cnt,
                trace_delay_ps=trace_ps,
                via_delay_ps=v_ps,
                package_delay_ps=pkg_ps,
                total_delay_ps=trace_ps + v_ps + pkg_ps,
                segment_indices=tuple(seg_indices),
                arc_indices=tuple(arc_indices),
                directed_segments=tuple(directed_segs),
                node_path=tuple(best_path),
            )

        base_pkg = self.package_delay_for_net(spec.name, source_pad_key=src_pad_key)
        return NetFlightTime(
            net_id=net_id,
            net_name=spec.name,
            signal_class=spec.signal_class,
            is_diff=is_diff,
            total_length_mm=sum(layer_lengths.values()),
            layer_lengths_mm=layer_lengths,
            via_count=len(vias),
            package_delay_ps=base_pkg,
            branches=branches,
        )

    def compute_solution_flight_times(
        self,
        board: BoardModel,
        solution: RoutingSolution,
        *,
        net_ids: Optional[Iterable[int]] = None,
    ) -> Dict[int, NetFlightTime]:
        """Compute exact flight times for all DDR nets in a ``RoutingSolution``."""
        target_ids = (
            sorted(set(net_ids))
            if net_ids is not None
            else sorted(board.ddr_groups.all_ddr_net_ids)
        )
        segs_by_net: Dict[int, List[TraceSegment]] = {}
        for seg in solution.segments:
            segs_by_net.setdefault(seg.net_id, []).append(seg)
        arcs_by_net: Dict[int, List[TraceArc]] = {}
        for arc in solution.arcs:
            arcs_by_net.setdefault(arc.net_id, []).append(arc)
        vias_by_net: Dict[int, List[Via]] = {}
        for via in solution.vias:
            vias_by_net.setdefault(via.net_id, []).append(via)

        results: Dict[int, NetFlightTime] = {}
        for nid in target_ids:
            results[nid] = self.compute_net_flight_time(
                board,
                nid,
                segs_by_net.get(nid, ()),
                arcs_by_net.get(nid, ()),
                vias_by_net.get(nid, ()),
            )
        return results

    def compute_board_flight_times(
        self,
        board: BoardModel,
        *,
        net_ids: Optional[Iterable[int]] = None,
    ) -> Dict[int, NetFlightTime]:
        """Compute exact flight times directly from copper stored on ``board``."""
        sol = RoutingSolution(
            routed_net_ids=set(board.ddr_groups.all_ddr_net_ids),
            segments=list(board.segments),
            arcs=list(board.arcs),
            vias=list(board.vias),
        )
        return self.compute_solution_flight_times(board, sol, net_ids=net_ids)
