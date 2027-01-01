"""Board catalog discovering all 46 routed DDR3/DDR3L PCBs across Task 1 & Task 2."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple, Union

from .types import BoardSpec, StackupPreset, TaskName, TopologyMode

_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]


def resolve_pro_path(pcb_path: Path, repo_root: Optional[Path] = None) -> Optional[Path]:
    """Resolve the matching ``.kicad_pro`` file for ``pcb_path`` with safe fallbacks.

    Resolution order:
      1. Exact same-stem sibling ``<stem>.kicad_pro``.
      2. For ``*_orig.kicad_pcb`` legacy_v1 boards, sibling ``*_matched.kicad_pro``.
      3. Single ``.kicad_pro`` in the same directory (or ``seed.kicad_pro`` / ``routed.kicad_pro``).
      4. Parent directory ``seed.kicad_pro`` or ``zynq7020_ddr3_baseline.kicad_pro``.
    """
    exact = pcb_path.with_suffix(".kicad_pro")
    if exact.is_file():
        return exact.resolve()

    if pcb_path.stem.endswith("_orig"):
        matched = pcb_path.with_name(pcb_path.stem[:-5] + "_matched.kicad_pro")
        if matched.is_file():
            return matched.resolve()

    parent = pcb_path.parent
    for candidate_name in ("routed.kicad_pro", "seed.kicad_pro"):
        cand = parent / candidate_name
        if cand.is_file():
            return cand.resolve()

    siblings = sorted(parent.glob("*.kicad_pro"))
    if siblings:
        return siblings[0].resolve()

    for anc in (parent.parent, parent.parent.parent):
        seed = anc / "seed.kicad_pro"
        if seed.is_file():
            return seed.resolve()

    root = (repo_root or _DEFAULT_REPO_ROOT).resolve()
    baseline_pro = root / "baseline" / "zynq7020_ddr3_baseline.kicad_pro"
    if baseline_pro.is_file():
        return baseline_pro.resolve()
    return None


def _make_spec(
    *,
    root: Path,
    board_id: str,
    task: TaskName,
    tier: str,
    topology: TopologyMode,
    stackup: StackupPreset,
    rel_pcb: str,
    readonly: bool,
    notes: str = "",
) -> BoardSpec:
    pcb = (root / rel_pcb).resolve()
    if not pcb.is_file():
        raise FileNotFoundError(f"Catalog PCB missing on disk for {board_id}: {pcb}")
    pro = resolve_pro_path(pcb, repo_root=root)
    note_str = notes
    if pro is not None and pro.stem != pcb.stem:
        fallback_note = f"pro_fallback={pro.name}"
        note_str = f"{notes}; {fallback_note}" if notes else fallback_note
    return BoardSpec(
        board_id=board_id,
        task=task,
        tier=tier,
        topology=topology,
        stackup=stackup,
        pcb_path=str(pcb),
        pro_path=str(pro) if pro is not None else None,
        readonly=readonly,
        notes=note_str,
    )


def build_catalog(repo_root: Optional[Union[str, Path]] = None) -> Tuple[BoardSpec, ...]:
    """Validate the tracked boards and any available read-only external references."""
    root = Path(repo_root).resolve() if repo_root is not None else _DEFAULT_REPO_ROOT
    specs: List[BoardSpec] = []

    # =========================================================================
    # Task 1: zynq7020 (25 routed boards, 71 HS DDR nets, 125 U1->sink paths)
    # =========================================================================

    # 1. Manual reference baseline (1)
    specs.append(
        _make_spec(
            root=root,
            board_id="zynq_baseline",
            task="zynq7020",
            tier="manual_baseline",
            topology="fly_by",
            stackup="JLC04161H-3313",
            rel_pcb="baseline/zynq7020_ddr3_baseline.kicad_pcb",
            readonly=False,
            notes="Manual reference 72x64mm Zynq-7020 2x DDR3L (65 footprints, uses In2.Cu)",
        )
    )

    # 2. baseline_codex Zynq-7020 experiments (5, strictly read-only)
    codex_t1: Sequence[Tuple[str, str, TopologyMode, str]] = (
        (
            "zynq_codex_control_routed",
            "control_routed",
            "fly_by",
            "Codex untuned independent negotiated control (72x64mm)",
        ),
        (
            "zynq_codex_flyby_routed",
            "flyby_routed",
            "fly_by",
            "Codex untuned guided fly-by (72x64mm)",
        ),
        (
            "zynq_codex_flyby_tuned",
            "flyby_tuned",
            "fly_by",
            "Codex phase/length-tuned guided fly-by (72x64mm)",
        ),
        (
            "zynq_codex_multidrop_routed",
            "multidrop_routed",
            "multidrop",
            "Codex untuned guided multidrop (72x64mm)",
        ),
        (
            "zynq_codex_multidrop_tuned",
            "multidrop_tuned",
            "multidrop",
            "Codex phase/length-tuned guided multidrop (72x64mm)",
        ),
    )
    for bid, stem, topo, note in codex_t1:
        rel_pcb = f"baseline_codex/results/{stem}.kicad_pcb"
        if not (root / rel_pcb).is_file():
            continue
        specs.append(
            _make_spec(
                root=root,
                board_id=bid,
                task="zynq7020",
                tier="baseline_codex",
                topology=topo,
                stackup="JLC04161H-3313",
                rel_pcb=rel_pcb,
                readonly=True,
                notes=note,
            )
        )

    # 3. Hybrid XP automated Zynq-7020 suite (6)
    xp_t1: Sequence[Tuple[str, str, TopologyMode, StackupPreset, str]] = (
        (
            "zynq_xp_flyby",
            "flyby",
            "fly_by",
            "JLC04161H-3313",
            "Hybrid XP 5-stage 45-deg ribbon/accordion fly-by (3313)",
        ),
        (
            "zynq_xp_flyby_7628",
            "flyby_7628",
            "fly_by",
            "JLC04161H-7628",
            "Hybrid XP 5-stage 45-deg ribbon/accordion fly-by (7628 wide dielectric)",
        ),
        (
            "zynq_xp_t_topology",
            "t_topology",
            "t_topology",
            "JLC04161H-3313",
            "Hybrid XP balanced T-topology (3313)",
        ),
        (
            "zynq_xp_daisy_chain",
            "daisy_chain",
            "daisy_chain",
            "JLC04161H-3313",
            "Hybrid XP daisy-chain topology (3313)",
        ),
        (
            "zynq_xp_star",
            "star",
            "star",
            "JLC04161H-3313",
            "Hybrid XP star topology (3313)",
        ),
        (
            "zynq_xp_multidrop",
            "multidrop",
            "multidrop",
            "JLC04161H-3313",
            "Hybrid XP multidrop topology (3313)",
        ),
    )
    for bid, suffix, topo, stackup, note in xp_t1:
        specs.append(
            _make_spec(
                root=root,
                board_id=bid,
                task="zynq7020",
                tier="xp",
                topology=topo,
                stackup=stackup,
                rel_pcb=f"examples/zynq7020_ddr3_routed_{suffix}.kicad_pcb",
                readonly=False,
                notes=note,
            )
        )

    # 3b. Hybrid XP compact Zynq-7020 suite (5, JLC04161H-3313)
    xp_t1_compact: Sequence[Tuple[str, str, TopologyMode, str]] = (
        (
            "zynq_xp_compact_52x50_flyby",
            "zynq7020_52x50_routed_flyby.kicad_pcb",
            "fly_by",
            "Compact Zynq-7020 52x50mm (-43.6% area) Elastic 5-Pillar + coupled diff-backbone fly-by (3313)",
        ),
        (
            "zynq_xp_compact_46x45_flyby",
            "zynq7020_46x45_routed_flyby.kicad_pcb",
            "fly_by",
            "Compact Zynq-7020 46x45mm (-55.1% area) Elastic 5-Pillar + coupled diff-backbone fly-by (3313)",
        ),
        (
            "zynq_xp_compact_46x45_t_topology",
            "zynq7020_46x45_routed_t_topology.kicad_pcb",
            "t_topology",
            "Compact Zynq-7020 46x45mm (-55.1% area) Elastic 5-Pillar + coupled diff-backbone T-topology (3313)",
        ),
        (
            "zynq_xp_compact_45x43_flyby",
            "zynq7020_45x43_routed_flyby.kicad_pcb",
            "fly_by",
            "Compact Zynq-7020 45x43mm (-58.0% area) Elastic 5-Pillar + coupled diff-backbone fly-by (3313)",
        ),
        (
            "zynq_xp_compact_43x43_flyby",
            "zynq7020_43x43_routed_flyby.kicad_pcb",
            "fly_by",
            "Ultra-compact Zynq-7020 43x43mm (-59.9% area, C2C=20.0mm heatmap limit) Elastic 5-Pillar fly-by (3313)",
        ),
    )
    for bid, fname, topo, note in xp_t1_compact:
        specs.append(
            _make_spec(
                root=root,
                board_id=bid,
                task="zynq7020",
                tier="xp_compact",
                topology=topo,
                stackup="JLC04161H-3313",
                rel_pcb=f"examples/compact_zynq7020/{fname}",
                readonly=False,
                notes=note,
            )
        )

    # 4. Legacy v1 grid/A* Zynq-7020 boards (8: 4 matched + 4 orig)
    v1_variants: Sequence[Tuple[str, TopologyMode, StackupPreset]] = (
        ("flyby", "fly_by", "JLC04161H-3313"),
        ("t_topology", "t_topology", "JLC04161H-3313"),
        ("multidrop", "multidrop", "JLC04161H-3313"),
        ("flyby_7628", "fly_by", "JLC04161H-7628"),
    )
    for tag, topo, stackup in v1_variants:
        specs.append(
            _make_spec(
                root=root,
                board_id=f"zynq_v1_{tag}_matched",
                task="zynq7020",
                tier="legacy_v1_matched",
                topology=topo,
                stackup=stackup,
                rel_pcb=f"examples/legacy_v1/zynq7020_ddr3_v1_{tag}_matched.kicad_pcb",
                readonly=False,
                notes=f"Legacy v1 length-matched ({stackup})",
            )
        )
        specs.append(
            _make_spec(
                root=root,
                board_id=f"zynq_v1_{tag}_orig",
                task="zynq7020",
                tier="legacy_v1_orig",
                topology=topo,
                stackup=stackup,
                rel_pcb=f"examples/legacy_v1/zynq7020_ddr3_v1_{tag}_orig.kicad_pcb",
                readonly=False,
                notes=f"Legacy v1 untuned/unrepaired original ({stackup})",
            )
        )

    # =========================================================================
    # Task 2: kintex7 (21 routed boards, 115 HS DDR nets, 223 U1->sink paths)
    # =========================================================================

    # 1. Hybrid XP automated Kintex-7 108x80mm suite (5)
    xp_t2: Sequence[Tuple[str, TopologyMode]] = (
        ("flyby", "fly_by"),
        ("t_topology", "t_topology"),
        ("daisy_chain", "daisy_chain"),
        ("star", "star"),
        ("multidrop", "multidrop"),
    )
    for suffix, topo in xp_t2:
        specs.append(
            _make_spec(
                root=root,
                board_id=f"kintex7_xp_{suffix}",
                task="kintex7",
                tier="xp",
                topology=topo,
                stackup="JLC04161H-3313",
                rel_pcb=f"examples/kintex7_7k325t_4x_ddr3_routed_{suffix}.kicad_pcb",
                readonly=False,
                notes=f"Hybrid XP Kintex-7 4x DDR3L 108x80mm ({topo})",
            )
        )

    # 2. baseline_codex Kintex-7 108x80mm experiments (4, strictly read-only)
    codex_t2_full: Sequence[Tuple[str, str, TopologyMode, str]] = (
        (
            "kintex7_codex_108x80_control_routed",
            "control_routed",
            "fly_by",
            "Codex Kintex-7 108x80mm independent negotiated control",
        ),
        (
            "kintex7_codex_108x80_multidrop_routed",
            "multidrop_routed",
            "multidrop",
            "Codex Kintex-7 108x80mm untuned multidrop",
        ),
        (
            "kintex7_codex_108x80_guided_routed",
            "guided_routed",
            "fly_by",
            "Codex Kintex-7 108x80mm guided clock/strobe corridors (untuned)",
        ),
        (
            "kintex7_codex_108x80_guided_tuned",
            "guided_tuned",
            "fly_by",
            "Codex Kintex-7 108x80mm guided clock/strobe corridors (phase/length-tuned)",
        ),
    )
    for bid, stem, topo, note in codex_t2_full:
        rel_pcb = f"baseline_codex/kintex7/results/{stem}.kicad_pcb"
        if not (root / rel_pcb).is_file():
            continue
        specs.append(
            _make_spec(
                root=root,
                board_id=bid,
                task="kintex7",
                tier="baseline_codex_108x80",
                topology=topo,
                stackup="JLC04161H-3313",
                rel_pcb=rel_pcb,
                readonly=True,
                notes=note,
            )
        )

    # 3. baseline_codex Kintex-7 placement compaction sweep (7 intermediate sizes, read-only)
    compact_sizes = ("80x68", "72x64", "64x60", "64x57", "60x59", "60x56", "58x58")
    for sz in compact_sizes:
        rel_pcb = f"baseline_codex/kintex7/compact/results/{sz}/routed.kicad_pcb"
        if not (root / rel_pcb).is_file():
            continue
        specs.append(
            _make_spec(
                root=root,
                board_id=f"kintex7_compact_{sz}_routed",
                task="kintex7",
                tier="baseline_codex_compact",
                topology="multidrop",
                stackup="JLC04161H-3313",
                rel_pcb=rel_pcb,
                readonly=True,
                notes=f"Codex Kintex-7 compact placement sweep ({sz} mm)",
            )
        )

    # 4. baseline_codex Kintex-7 ultra-compact 58x55mm timing/clock variants (5, read-only)
    compact_58x55: Sequence[Tuple[str, str, TopologyMode, str]] = (
        (
            "kintex7_compact_58x55_routed",
            "routed",
            "multidrop",
            "Codex Kintex-7 58x55mm (-63.08% area) independent clock route",
        ),
        (
            "kintex7_compact_58x55_tap",
            "tap",
            "multidrop",
            "Codex Kintex-7 58x55mm U4 clock-feed route (untuned)",
        ),
        (
            "kintex7_compact_58x55_tap_tuned",
            "tap_tuned",
            "multidrop",
            "Codex Kintex-7 58x55mm U4 clock-feed route (tuned)",
        ),
        (
            "kintex7_compact_58x55_guided",
            "guided",
            "fly_by",
            "Codex Kintex-7 58x55mm reserved clock guides (untuned)",
        ),
        (
            "kintex7_compact_58x55_guided_tuned",
            "guided_tuned",
            "fly_by",
            "Codex Kintex-7 58x55mm reserved clock guides (tuned)",
        ),
    )
    for bid, stem, topo, note in compact_58x55:
        rel_pcb = f"baseline_codex/kintex7/compact/results/58x55/{stem}.kicad_pcb"
        if not (root / rel_pcb).is_file():
            continue
        specs.append(
            _make_spec(
                root=root,
                board_id=bid,
                task="kintex7",
                tier="baseline_codex_compact_58x55",
                topology=topo,
                stackup="JLC04161H-3313",
                rel_pcb=rel_pcb,
                readonly=True,
                notes=note,
            )
        )

    seen_ids: set[str] = set()
    seen_paths: set[str] = set()
    for sp in specs:
        if sp.board_id in seen_ids:
            raise ValueError(f"Duplicate board_id in catalog: {sp.board_id}")
        if sp.pcb_path in seen_paths:
            raise ValueError(f"Duplicate pcb_path in catalog: {sp.pcb_path}")
        seen_ids.add(sp.board_id)
        seen_paths.add(sp.pcb_path)

    return tuple(specs)


def list_boards(
    task: Literal["all", "zynq7020", "kintex7"] = "all",
    *,
    repo_root: Optional[Union[str, Path]] = None,
) -> List[BoardSpec]:
    """Return catalog boards filtered by ``task`` (``all``, ``zynq7020``, or ``kintex7``)."""
    all_specs = build_catalog(repo_root=repo_root)
    if task == "all":
        return list(all_specs)
    if task not in ("zynq7020", "kintex7"):
        raise ValueError(f"Unknown task {task!r}; expected 'all', 'zynq7020', or 'kintex7'")
    return [sp for sp in all_specs if sp.task == task]


def get_board(
    board_id_or_path: Union[str, Path],
    *,
    repo_root: Optional[Union[str, Path]] = None,
) -> BoardSpec:
    """Lookup a catalog ``BoardSpec`` by ``board_id`` or PCB filesystem path.

    If ``board_id_or_path`` points to an arbitrary on-disk ``.kicad_pcb`` not in the
    46-board catalog, constructs an ad-hoc ``BoardSpec`` automatically.
    """
    catalog = build_catalog(repo_root=repo_root)
    by_id: Dict[str, BoardSpec] = {sp.board_id: sp for sp in catalog}
    key = str(board_id_or_path)
    if key in by_id:
        return by_id[key]

    cand_path = Path(board_id_or_path)
    if cand_path.exists():
        resolved = str(cand_path.resolve())
        for sp in catalog:
            if Path(sp.pcb_path).resolve() == Path(resolved):
                return sp
        # Ad-hoc .kicad_pcb outside catalog
        p = Path(resolved)
        low = resolved.lower()
        task: TaskName = "kintex7" if "kintex" in low else "zynq7020"
        stackup: StackupPreset = "JLC04161H-7628" if "7628" in low else "JLC04161H-3313"
        topo: TopologyMode = "fly_by"
        for t_cand, t_val in (
            ("t_topology", "t_topology"),
            ("daisy_chain", "daisy_chain"),
            ("multidrop", "multidrop"),
            ("star", "star"),
        ):
            if t_cand in low:
                topo = t_val  # type: ignore[assignment]
                break
        pro = resolve_pro_path(p, repo_root=Path(repo_root) if repo_root else None)
        is_ro = "baseline_codex" in low
        return BoardSpec(
            board_id=p.stem,
            task=task,
            tier="adhoc",
            topology=topo,
            stackup=stackup,
            pcb_path=resolved,
            pro_path=str(pro) if pro else None,
            readonly=is_ro,
            notes="Ad-hoc board evaluation",
        )

    raise KeyError(
        f"Board {board_id_or_path!r} not found in 46-board catalog or on disk."
    )


__all__ = [
    "resolve_pro_path",
    "build_catalog",
    "list_boards",
    "get_board",
]
