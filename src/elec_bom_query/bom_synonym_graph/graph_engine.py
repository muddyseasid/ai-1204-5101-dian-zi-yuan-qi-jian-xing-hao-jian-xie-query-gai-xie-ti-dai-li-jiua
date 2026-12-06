"""Tarjan SCC cycle analyzer and controlled beam-search rewrite expander."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, replace

from ..lexicon_release_ctrl.contracts import EditionSnapshot
from ..package_normalizer.contracts import NormalizedPartQuery
from ..package_normalizer.normalizer import (
    normalize_package,
    parse_capacitance,
    parse_current,
    parse_inductance,
    parse_power,
    parse_resistance,
    parse_tolerance,
    parse_voltage,
)
from .contracts import (
    CycleReport,
    GraphEdge,
    GraphSearchConfig,
    RatingDimensionGap,
    RelaxedSeedMatch,
    RewriteCandidate,
    RewriteNode,
    RewriteTreeResult,
)

DIELECTRIC_STABILITY_RANK: dict[str, int] = {
    "C0G": 4,
    "U2J": 4,
    "X8R": 3,
    "X7R": 3,
    "X7S": 3,
    "X7T": 3,
    "X5R": 2,
    "Z5U": 1,
    "Y5V": 1,
}

DIELECTRIC_ALIAS_TO_CANONICAL: dict[str, str] = {
    "NP0": "C0G",
    "NPO": "C0G",
    "C0G": "C0G",
    "U2J": "U2J",
    "X8R": "X8R",
    "X7R": "X7R",
    "X7S": "X7S",
    "X7T": "X7T",
    "X5R": "X5R",
    "Z5U": "Z5U",
    "Y5V": "Y5V",
}

SPEC_FAMILIES: frozenset[str] = frozenset(
    {"CAP", "RES", "IND", "OPAMP", "LDO", "MCU", "LOGIC", "MOSFET", "DIODE", "TRANSISTOR"}
)

_RATING_EPS = 1e-9


@dataclass(frozen=True)
class SpecSignature:
    """Parsed dimension signature of a colon-encoded lexicon spec node."""

    node_id: str
    family: str
    package: str = ""
    quantity_dimension: str = ""
    quantity_si: float | None = None
    quantity_display: str = ""
    tolerance_pct: float | None = None
    dielectric: str = ""
    voltage_v: float | None = None
    power_w: float | None = None
    current_a: float | None = None


def parse_spec_node(node_id: str) -> SpecSignature | None:
    """Decode a deterministic spec node id (``FAMILY:PKG:QTY[:RATINGS...]``) into dimensions.

    The parser reuses the M2 SI parsers so ``2.2uH``/``2R2``, ``10mOHM``, ``50V``,
    ``2W`` and ``500mA`` all normalize to the same SI values as query tokens.
    """
    parts = node_id.split(":")
    if len(parts) < 2:
        return None
    family = parts[0].strip().upper()
    if family not in SPEC_FAMILIES:
        return None

    package = ""
    quantity_dimension = ""
    quantity_si: float | None = None
    quantity_display = ""
    tolerance_pct: float | None = None
    dielectric = ""
    voltage_v: float | None = None
    power_w: float | None = None
    current_a: float | None = None

    for segment in parts[1:]:
        seg = segment.strip()
        if not seg:
            continue
        upper = seg.upper()

        pkg = normalize_package(seg)
        if pkg is not None and pkg.canonical_code:
            package = pkg.canonical_code
            continue

        if upper in DIELECTRIC_ALIAS_TO_CANONICAL:
            dielectric = DIELECTRIC_ALIAS_TO_CANONICAL[upper]
            continue

        tol = parse_tolerance(seg)
        if tol is not None and re_full_percent_or_code(seg):
            tolerance_pct = tol
            continue

        voltage = parse_voltage(seg)
        if voltage is not None and upper.endswith("V"):
            voltage_v = voltage
            continue

        power = parse_power(seg)
        if power is not None and upper.endswith("W"):
            power_w = power.si_value
            continue

        current = parse_current(seg)
        if current is not None and upper.endswith("A"):
            current_a = current.si_value
            continue

        quantity = None
        if family == "IND":
            quantity = parse_inductance(seg)
            dimension = "INDUCTANCE"
        elif family == "RES":
            quantity = parse_resistance(seg, allow_eia=False)
            dimension = "RESISTANCE"
        elif family == "CAP":
            quantity = parse_capacitance(seg, allow_eia=False)
            dimension = "CAPACITANCE"
        else:
            quantity = parse_capacitance(seg) or parse_resistance(seg, allow_eia=False) or parse_inductance(seg)
            dimension = quantity.dimension if quantity is not None else ""
        if quantity is not None:
            quantity_dimension = dimension
            quantity_si = quantity.si_value
            quantity_display = quantity.canonical_display
            continue

    return SpecSignature(
        node_id=node_id,
        family=family,
        package=package,
        quantity_dimension=quantity_dimension,
        quantity_si=quantity_si,
        quantity_display=quantity_display,
        tolerance_pct=tolerance_pct,
        dielectric=dielectric,
        voltage_v=voltage_v,
        power_w=power_w,
        current_a=current_a,
    )


def re_full_percent_or_code(seg: str) -> bool:
    """Tolerance segments are ``1%``/``±10%`` or a standalone EIA tolerance letter."""
    stripped = seg.strip().upper()
    if stripped.endswith("%"):
        return True
    return len(stripped) == 1 and stripped in {"B", "C", "D", "F", "G", "J", "K", "M", "Z"}


class CompiledSynonymGraph:
    """Immutable adjacency graph compiled from a single lexicon edition."""

    def __init__(self, edition: EditionSnapshot) -> None:
        self.edition_id = edition.edition_id
        self.config_hash = edition.config_hash
        self.adjacency: dict[str, list[GraphEdge]] = defaultdict(list)
        nodes: set[str] = set()
        edge_count = 0

        for spec in edition.payload.synonyms:
            src_key = spec.source.strip().upper()
            tgt_key = spec.target.strip().upper()
            fwd = GraphEdge(
                source=src_key,
                target=tgt_key,
                weight=spec.weight,
                relation=spec.relation,
                package=spec.package,
                temp_grade=spec.temp_grade,
                voltage_v=spec.voltage_v,
                dielectric=spec.dielectric,
                is_reverse_synthesized=False,
            )
            self.adjacency[src_key].append(fwd)
            nodes.add(src_key)
            nodes.add(tgt_key)
            edge_count += 1

            if spec.bidirectional:
                rev = GraphEdge(
                    source=tgt_key,
                    target=src_key,
                    weight=round(spec.weight * 0.98, 6),
                    relation=spec.relation,
                    package=spec.package,
                    temp_grade=spec.temp_grade,
                    voltage_v=spec.voltage_v,
                    dielectric=spec.dielectric,
                    is_reverse_synthesized=True,
                )
                self.adjacency[tgt_key].append(rev)
                edge_count += 1

        for src in self.adjacency:
            self.adjacency[src].sort(key=lambda e: (-e.weight, e.target, e.relation))

        self.nodes = frozenset(nodes)
        self.edge_count = edge_count
        self.cycle_report = analyze_graph_cycles(self.nodes, self.adjacency)

        # Index every colon-encoded spec node by its normalized dimension signature so the
        # entry can resolve power/current/voltage variants via effective (upward) matching.
        # Parse the case-preserved declarative source (unit-prefix case is meaningful for
        # milliohm vs megaohm) but key the index by the case-folded graph node id.
        sig_by_node: dict[str, SpecSignature] = {}
        for spec in edition.payload.synonyms:
            raw_source = spec.source.strip()
            upper_id = raw_source.upper()
            if upper_id in sig_by_node:
                continue
            parsed = parse_spec_node(raw_source)
            if parsed is not None:
                sig_by_node[upper_id] = replace(parsed, node_id=upper_id)
        for node_id in sorted(nodes):
            if node_id in sig_by_node or ":" not in node_id:
                continue
            parsed = parse_spec_node(node_id)
            if parsed is not None:
                sig_by_node[node_id] = parsed
        self.spec_signatures: tuple[SpecSignature, ...] = tuple(
            sorted(sig_by_node.values(), key=lambda sig: sig.node_id)
        )
        self.spec_by_node: dict[str, SpecSignature] = dict(sig_by_node)


def analyze_graph_cycles(
    nodes: frozenset[str],
    adjacency: dict[str, list[GraphEdge]],
) -> CycleReport:
    """Run iterative Tarjan SCC algorithm to detect all synonym cycles deterministically."""
    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[tuple[str, ...]] = []
    cycle_edges = 0

    for root in sorted(nodes):
        if root in indices:
            continue
        call_stack: list[tuple[str, int]] = [(root, 0)]
        indices[root] = index_counter
        lowlink[root] = index_counter
        index_counter += 1
        stack.append(root)
        on_stack.add(root)

        while call_stack:
            node, edge_idx = call_stack[-1]
            edges = adjacency.get(node, [])
            if edge_idx < len(edges):
                call_stack[-1] = (node, edge_idx + 1)
                neighbor = edges[edge_idx].target
                if neighbor not in indices:
                    indices[neighbor] = index_counter
                    lowlink[neighbor] = index_counter
                    index_counter += 1
                    stack.append(neighbor)
                    on_stack.add(neighbor)
                    call_stack.append((neighbor, 0))
                elif neighbor in on_stack:
                    cycle_edges += 1
                    if indices[neighbor] < lowlink[node]:
                        lowlink[node] = indices[neighbor]
            else:
                call_stack.pop()
                if call_stack:
                    parent, _ = call_stack[-1]
                    if lowlink[node] < lowlink[parent]:
                        lowlink[parent] = lowlink[node]
                if lowlink[node] == indices[node]:
                    comp: list[str] = []
                    while True:
                        member = stack.pop()
                        on_stack.remove(member)
                        comp.append(member)
                        if member == node:
                            break
                    has_self_loop = any(e.target == node for e in adjacency.get(node, []))
                    if len(comp) > 1 or has_self_loop:
                        sccs.append(tuple(sorted(comp)))

    sccs.sort()
    return CycleReport(
        scc_cycles=tuple(sccs),
        cycle_edge_count=cycle_edges,
        total_nodes=len(nodes),
        total_edges=sum(len(v) for v in adjacency.values()),
    )


def _dielectric_stable_enough(req_dielectric: str, cand_dielectric: str) -> bool:
    """A candidate dielectric may be equal/higher stability but never a downgrade."""
    req_rank = DIELECTRIC_STABILITY_RANK.get(req_dielectric, 0)
    cand_rank = DIELECTRIC_STABILITY_RANK.get(cand_dielectric, 0)
    if req_rank > 0 and cand_rank > 0 and cand_rank < req_rank:
        return False
    return True


def _edge_rating_value(edge: GraphEdge, source_sig: SpecSignature | None, dimension: str) -> float:
    """Resolve a candidate rating from the edge attrs, falling back to its spec node encoding."""
    edge_value = float(getattr(edge, dimension, 0.0) or 0.0)
    if edge_value > 0.0:
        return edge_value
    if source_sig is not None:
        spec_value = getattr(source_sig, dimension, None)
        if spec_value is not None and spec_value > 0.0:
            return float(spec_value)
    return 0.0


def _passes_electrical_guard(
    edge: GraphEdge,
    query: NormalizedPartQuery,
    source_sig: SpecSignature | None = None,
) -> bool:
    """Prevent semantic drift across incompatible voltage/power/current, dielectric, or package."""
    if query.voltage_v is not None:
        cand_v = _edge_rating_value(edge, source_sig, "voltage_v")
        if cand_v > 0.0 and cand_v + _RATING_EPS < query.voltage_v:
            return False
    if query.power_rating is not None:
        req_p = query.power_rating.si_value
        cand_p = _edge_rating_value(edge, source_sig, "power_w")
        if cand_p > 0.0 and cand_p + _RATING_EPS < req_p:
            return False
    if query.current_rating is not None:
        req_i = query.current_rating.si_value
        cand_i = _edge_rating_value(edge, source_sig, "current_a")
        if cand_i > 0.0 and cand_i + _RATING_EPS < req_i:
            return False
    if query.dielectric and edge.dielectric:
        if not _dielectric_stable_enough(query.dielectric, edge.dielectric):
            return False
    if query.package_spec and edge.package:
        if query.package_spec.package_family == "SMD_CHIP" and edge.package != query.package_spec.canonical_code:
            return False
    return True


@dataclass(frozen=True)
class ResolvedSpecSeed:
    """A graph spec node selected as an effective match for the normalized query."""

    signature: SpecSignature
    match: RelaxedSeedMatch


def _spec_outgoing_rating(graph: CompiledSynonymGraph, node_id: str, dimension: str) -> float | None:
    """Infer a spec node's rating from its outgoing component edges when the node id omits it."""
    values = [float(getattr(e, dimension, 0.0) or 0.0) for e in graph.adjacency.get(node_id, [])]
    positive = [v for v in values if v > 0.0]
    return max(positive) if positive else None


def resolve_effective_spec_seeds(
    graph: CompiledSynonymGraph,
    query: NormalizedPartQuery,
    config: GraphSearchConfig,
    existing_seeds: frozenset[str] | set[str],
) -> tuple[tuple[ResolvedSpecSeed, ...], int]:
    """Match normalized query dimensions against graph spec nodes.

    Fixed dimensions (family/package/base quantity/tolerance/dielectric) must agree; rating
    dimensions (voltage/power/current) use upward compatibility: a higher-rated candidate is
    a valid substitute (rescues scarce parts), a lower-rated one is drift and is rejected.
    Returns the bounded deterministic seed list and the count of downgrade rejections.
    """
    if not config.enable_rating_relaxation:
        return (), 0
    if query.component_family == "GENERIC":
        return (), 0
    has_dimension = (
        query.package_spec is not None
        or query.primary_quantity is not None
        or query.voltage_v is not None
        or query.power_rating is not None
        or query.current_rating is not None
    )
    if not has_dimension:
        return (), 0

    q_package = query.package_spec.canonical_code if query.package_spec else ""
    q_quantity = query.primary_quantity
    q_tolerance = query.tolerance_pct
    q_dielectric = query.dielectric
    q_voltage = query.voltage_v
    q_power = query.power_rating.si_value if query.power_rating else None
    q_current = query.current_rating.si_value if query.current_rating else None

    resolved: list[ResolvedSpecSeed] = []
    downgraded = 0

    for sig in graph.spec_signatures:
        if sig.node_id in existing_seeds:
            continue
        if sig.family != query.component_family:
            continue
        if q_package and sig.package and sig.package != q_package:
            continue
        if q_quantity is not None:
            if sig.quantity_si is None or sig.quantity_dimension != q_quantity.dimension:
                continue
            if not math.isclose(sig.quantity_si, q_quantity.si_value, rel_tol=1e-6, abs_tol=1e-12):
                continue
        if q_tolerance is not None and sig.tolerance_pct is not None:
            if abs(sig.tolerance_pct - q_tolerance) > 1e-9:
                continue
        if q_dielectric and sig.dielectric and not _dielectric_stable_enough(q_dielectric, sig.dielectric):
            continue
        # A spec node with no outgoing synonym edges cannot yield candidates.
        if not graph.adjacency.get(sig.node_id):
            continue

        gaps: list[RatingDimensionGap] = []
        relaxed_dims: list[str] = []
        rejected = False
        rating_probes = (
            ("voltage", q_voltage, sig.voltage_v, "voltage_v"),
            ("power", q_power, sig.power_w, "power_w"),
            ("current", q_current, sig.current_a, "current_a"),
        )
        for dimension, requested, node_value, edge_attr in rating_probes:
            if requested is None:
                continue
            candidate_value = node_value
            if candidate_value is None:
                candidate_value = _spec_outgoing_rating(graph, sig.node_id, edge_attr)
            if candidate_value is None:
                # Lexicon encoding carries no rating for this dimension; do not fabricate a guard.
                continue
            if candidate_value + _RATING_EPS < requested:
                rejected = True
                downgraded += 1
                break
            if candidate_value > requested + _RATING_EPS:
                ratio = candidate_value / requested if requested > 0 else float("inf")
                gaps.append(
                    RatingDimensionGap(
                        dimension=dimension,
                        requested_si=requested,
                        candidate_si=candidate_value,
                        upward_ratio=ratio,
                    )
                )
                relaxed_dims.append(dimension)

        if rejected:
            continue

        is_relaxed = bool(relaxed_dims)
        match = RelaxedSeedMatch(
            spec_node=sig.node_id,
            match_mode="RATING_RELAXED" if is_relaxed else "EFFECTIVE_EXACT",
            relaxed_dimensions=tuple(relaxed_dims),
            gaps=tuple(gaps),
            seed_weight=config.rating_relaxation_seed_decay if is_relaxed else 1.0,
        )
        resolved.append(ResolvedSpecSeed(signature=sig, match=match))

    resolved.sort(
        key=lambda item: (
            1 if item.match.match_mode == "RATING_RELAXED" else 0,
            len(item.match.relaxed_dimensions),
            max((gap.upward_ratio for gap in item.match.gaps), default=1.0),
            item.signature.node_id,
        )
    )
    if config.max_relaxed_spec_seeds > 0:
        resolved = resolved[: config.max_relaxed_spec_seeds]
    return tuple(resolved), downgraded


def _rating_guard_violation(
    edge: GraphEdge,
    query: NormalizedPartQuery,
    source_sig: SpecSignature | None,
) -> bool:
    """Return True when a rating dimension (voltage/power/current) would drift downward."""
    if query.voltage_v is not None:
        cand_v = _edge_rating_value(edge, source_sig, "voltage_v")
        if cand_v > 0.0 and cand_v + _RATING_EPS < query.voltage_v:
            return True
    if query.power_rating is not None:
        cand_p = _edge_rating_value(edge, source_sig, "power_w")
        if cand_p > 0.0 and cand_p + _RATING_EPS < query.power_rating.si_value:
            return True
    if query.current_rating is not None:
        cand_i = _edge_rating_value(edge, source_sig, "current_a")
        if cand_i > 0.0 and cand_i + _RATING_EPS < query.current_rating.si_value:
            return True
    return False


def expand_rewrite_tree(
    graph: CompiledSynonymGraph,
    query: NormalizedPartQuery,
    config: GraphSearchConfig,
) -> RewriteTreeResult:
    """Execute bounded beam search with path-cycle guards and electrical drift pruning."""
    seeds = [s.upper() for s in query.lookup_seeds]
    tree_nodes: list[RewriteNode] = []
    best_by_part: dict[str, RewriteCandidate] = {}
    cycle_breaks = 0
    pruned_by_beam = 0
    pruned_by_electrical = 0
    pruned_by_rating = 0
    node_seq = 0

    frontier: list[RewriteNode] = []
    for seed in seeds:
        is_spec_node = ":" in seed
        node_seq += 1
        root_node = RewriteNode(
            node_id=f"n{node_seq}",
            part_code=seed,
            parent_part="",
            depth=0,
            edge_weight=1.0,
            cumulative_weight=1.0,
            relation="SEED_SPEC" if is_spec_node else "SEED_MPN",
            package=query.package_spec.canonical_code if query.package_spec else "",
            temp_grade=query.temp_spec.grade.value if query.temp_spec else "UNKNOWN",
            voltage_v=query.voltage_v or 0.0,
            dielectric=query.dielectric,
            path=(seed,),
            power_w=query.power_rating.si_value if query.power_rating else 0.0,
            current_a=query.current_rating.si_value if query.current_rating else 0.0,
        )
        tree_nodes.append(root_node)
        frontier.append(root_node)
        if not is_spec_node:
            best_by_part[seed] = RewriteCandidate(
                part_code=seed,
                cumulative_weight=1.0,
                best_depth=0,
                relation="DIRECT_MPN",
                package=root_node.package,
                temp_grade=root_node.temp_grade,
                voltage_v=root_node.voltage_v,
                dielectric=root_node.dielectric,
                lineage_path=(seed,),
                is_direct_seed=True,
                power_w=root_node.power_w,
                current_a=root_node.current_a,
            )

    # Dimension-normalized effective matching: exact-rating spec nodes and bounded
    # upward-relaxed higher-rated variants become additional rewrite-tree roots.
    resolved_seeds, seed_downgrades = resolve_effective_spec_seeds(graph, query, config, set(seeds))
    pruned_by_rating += seed_downgrades
    relaxed_matches: list[RelaxedSeedMatch] = []
    for resolved in resolved_seeds:
        sig = resolved.signature
        match = resolved.match
        node_seq += 1
        root_node = RewriteNode(
            node_id=f"n{node_seq}",
            part_code=sig.node_id,
            parent_part="",
            depth=0,
            edge_weight=1.0,
            cumulative_weight=match.seed_weight,
            relation="SEED_SPEC",
            package=sig.package or (query.package_spec.canonical_code if query.package_spec else ""),
            temp_grade=query.temp_spec.grade.value if query.temp_spec else "UNKNOWN",
            voltage_v=sig.voltage_v if sig.voltage_v is not None else (query.voltage_v or 0.0),
            dielectric=sig.dielectric or query.dielectric,
            path=(sig.node_id,),
            power_w=sig.power_w if sig.power_w is not None else (query.power_rating.si_value if query.power_rating else 0.0),
            current_a=sig.current_a if sig.current_a is not None else (query.current_rating.si_value if query.current_rating else 0.0),
            match_mode=match.match_mode,
            relaxed_dimensions=match.relaxed_dimensions,
        )
        tree_nodes.append(root_node)
        frontier.append(root_node)
        relaxed_matches.append(match)

    for depth in range(1, config.max_hops + 1):
        if not frontier:
            break
        next_candidates: list[RewriteNode] = []
        for parent in frontier:
            edges = graph.adjacency.get(parent.part_code, [])
            source_sig = graph.spec_by_node.get(parent.part_code)
            for edge in edges:
                # never revisit any ancestor already on this derivation path
                if edge.target in parent.path:
                    cycle_breaks += 1
                    continue
                if config.enforce_electrical_guard and not _passes_electrical_guard(edge, query, source_sig):
                    pruned_by_electrical += 1
                    if _rating_guard_violation(edge, query, source_sig):
                        pruned_by_rating += 1
                    continue

                decay_factor = config.hop_decay ** (depth - 1)
                cum_w = parent.cumulative_weight * edge.weight * decay_factor
                if cum_w < config.min_cumulative_weight:
                    pruned_by_beam += 1
                    continue

                node_seq += 1
                child = RewriteNode(
                    node_id=f"n{node_seq}",
                    part_code=edge.target,
                    parent_part=parent.part_code,
                    depth=depth,
                    edge_weight=edge.weight,
                    cumulative_weight=cum_w,
                    relation=edge.relation,
                    package=edge.package,
                    temp_grade=edge.temp_grade,
                    voltage_v=_edge_rating_value(edge, source_sig, "voltage_v"),
                    dielectric=edge.dielectric,
                    path=parent.path + (edge.target,),
                    power_w=_edge_rating_value(edge, source_sig, "power_w"),
                    current_a=_edge_rating_value(edge, source_sig, "current_a"),
                    match_mode=parent.match_mode,
                    relaxed_dimensions=parent.relaxed_dimensions,
                )
                next_candidates.append(child)

        # deterministic top-beam truncation per hop prevents combinatorial blowup
        next_candidates.sort(key=lambda n: (-n.cumulative_weight, n.depth, n.part_code, n.path))
        if len(next_candidates) > config.beam_width:
            pruned_by_beam += len(next_candidates) - config.beam_width
            next_candidates = next_candidates[: config.beam_width]

        frontier = []
        for node in next_candidates:
            tree_nodes.append(node)
            frontier.append(node)
            if ":" in node.part_code:
                continue
            existing = best_by_part.get(node.part_code)
            if existing is None or node.cumulative_weight > existing.cumulative_weight:
                best_by_part[node.part_code] = RewriteCandidate(
                    part_code=node.part_code,
                    cumulative_weight=node.cumulative_weight,
                    best_depth=node.depth,
                    relation=node.relation,
                    package=node.package,
                    temp_grade=node.temp_grade,
                    voltage_v=node.voltage_v,
                    dielectric=node.dielectric,
                    lineage_path=node.path,
                    is_direct_seed=False,
                    power_w=node.power_w,
                    current_a=node.current_a,
                    match_mode=node.match_mode,
                    relaxed_dimensions=node.relaxed_dimensions,
                )

    ordered_candidates = sorted(
        best_by_part.values(),
        key=lambda c: (-c.cumulative_weight, c.best_depth, c.part_code),
    )
    if len(ordered_candidates) > config.max_total_candidates:
        pruned_by_beam += len(ordered_candidates) - config.max_total_candidates
        ordered_candidates = ordered_candidates[: config.max_total_candidates]

    return RewriteTreeResult(
        edition_id=graph.edition_id,
        config_hash=graph.config_hash,
        seeds=tuple(seeds),
        tree_nodes=tuple(tree_nodes),
        candidates=tuple(ordered_candidates),
        cycle_breaks=cycle_breaks,
        pruned_by_beam=pruned_by_beam,
        pruned_by_electrical_guard=pruned_by_electrical,
        cache_hit=False,
        cycle_report=graph.cycle_report,
        relaxed_seeds=tuple(relaxed_matches),
        pruned_by_rating_guard=pruned_by_rating,
    )
