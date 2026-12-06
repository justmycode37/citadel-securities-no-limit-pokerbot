"""Species groups derived from modeled reproductive compatibility."""

from __future__ import annotations

import math
import heapq
from collections import Counter, defaultdict
from typing import Callable

from .genetics import Individual, distance_vector, vector_distance


def is_allocated_species_id(label: object) -> bool:
    """Return whether a label came from the monotonic species ID allocator."""
    return (
        isinstance(label, str)
        and label.startswith("sp")
        and len(label) >= 10
        and label[2:].isdigit()
    )


def next_species_identifier(counter: list[int]) -> str:
    """Allocate a stable species label using the shared monotonic ID format."""
    value = counter[0]
    counter[0] = value + 1
    return f"sp{value:08d}"


SPECIES_LABEL_GENERATION_STRIDE = 1_000_000


def mating_success_probability(
    distance: float, hybrid_strength: float = 10.0, mating_attempts: int = 3,
    selection_enabled: bool = True,
) -> float:
    """Return the probability that a pair mates successfully this season.

    This mirrors the hybrid-incompatibility acceptance step in reproduction:
    attempts are independent, and incompatibility is applied once per attempt.
    """
    if not selection_enabled:
        return 1.0
    one_attempt = math.exp(-max(0.0, float(hybrid_strength)) * max(0.0, float(distance)) ** 2)
    attempts = max(1, int(mating_attempts))
    return 1.0 - (1.0 - one_attempt) ** attempts


def mating_success_summary(
    individuals: list[Individual], hybrid_strength: float = 10.0,
    mating_attempts: int = 3, selection_enabled: bool = True,
) -> dict[str, float | int | None]:
    """Summarize expected mate acceptance within and between demes.

    Each unordered pair contributes once. Empty categories have a ``None`` mean
    instead of pretending that no possible pair means zero compatibility.
    """
    ordered = sorted(individuals, key=lambda item: item.id)
    vectors = [distance_vector(item.genome) for item in ordered]
    total = {"within": 0.0, "between": 0.0}
    counts = {"within": 0, "between": 0}
    for left in range(len(ordered)):
        for right in range(left + 1, len(ordered)):
            category = "within" if ordered[left].deme == ordered[right].deme else "between"
            probability = mating_success_probability(
                vector_distance(vectors[left], vectors[right]), hybrid_strength,
                mating_attempts, selection_enabled,
            )
            total[category] += probability
            counts[category] += 1
    return {
        "within_deme_mating_success": total["within"] / counts["within"] if counts["within"] else None,
        "within_deme_pair_count": counts["within"],
        "between_deme_mating_success": total["between"] / counts["between"] if counts["between"] else None,
        "between_deme_pair_count": counts["between"],
    }


def detect_species(
    individuals: list[Individual], genetic_threshold: float = 0.20,
    isolation_threshold: float | None = None, hybrid_strength: float = 10.0,
    generation: int | None = None, *, min_mating_success: float | None = None,
    mating_attempts: int = 3, selection_enabled: bool = True,
    label_factory: Callable[[], str] | None = None,
    return_diagnostics: bool = False,
) -> list[list[Individual]] | dict[str, object]:
    """Group individuals by complete-link reproductive compatibility.

    ``genetic_threshold`` remains accepted for config compatibility, but genetic
    distance only affects species through the same compatibility function used
    by mate acceptance. The legacy ``isolation_threshold`` argument is
    converted with ``1 - x``.

    Complete-link clustering requires every cross-group pair to clear the
    mating-success threshold before groups merge. A single compatible bridge
    therefore cannot join otherwise isolated groups through connected-component
    chaining. Clusters are merged deterministically, preferring the pair with
    the strongest weakest-link compatibility.
    """
    del genetic_threshold
    ordered = sorted(individuals, key=lambda item: item.id)
    if not ordered:
        if return_diagnostics:
            return {
                "groups": [], "species_count": 0, "species_labels": [],
                **mating_success_summary([], hybrid_strength, mating_attempts, selection_enabled),
                "within_species_mating_success": None, "within_species_pair_count": 0,
                "between_species_mating_success": None, "between_species_pair_count": 0,
                "species_mating_success": {},
            }
        return []
    if min_mating_success is None:
        minimum_success = 1.0 - float(isolation_threshold) if isolation_threshold is not None else 0.28
    else:
        minimum_success = float(min_mating_success)
    minimum_success = min(1.0, max(0.0, minimum_success))

    vectors = [distance_vector(individual.genome) for individual in ordered]
    cluster_members: dict[int, list[int]] = {index: [index] for index in range(len(ordered))}
    active = set(cluster_members)
    links: dict[tuple[int, int], float] = {}
    candidates: list[tuple[float, str, str, int, int]] = []
    for left in range(len(ordered)):
        for right in range(left + 1, len(ordered)):
            distance = vector_distance(vectors[left], vectors[right])
            success = mating_success_probability(
                distance, hybrid_strength, mating_attempts, selection_enabled,
            )
            links[(left, right)] = success
            heapq.heappush(candidates, (-success, ordered[left].id, ordered[right].id, left, right))

    def link(left: int, right: int) -> float:
        return links[(min(left, right), max(left, right))]

    next_cluster = len(ordered)
    while candidates:
        neg_success, _, _, left, right = heapq.heappop(candidates)
        success = -neg_success
        if success < minimum_success:
            break
        if left not in active or right not in active:
            continue
        merged = next_cluster
        next_cluster += 1
        cluster_members[merged] = sorted(cluster_members[left] + cluster_members[right])
        merged_first_id = ordered[cluster_members[merged][0]].id
        for other in active - {left, right}:
            # Complete linkage: all cross-group pairs must be compatible.
            merged_success = min(
                link(left, other), link(right, other),
            )
            links[(min(merged, other), max(merged, other))] = merged_success
            other_first_id = ordered[cluster_members[other][0]].id
            if merged_first_id < other_first_id:
                candidate = (-merged_success, merged_first_id, other_first_id, merged, other)
            else:
                candidate = (-merged_success, other_first_id, merged_first_id, other, merged)
            heapq.heappush(candidates, candidate)
        active.remove(left)
        active.remove(right)
        active.add(merged)

    clusters = [
        [ordered[index] for index in cluster_members[key]]
        for key in active
    ]
    clusters.sort(key=lambda members: members[0].id)

    overlaps: list[tuple[int, str, int]] = []
    for cluster_index, cluster in enumerate(clusters):
        counts = Counter(item.species for item in cluster if is_allocated_species_id(item.species))
        overlaps.extend((count, label, cluster_index) for label, count in counts.items())
    labels_by_cluster: dict[int, str] = {}
    used_labels: set[str] = set()
    for _, label, cluster_index in sorted(overlaps, key=lambda row: (-row[0], row[1], row[2])):
        if cluster_index not in labels_by_cluster and label not in used_labels:
            labels_by_cluster[cluster_index] = label
            used_labels.add(label)

    allocated_numbers = [
        int(individual.species[2:])
        for individual in ordered
        if is_allocated_species_id(individual.species)
    ]
    generation_number = max(0, int(generation or 0))
    fallback_counter = [max(
        generation_number * SPECIES_LABEL_GENERATION_STRIDE,
        max(allocated_numbers, default=-1) + 1,
    )]
    allocate_label = label_factory or (lambda: next_species_identifier(fallback_counter))
    for index, cluster in enumerate(clusters, start=1):
        label = labels_by_cluster.get(index - 1)
        if label is None:
            label = allocate_label()
        for individual in cluster:
            individual.species = label
    if not return_diagnostics:
        return clusters

    within_species_sum = 0.0
    within_species_pairs = 0
    between_species_sum = 0.0
    between_species_pairs = 0
    for left in range(len(ordered)):
        for right in range(left + 1, len(ordered)):
            success = mating_success_probability(
                vector_distance(vectors[left], vectors[right]), hybrid_strength,
                mating_attempts, selection_enabled,
            )
            if ordered[left].species == ordered[right].species:
                within_species_sum += success
                within_species_pairs += 1
            else:
                between_species_sum += success
                between_species_pairs += 1
    index_by_id = {individual.id: index for index, individual in enumerate(ordered)}
    species_success = {}
    for cluster in clusters:
        successes = [
            mating_success_probability(
                vector_distance(vectors[index_by_id[left.id]], vectors[index_by_id[right.id]]),
                hybrid_strength, mating_attempts, selection_enabled,
            )
            for index, left in enumerate(cluster)
            for right in cluster[index + 1:]
        ]
        species_success[cluster[0].species] = sum(successes) / len(successes) if successes else None
    return {
        "groups": clusters,
        "species_count": len(clusters),
        "species_labels": sorted({individual.species for individual in ordered}),
        **mating_success_summary(ordered, hybrid_strength, mating_attempts, selection_enabled),
        "within_species_mating_success": within_species_sum / within_species_pairs if within_species_pairs else None,
        "within_species_pair_count": within_species_pairs,
        "between_species_mating_success": between_species_sum / between_species_pairs if between_species_pairs else None,
        "between_species_pair_count": between_species_pairs,
        "species_mating_success": species_success,
    }


def species_by_deme(individuals: list[Individual]) -> dict[int, int]:
    groups: dict[str, set[int]] = defaultdict(set)
    for individual in individuals:
        groups[individual.species].add(individual.deme)
    result: dict[int, int] = defaultdict(int)
    for demes in groups.values():
        for deme in demes:
            result[deme] += 1
    return dict(result)
