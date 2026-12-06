"""Finite-deme ecology, selection, reproduction, and migration."""

from __future__ import annotations

import math
import random
from typing import Any

from .genetics import (
    Individual, genetic_distance, load_fitness_multiplier, make_offspring, phenotype,
)


def shrunk_bb_per_100(
    energy_history: list[float], hands_history: list[int],
    prior_variance: float = 400.0, noise_sd_per_200_hands: float = 65.0,
) -> float:
    """Estimate skill in bb/100, shrinking noisy estimates toward neutral play.

    Poker returns have a high variance. The pooled 65 bb/100 per 200 hands
    supplies a conservative noise floor; variation across seasons can only
    increase the estimated standard error. The prior is centered on zero.
    """
    observations = [
        (100.0 * float(energy) / int(hands), int(hands))
        for energy, hands in zip(energy_history, hands_history)
        if int(hands) > 0
    ]
    total_hands = sum(hands for _, hands in observations)
    if total_hands <= 0:
        return 0.0
    mean = 100.0 * sum(float(energy) for energy, hands in zip(energy_history, hands_history) if int(hands) > 0) / total_hands
    noise_variance = max(0.0, float(noise_sd_per_200_hands)) ** 2 * 200.0 / total_hands
    if len(observations) > 1:
        season_variance = sum(hands * (rate - mean) ** 2 for rate, hands in observations) / total_hands
        season_se_variance = season_variance / len(observations)
        standard_error_variance = max(noise_variance, season_se_variance)
    else:
        standard_error_variance = noise_variance
    prior_variance = max(0.0, float(prior_variance))
    shrinkage = prior_variance / (prior_variance + standard_error_variance) if prior_variance + standard_error_variance > 0 else 0.0
    return mean * shrinkage


def shrunk_paired_bb_per_100(
    score_history: list[float], hands_history: list[int],
    noise_sd_history: list[float], prior_variance: float = 1000.0,
    fallback_noise_sd_per_200_hands: float = 65.0,
) -> float:
    """Shrink centered duplicate-match scores using residual variance.

    ``score_history`` contains one candidate-minus-deme-mean bb/100 rate per
    season; the shared absolute panel offset is excluded before this function
    is called. The noise estimate for each season is the empirical standard
    deviation of paired residuals, scaled to 200 hands. Since each season can
    have a different estimate, pooled-rate variance uses corresponding hand
    weights instead of the ecology component's noise floor.
    """
    fallback_noise = max(0.0, float(fallback_noise_sd_per_200_hands))
    observations = []
    for index, (score, hands) in enumerate(zip(score_history, hands_history)):
        if int(hands) <= 0:
            continue
        noise_sd = noise_sd_history[index] if index < len(noise_sd_history) else fallback_noise
        observations.append((float(score), int(hands), max(0.0, float(noise_sd))))
    total_hands = sum(hands for _, hands, _ in observations)
    if total_hands <= 0:
        return 0.0
    mean = sum(score * hands for score, hands, _ in observations) / total_hands
    noise_variance = 200.0 * sum(
        hands * noise_sd ** 2 for _, hands, noise_sd in observations
    ) / (total_hands ** 2)
    if len(observations) > 1:
        season_variance = sum(
            hands * (score - mean) ** 2 for score, hands, _ in observations
        ) / total_hands
        season_se_variance = season_variance / len(observations)
        standard_error_variance = max(noise_variance, season_se_variance)
    else:
        standard_error_variance = noise_variance
    prior_variance = max(0.0, float(prior_variance))
    shrinkage = (
        prior_variance / (prior_variance + standard_error_variance)
        if prior_variance + standard_error_variance > 0 else 0.0
    )
    return mean * shrinkage


def energy_fitness(
    energy_bb: float, n_hands: int, strength: float,
    scale_bb_per_100: float = 10.0,
) -> float:
    """Convert a (possibly already shrunk) absolute bb/100 score to fitness."""
    bb_per_100 = 100.0 * energy_bb / max(1, n_hands)
    scale = max(1e-9, float(scale_bb_per_100))
    return math.exp(max(-3.0, min(3.0, strength * bb_per_100 / scale)))


def _weighted_choice(items: list[Individual], weights: list[float], rng: random.Random) -> Individual:
    total = sum(max(0.0, w) for w in weights)
    if not items:
        raise ValueError("cannot choose from an empty parent pool")
    if total <= 0:
        return rng.choice(items)
    point = rng.random() * total
    for item, weight in zip(items, weights):
        point -= max(0.0, weight)
        if point <= 0:
            return item
    return items[-1]


def _parent_weights(
    adults: list[Individual], choosiness_strength: float, fecundity_strength: float,
    selection_enabled: bool = True,
    load_homozygous_cost: float = 0.04,
    load_heterozygous_dominance: float = 0.1,
) -> list[float]:
    out = []
    for individual in adults:
        p = phenotype(individual.genome)
        fitness = max(1e-6, individual.fitness) if selection_enabled else 1.0
        repro = math.exp(max(-4.0, min(4.0, (p["lh_fecundity"] - 0.5) * fecundity_strength))) if selection_enabled else 1.0
        load_fitness = load_fitness_multiplier(
            individual.genome, load_homozygous_cost, load_heterozygous_dominance,
        ) if selection_enabled else 1.0
        out.append(fitness ** max(0.0, choosiness_strength) * repro * load_fitness)
    return out


def choose_mate(
    parent: Individual, candidates: list[Individual], rng: random.Random,
    hybrid_strength: float = 10.0, selection_enabled: bool = True,
    load_homozygous_cost: float = 0.04,
    load_heterozygous_dominance: float = 0.1,
    pollen_discount: float = 0.5,
    donor_pollen_availability: dict[str, float] | None = None,
) -> Individual | None:
    p = phenotype(parent.genome)
    choosiness = p["lh_choosiness"] if selection_enabled else 0.0
    assortative = p["lh_assortative"] if selection_enabled else 0.5
    weights: list[float] = []
    pollen_discount = min(1.0, max(0.0, float(pollen_discount)))
    for mate in candidates:
        dist = genetic_distance(parent.genome, mate.genome)
        # assortative=1 favors similarity; 0 favors dissimilarity.
        similarity = max(0.0, 1.0 - dist)
        preference = math.exp((2.0 * assortative - 1.0) * 3.0 * (similarity - 0.5))
        sexual_selection = math.exp(max(-3.0, min(3.0, choosiness * math.log(max(1e-6, mate.fitness)))))
        load_fitness = load_fitness_multiplier(
            mate.genome, load_homozygous_cost, load_heterozygous_dominance,
        ) if selection_enabled else 1.0
        if selection_enabled and pollen_discount > 0.0:
            pollen_availability = (
                donor_pollen_availability[mate.id]
                if donor_pollen_availability is not None
                else 1.0 - pollen_discount * phenotype(mate.genome)["lh_selfing"]
            )
        else:
            pollen_availability = 1.0
        # Compatibility is checked once at mating acceptance. Applying it here
        # too would square the hybrid penalty and distort modeled isolation.
        weights.append(preference * sexual_selection * load_fitness * pollen_availability)
    eligible = [
        (mate, weight) for mate, weight in zip(candidates, weights) if weight > 0.0
    ]
    if not eligible:
        return None
    return _weighted_choice(
        [mate for mate, _ in eligible], [weight for _, weight in eligible], rng,
    )


def reproduce_generation(
    demes: list[list[Individual]], capacities: list[int], generation: int,
    rng: random.Random, config: dict[str, Any], next_id: int,
    mutagen_multiplier: float = 1.0,
    *, reproduction_diagnostics: dict[str, Any] | None = None,
) -> tuple[list[list[Individual]], int, list[Individual]]:
    """Age/survive adults, then sample offspring until each deme approaches K.

    Parent and survival sampling are stochastic, so finite populations drift even
    when energy selection is disabled.
    """
    ecology = config.get("ecology", {})
    biology = config.get("biology", {})
    selection_enabled = bool(ecology.get("selection_enabled", True))
    survival_base = float(ecology.get("adult_survival", 0.78))
    max_age = int(ecology.get("max_age", 8))
    senescence = float(ecology.get("senescence", 0.09))
    # Fecundity selection affects first-parent sampling only; second parents
    # are chosen from the mating pool independently of fecundity. Calibrate
    # this weight against the full lifetime contribution of both gametes,
    # including the survival check that precedes every breeding season.
    fecundity_strength = float(ecology.get("fecundity_strength", 1.3))
    mutation_rate = float(biology.get("base_mutation_rate", 0.0008))
    hybrid_strength = float(biology.get("hybrid_incompatibility", 10.0))
    load_homozygous_cost = float(biology.get("load_homozygous_selection_cost", 0.04))
    load_heterozygous_dominance = float(biology.get("load_heterozygous_dominance", 0.1))
    pollen_discount = min(1.0, max(0.0, float(biology.get("pollen_discount", 0.5))))
    selfing_fallback = bool(biology.get("selfing_fallback", False))
    if reproduction_diagnostics is not None:
        for key in (
            "outcross_attempts", "outcross_failures", "outcross_mate_rejections",
            "outcross_no_eligible_donor_count", "outcross_no_mate_count",
            "outcross_fallback_selfing_count", "outcross_failed_reproduction_count",
        ):
            reproduction_diagnostics.setdefault(key, 0)
        recombination = reproduction_diagnostics.setdefault("recombination", {})
    else:
        recombination = None
    survivors_by_deme: list[list[Individual]] = []
    for deme in demes:
        survivors: list[Individual] = []
        for individual in deme:
            if not individual.energy_history:
                # Protect an unplayed individual only through its first season
                # after birth. A stranded singleton that never finds a table
                # then faces ordinary mortality instead of living forever.
                if generation <= individual.birth_generation:
                    individual.age = max(1, individual.age + 1)
                    survivors.append(individual)
                    continue
            p = phenotype(individual.genome)
            selection = math.sqrt(max(0.0, individual.fitness)) if selection_enabled else 1.0
            age_factor = math.exp(-senescence * max(0, individual.age - 1))
            longevity = max(0.35, 1.0 - 0.25 * p["lh_fecundity"]) if selection_enabled else 1.0
            load_fitness = load_fitness_multiplier(
                individual.genome, load_homozygous_cost, load_heterozygous_dominance,
            ) if selection_enabled else 1.0
            probability = min(
                0.995,
                max(0.02, survival_base * age_factor * longevity * selection),
            )
            if individual.age >= max_age:
                probability *= 0.12
            probability *= load_fitness
            if rng.random() < probability:
                individual.age += 1
                survivors.append(individual)
        survivors_by_deme.append(survivors)

    children: list[Individual] = []
    out: list[list[Individual]] = []
    for deme_index, survivors in enumerate(survivors_by_deme):
        capacity = max(0, int(capacities[deme_index]))
        adults = [item for item in survivors if item.age >= 1 and item.energy_history]
        newborns: list[Individual] = []
        if adults and len(survivors) < capacity:
            donor_pollen_availability = None
            if selection_enabled and pollen_discount > 0.0:
                donor_pollen_availability = {
                    adult.id: 1.0 - pollen_discount * phenotype(adult.genome)["lh_selfing"]
                    for adult in adults
                }
            weights = _parent_weights(
                adults, float(ecology.get("parent_selection_strength", 1.0)), fecundity_strength,
                selection_enabled, load_homozygous_cost, load_heterozygous_dominance,
            )
            if not any(weight > 0.0 for weight in weights):
                out.append(survivors[:capacity])
                continue
            for _ in range(capacity - len(survivors)):
                parent_a = _weighted_choice(adults, weights, rng)
                selfing_propensity = phenotype(parent_a.genome)["lh_selfing"]
                selfing_probability = selfing_propensity * 0.5
                selfing = rng.random() < selfing_probability
                if selfing:
                    parent_b = parent_a
                else:
                    if reproduction_diagnostics is not None:
                        reproduction_diagnostics["outcross_attempts"] += 1
                    mates = [candidate for candidate in adults if candidate.id != parent_a.id]
                    if not mates:
                        if reproduction_diagnostics is not None:
                            reproduction_diagnostics["outcross_no_mate_count"] += 1
                        parent_b = None
                    else:
                        parent_b = None
                        for _attempt in range(max(1, int(ecology.get("mating_attempts", 3)))):
                            candidate = choose_mate(
                                parent_a, mates, rng, hybrid_strength, selection_enabled,
                                load_homozygous_cost, load_heterozygous_dominance,
                                pollen_discount,
                                donor_pollen_availability,
                            )
                            if candidate is None:
                                if reproduction_diagnostics is not None:
                                    reproduction_diagnostics["outcross_no_eligible_donor_count"] += 1
                                break
                            compatibility = math.exp(-hybrid_strength * genetic_distance(parent_a.genome, candidate.genome) ** 2) if selection_enabled else 1.0
                            if rng.random() <= compatibility:
                                parent_b = candidate
                                break
                            if reproduction_diagnostics is not None:
                                reproduction_diagnostics["outcross_mate_rejections"] += 1
                    if parent_b is None:
                        if reproduction_diagnostics is not None:
                            reproduction_diagnostics["outcross_failures"] += 1
                        if selfing_fallback and rng.random() < selfing_probability:
                            parent_b = parent_a
                            if reproduction_diagnostics is not None:
                                reproduction_diagnostics["outcross_fallback_selfing_count"] += 1
                        else:
                            if reproduction_diagnostics is not None:
                                reproduction_diagnostics["outcross_failed_reproduction_count"] += 1
                            continue
                child = make_offspring(
                    f"i{next_id:09d}", parent_a, parent_b, rng, generation + 1,
                    deme_index, mutation_rate, mutagen_multiplier,
                    recombination_diagnostics=recombination,
                )
                next_id += 1
                child.energy = 0.0
                newborns.append(child)
                children.append(child)
        population = survivors + newborns
        if len(population) > capacity:
            rng.shuffle(population)
        for item in population:
            item.deme = deme_index
        out.append(population[:capacity])
    return out, next_id, children


def _proposal_cycle(proposals: list[tuple[Individual, int, int]], pending: set[int]) -> list[int] | None:
    """Find one simple directed cycle among pending migration proposals."""
    by_origin: dict[int, list[int]] = {}
    for index in pending:
        _, origin, _ = proposals[index]
        by_origin.setdefault(origin, []).append(index)
    state: dict[int, int] = {}
    node_path: list[int] = []
    edge_path: list[int] = []
    node_position: dict[int, int] = {}

    def visit(node: int) -> list[int] | None:
        state[node] = 1
        node_position[node] = len(node_path)
        node_path.append(node)
        for edge_index in by_origin.get(node, []):
            _, _, destination = proposals[edge_index]
            if state.get(destination, 0) == 0:
                edge_path.append(edge_index)
                found = visit(destination)
                if found is not None:
                    return found
                edge_path.pop()
            elif state.get(destination) == 1:
                start = node_position[destination]
                return edge_path[start:] + [edge_index]
        node_path.pop()
        node_position.pop(node, None)
        state[node] = 2
        return None

    for node in by_origin:
        if state.get(node, 0) == 0:
            found = visit(node)
            if found is not None:
                return found
    return None


def migrate(
    demes: list[list[Individual]], migration_rate: float, model: str,
    rng: random.Random, capacities: list[int], blocked_edges: set[tuple[int, int]] | None = None,
    *, proposal_sink: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Move a random fraction of organisms between demes after reproduction."""
    count = len(demes)
    if count < 2 or migration_rate <= 0:
        return []
    blocked = blocked_edges or set()
    stepping_stone = model.lower().replace("-", "_").replace(" ", "_") == "stepping_stone"
    proposals: list[tuple[Individual, int, int]] = []
    for origin, deme in enumerate(demes):
        eligible = list(deme)
        rng.shuffle(eligible)
        for individual in eligible:
            if rng.random() >= min(1.0, migration_rate):
                continue
            if stepping_stone:
                options = [
                    d for d in (origin - 1, origin + 1)
                    if 0 <= d < count and capacities[d] > 0
                    and (origin, d) not in blocked and (d, origin) not in blocked
                ]
            else:
                options = [
                    d for d in range(count) if d != origin and capacities[d] > 0
                    and (origin, d) not in blocked and (d, origin) not in blocked
                ]
            if not options:
                continue
            destination = rng.choice(options)
            proposals.append((individual, origin, destination))

    # Resolve the proposals as a single batch. A proposal into an existing
    # vacancy moves that vacancy to the source; a closed cycle can exchange
    # occupants between full demes.
    occupancy = [len(deme) for deme in demes]
    pending = set(range(len(proposals)))
    accepted: list[int] = []
    while pending:
        feasible = [
            index for index in pending
            if occupancy[proposals[index][2]] < max(0, int(capacities[proposals[index][2]]))
        ]
        if feasible:
            rng.shuffle(feasible)
            index = feasible[0]
            _, origin, destination = proposals[index]
            occupancy[origin] -= 1
            occupancy[destination] += 1
            accepted.append(index)
            pending.remove(index)
            continue
        cycle = _proposal_cycle(proposals, pending)
        if cycle is None:
            break
        for index in cycle:
            _, origin, destination = proposals[index]
            occupancy[origin] -= 1
            occupancy[destination] += 1
            accepted.append(index)
            pending.remove(index)

    # In a full destination, an incoming organism may replace one resident if
    # the return route is open. This is the model's explicit migrant-replacement
    # rule; both resulting transfers are returned and logged separately.
    accepted_ids = {proposals[index][0].id for index in accepted}
    pending_by_id = {proposals[index][0].id: index for index in pending}
    extra_moves: list[tuple[Individual, int, int]] = []
    for index in list(pending):
        individual, origin, destination = proposals[index]
        if individual.id in accepted_ids or (destination, origin) in blocked:
            continue
        residents = [
            resident for resident in demes[destination]
            if resident.id != individual.id and resident.id not in accepted_ids
            and all(resident.id != moved.id for moved, _, _ in extra_moves)
        ]
        if not residents:
            continue
        displaced = rng.choice(residents)
        accepted.append(index)
        pending.remove(index)
        accepted_ids.add(individual.id)
        accepted_ids.add(displaced.id)
        extra_moves.append((displaced, destination, origin))
        canceled = pending_by_id.get(displaced.id)
        if canceled in pending:
            pending.remove(canceled)

    accepted_set = set(accepted)
    if proposal_sink is not None:
        proposal_sink.extend(
            {"individual": individual.id, "from": origin, "to": destination,
             "realized": index in accepted_set}
            for index, (individual, origin, destination) in enumerate(proposals)
        )

    records: list[dict[str, Any]] = []
    for index in accepted:
        individual, origin, destination = proposals[index]
        demes[origin].remove(individual)
        demes[destination].append(individual)
        individual.deme = destination
        records.append({"individual": individual.id, "from": origin, "to": destination})
    for individual, origin, destination in extra_moves:
        demes[origin].remove(individual)
        demes[destination].append(individual)
        individual.deme = destination
        records.append({
            "individual": individual.id, "from": origin, "to": destination,
            "exchange_displacement": True,
        })
    return records
