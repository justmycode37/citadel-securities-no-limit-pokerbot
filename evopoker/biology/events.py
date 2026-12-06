"""Configurable ecological disturbances and measured event records."""

from __future__ import annotations

import math
import random
from copy import deepcopy
from typing import Any, Callable

from .genetics import (
    GENE_NAMES, STRATEGY_GENES, Individual, attach_kinship_matrix, clone_individual,
    genetic_distance, random_genome, transfer_segment,
)
from .metrics import allele_diversity


EVENT_NAMES = (
    "bottleneck", "founder_effect", "mass_extinction", "meteor", "epidemic",
    "climate_shift", "invasive_species", "mutagen_burst", "horizontal_gene_transfer",
    "resource_boom_famine", "continental_drift",
)


def population_heterozygosity(demes: list[list[Individual]]) -> float:
    individuals = [ind for deme in demes for ind in deme]
    return allele_diversity(individuals, GENE_NAMES)


def _effect(before_n: int, before_h: float, demes: list[list[Individual]]) -> dict[str, float | int]:
    after_n = sum(map(len, demes))
    after_h = population_heterozygosity(demes)
    return {
        "population_before": before_n, "population_after": after_n,
        "heterozygosity_before": before_h, "heterozygosity_after": after_h,
        "heterozygosity_change": after_h - before_h,
    }


def _local_effects(
    before: list[tuple[int, float]], affected: set[int], demes: list[list[Individual]],
) -> list[dict[str, float | int]]:
    rows = []
    for index in sorted(affected):
        if not 0 <= index < len(demes):
            continue
        before_n, before_h = before[index]
        after_n = len(demes[index])
        after_h = allele_diversity(demes[index], GENE_NAMES)
        rows.append({
            "deme": index,
            "population_before": before_n,
            "population_after": after_n,
            "heterozygosity_before": before_h,
            "heterozygosity_after": after_h,
            "heterozygosity_change": after_h - before_h,
        })
    return rows


def _stochastic_round(value: float, rng: random.Random) -> int:
    """Round a nonnegative expected count without a systematic downward bias."""
    value = max(0.0, float(value))
    whole = math.floor(value)
    return whole + int(rng.random() < value - whole)


def _reset_score_history(individual: Individual) -> None:
    """Discard fitness observations that describe a pre-transfer phenotype."""
    for name in (
        "energy_history", "hands_history",
        "within_deme_energy_history", "within_deme_hands_history",
        "within_deme_ranking_history", "duplicate_score_history",
        "duplicate_panel_score_history", "duplicate_hands_history",
        "duplicate_noise_history", "duplicate_ranking_history",
    ):
        setattr(individual, name, [])
    individual.fitness = 1.0


def _immigrant(
    source: Individual, new_id: Callable[[], str], generation: int, deme: int,
    rng: random.Random, fresh_founder: bool = False,
    birth_mode: str = "immigrant",
) -> Individual:
    if fresh_founder:
        immigrant = Individual(
            new_id(), random_genome(rng, len(source.genome.get("load", []))), age=0,
            birth_generation=generation, deme=deme, parents=(None, None),
            founder="random", species="founder", ancestry={"neon": 0.0, "sol": 0.0, "opus": 0.0, "random": 1.0},
            birth_mode=birth_mode,
            founder_genome_origin="fresh_random_draw",
        )
        if isinstance(source.kinship, dict) and source.kinship:
            attach_kinship_matrix([immigrant], source.kinship)
        return immigrant
    return clone_individual(source, new_id(), generation, deme, birth_mode=birth_mode)


def prepare_environment(
    runtime: dict[str, Any], base_climate: dict[str, Any], base_capacities: list[int],
    generation: int,
) -> tuple[dict[str, Any], list[int], float, set[tuple[int, int]]]:
    """Resolve still-active temporary event effects for this generation."""
    runtime.setdefault("climate_shifts", [])
    runtime.setdefault("capacity_changes", [])
    runtime.setdefault("mutagen_bursts", [])
    runtime.setdefault("migration_cuts", [])
    for key in ("climate_shifts", "capacity_changes", "mutagen_bursts", "migration_cuts"):
        runtime[key] = [x for x in runtime[key] if x["until"] >= generation]
    climate = dict(base_climate)
    if runtime["climate_shifts"]:
        # Most recent shift wins; each event is a temporary full environment overlay.
        climate.update(runtime["climate_shifts"][-1]["values"])
    capacities = list(base_capacities)
    capacity_factors = [1.0 for _ in capacities]
    for change in runtime["capacity_changes"]:
        affected = range(len(capacities)) if change.get("deme") is None else [change["deme"]]
        for idx in affected:
            capacity_factors[idx] *= float(change["factor"])
    capacities = [max(1, int(round(base_capacities[i] * capacity_factors[i]))) for i in range(len(capacities))]
    mutagen = math.prod(x["factor"] for x in runtime["mutagen_bursts"]) if runtime["mutagen_bursts"] else 1.0
    blocked: set[tuple[int, int]] = set()
    for cut in runtime["migration_cuts"]:
        a, b = cut["edge"]
        blocked.add((a, b))
        blocked.add((b, a))
    return climate, capacities, mutagen, blocked


def apply_events(
    demes: list[list[Individual]], generation: int, event_config: dict[str, Any],
    runtime: dict[str, Any], rng: random.Random, new_id: Callable[[], str],
    founder_pool: list[Individual] | None = None, base_climate: dict[str, Any] | None = None,
    base_capacities: list[int] | None = None, load_loci: int = 24,
) -> tuple[dict[str, Any], dict[str, Any], list[int], float, set[tuple[int, int]], list[dict[str, Any]]]:
    """Apply independently sampled events and return active environment + logs."""
    resolved_base_capacities = list(base_capacities) if base_capacities else [48] * len(demes)
    climate, capacities, mutagen, blocked = prepare_environment(
        runtime, base_climate or {"stack_bb": 100.0, "ante_bb": 0.0, "table_size": 6},
        resolved_base_capacities, generation,
    )
    logs: list[dict[str, Any]] = []
    for name in EVENT_NAMES:
        spec = event_config.get(name, {})
        probability = float(spec.get("probability", 0.0)) if spec.get("enabled", True) else 0.0
        if probability <= 0 or rng.random() >= min(1.0, probability):
            continue
        params = dict(spec.get("parameters", {}))
        before_n, before_h = sum(map(len, demes)), population_heterozygosity(demes)
        before_demes = [
            (len(deme), allele_diversity(deme, GENE_NAMES))
            for deme in demes
        ]
        affected_demes: set[int] = set()
        had_effect = False
        chosen_deme = rng.randrange(len(demes)) if demes else 0

        if name == "bottleneck" and demes:
            source = demes[chosen_deme]
            survivors = max(1, int(params.get("survivors", 4)))
            params["survivors"] = survivors
            original_size = len(source)
            rng.shuffle(source)
            del source[survivors:]
            had_effect = len(source) < original_size
            if had_effect:
                affected_demes.add(chosen_deme)
        elif name == "founder_effect" and demes:
            target = int(params.get("target_deme", chosen_deme)) % len(demes)
            sources = [x for i, deme in enumerate(demes) if i != target for x in deme]
            count = max(1, int(params.get("founders", 3)))
            wipe_target = bool(params.get("wipe_target", True))
            fresh = bool(params.get("fresh_founder", False))
            params.update({"target_deme": target, "founders": count, "wipe_target": wipe_target, "fresh_founder": fresh})
            if wipe_target:
                demes[target].clear()
            birth_mode = "founder" if fresh else "clone"
            for _ in range(count):
                if sources:
                    source = rng.choice(sources)
                    demes[target].append(_immigrant(source, new_id, generation, target, rng, fresh, birth_mode))
                elif founder_pool:
                    source = rng.choice(founder_pool)
                    demes[target].append(_immigrant(source, new_id, generation, target, rng, fresh, "founder"))
                else:
                    demes[target].append(Individual(new_id(), random_genome(rng, load_loci), age=1, birth_generation=generation, deme=target, species="founder", ancestry={"neon": 0.0, "sol": 0.0, "opus": 0.0, "random": 1.0}, birth_mode="founder", founder_genome_origin="fresh_random_draw"))
            chosen_deme = target
            had_effect = True
            affected_demes.add(target)
        elif name == "mass_extinction" and demes:
            mode = params.get("mode", "energy_quantile")
            target = demes[chosen_deme]
            params["mode"] = mode
            if mode == "gene_threshold":
                gene = str(params.get("gene", "agg_river_bluff"))
                threshold = float(params.get("threshold", 0.8))
                params.update({"gene": gene, "threshold": threshold})
                remove = [x for x in target if x.phenotype().get(gene, 0.0) >= threshold]
            else:
                quantile = min(0.95, max(0.0, float(params.get("energy_quantile", 0.25))))
                params["energy_quantile"] = quantile
                energies = sorted(x.energy for x in target)
                eligible_count = min(max(0, len(target) - 1), max(1, int(math.ceil(quantile * len(target))))) if target else 0
                cutoff = energies[eligible_count - 1] if eligible_count else 0.0
                params["energy_cutoff"] = cutoff
                below = [x for x in target if x.energy < cutoff]
                tied = [x for x in target if x.energy == cutoff]
                rng.shuffle(tied)
                remove = below + tied[:max(0, eligible_count - len(below))]
                params["eligible_count"] = len(remove)
                params["cutoff_ties"] = len(tied)
            fraction = min(1.0, max(0.0, float(params.get("kill_fraction", 1.0))))
            params["kill_fraction"] = fraction
            rng.shuffle(remove)
            n_doomed = int(len(remove) * fraction)
            if fraction > 0 and remove and n_doomed == 0:
                n_doomed = 1
            maximum_mortality = min(0.95, max(0.0, float(params.get("max_mortality_fraction", 0.5))))
            params["max_mortality_fraction"] = maximum_mortality
            mortality_cap = max(0, min(len(target) - 1, int(len(target) * maximum_mortality)))
            n_doomed = min(n_doomed, mortality_cap)
            params["killed"] = n_doomed
            doomed = set(x.id for x in remove[:n_doomed])
            demes[chosen_deme] = [x for x in target if x.id not in doomed]
            had_effect = bool(doomed)
            if had_effect:
                affected_demes.add(chosen_deme)
        elif name == "meteor":
            fraction = min(0.95, max(0.0, float(params.get("fraction", 0.25))))
            params["fraction"] = fraction
            killed_by_deme = []
            for index, deme in enumerate(demes):
                original_size = len(deme)
                rng.shuffle(deme)
                survivors = max(0, len(deme) - int(round(len(deme) * fraction)))
                del deme[survivors:]
                killed = original_size - len(deme)
                killed_by_deme.append(killed)
                if killed:
                    affected_demes.add(index)
            params["killed_by_deme"] = killed_by_deme
            params["killed"] = sum(killed_by_deme)
            had_effect = bool(params["killed"])
            # A catastrophe is population-wide; the random setup deme is not
            # the event's scope.
            chosen_deme = None
        elif name == "epidemic" and any(demes):
            populated_demes = [index for index, deme in enumerate(demes) if deme]
            chosen_deme = rng.choice(populated_demes)
            target = demes[chosen_deme]
            if target:
                threshold = max(0.0, float(params.get("genotype_distance", 0.08)))
                params["genotype_distance"] = threshold
                clusters: list[list[Individual]] = []
                for item in sorted(target, key=lambda value: value.id):
                    matching = [
                        (sum(genetic_distance(item.genome, member.genome) for member in cluster) / len(cluster), cluster)
                        for cluster in clusters
                        if all(genetic_distance(item.genome, member.genome) <= threshold for member in cluster)
                    ]
                    if matching:
                        min(matching, key=lambda pair: pair[0])[1].append(item)
                    else:
                        clusters.append([item])
                common = max(clusters, key=len)
                fraction = min(1.0, max(0.0, float(params.get("kill_fraction", 0.5))))
                params["kill_fraction"] = fraction
                rng.shuffle(common)
                maximum_mortality = min(0.95, max(0.0, float(params.get("max_mortality_fraction", 0.5))))
                params["max_mortality_fraction"] = maximum_mortality
                mortality_cap = max(0, min(len(target) - 1, _stochastic_round(len(target) * maximum_mortality, rng)))
                n_doomed = min(mortality_cap, _stochastic_round(len(common) * fraction, rng))
                params["cluster_size"] = len(common)
                params["killed"] = n_doomed
                doomed = {x.id for x in common[:n_doomed]}
                demes[chosen_deme] = [x for x in target if x.id not in doomed]
                had_effect = bool(doomed)
                if had_effect:
                    affected_demes.add(chosen_deme)
        elif name == "climate_shift":
            duration = max(1, int(params.get("duration", 3)))
            choices = params.get("climates")
            if choices:
                values = dict(rng.choice(choices))
            else:
                values = dict(params.get("climate", {}))
                if not values:
                    values = dict(rng.choice([
                        {"stack_bb": 15.0, "ante_bb": 0.0, "table_size": 6},
                        {"stack_bb": 25.0, "ante_bb": 0.0, "table_size": 5},
                        {"stack_bb": 40.0, "ante_bb": 0.5, "table_size": 6},
                        {"stack_bb": 200.0, "ante_bb": 0.0, "table_size": 4},
                    ]))
            values.setdefault("stack_bb", climate["stack_bb"])
            values.setdefault("ante_bb", climate.get("ante_bb", 0.0))
            values.setdefault("table_size", climate.get("table_size", 6))
            params.update({"duration": duration, "climate": values})
            runtime["climate_shifts"].append({"until": generation + duration - 1, "values": values})
            had_effect = values != climate
            if had_effect:
                affected_demes.update(range(len(demes)))
            climate.update(values)
            chosen_deme = None
        elif name == "invasive_species" and demes:
            count = max(1, int(params.get("immigrants", 3)))
            target = int(params.get("target_deme", chosen_deme)) % len(demes)
            fresh = bool(params.get("fresh_founder", False))
            params.update({"immigrants": count, "target_deme": target, "fresh_founder": fresh})
            sources = founder_pool or [x for deme in demes for x in deme]
            for _ in range(count):
                if sources:
                    source = rng.choice(sources)
                    demes[target].append(_immigrant(source, new_id, generation, target, rng, fresh, "immigrant"))
                else:
                    demes[target].append(Individual(new_id(), random_genome(rng, load_loci), age=1, birth_generation=generation, deme=target, species="invader", ancestry={"neon": 0.0, "sol": 0.0, "opus": 0.0, "random": 1.0}, birth_mode="immigrant", founder_genome_origin="fresh_random_draw"))
            chosen_deme = target
            had_effect = count > 0
            if had_effect:
                affected_demes.add(target)
        elif name == "mutagen_burst":
            duration = max(1, int(params.get("duration", 2)))
            factor = max(1.0, float(params.get("factor", 10.0)))
            params.update({"duration": duration, "factor": factor})
            runtime["mutagen_bursts"].append({"until": generation + duration - 1, "factor": factor})
            mutagen *= factor
            had_effect = factor > 1.0
            if had_effect:
                affected_demes.update(range(len(demes)))
            chosen_deme = None
        elif name == "horizontal_gene_transfer" and sum(map(len, demes)) >= 2:
            all_individuals = [x for deme in demes for x in deme]
            recipient = rng.choice(all_individuals)
            candidates = [x for x in all_individuals if x.id != recipient.id]
            donor = max(candidates, key=lambda x: genetic_distance(recipient.genome, x.genome))
            recipient_genome = deepcopy(recipient.genome)
            phenotype_before = recipient.phenotype()
            params.update(transfer_segment(recipient, donor, rng))
            had_effect = recipient.genome != recipient_genome
            phenotype_after = recipient.phenotype() if had_effect else {}
            strategy_phenotype_changed = any(
                phenotype_before.get(gene) != phenotype_after.get(gene)
                for gene in STRATEGY_GENES
            ) if had_effect else False
            if strategy_phenotype_changed:
                _reset_score_history(recipient)
            chosen_deme = recipient.deme
            if had_effect:
                affected_demes.add(recipient.deme)
            params.update({
                "recipient": recipient.id,
                "donor": donor.id,
                "recipient_deme": recipient.deme,
                "donor_deme": donor.deme,
                "strategy_phenotype_changed": strategy_phenotype_changed,
                "score_history_reset": strategy_phenotype_changed,
            })
        elif name == "resource_boom_famine" and capacities:
            duration = max(1, int(params.get("duration", 3)))
            if "factor" in params:
                factor = float(params["factor"])
                outcome = "boom" if factor >= 1.0 else "famine"
            else:
                outcome = rng.choice(["boom", "famine"])
                factor = float(params.get("boom_factor", 1.5) if outcome == "boom" else params.get("famine_factor", 0.5))
            factor = min(3.0, max(0.2, factor))
            selected = params.get("deme")
            selected = None if selected is None else int(selected)
            if selected is not None and not 0 <= selected < len(capacities):
                selected = None
            params.update({"duration": duration, "factor": factor, "deme": selected, "outcome": outcome})
            runtime["capacity_changes"].append({"until": generation + duration - 1, "factor": factor, "deme": selected})
            original_capacities = list(capacities)
            capacities = prepare_environment(
                runtime,
                base_climate or {"stack_bb": 100.0, "ante_bb": 0.0, "table_size": 6},
                resolved_base_capacities,
                generation,
            )[1]
            had_effect = capacities != original_capacities
            if had_effect:
                affected_demes.update(
                    i for i, (before_capacity, after_capacity) in enumerate(zip(original_capacities, capacities))
                    if before_capacity != after_capacity
                )
            chosen_deme = selected
        elif name == "continental_drift" and len(demes) >= 2:
            duration = max(1, int(params.get("duration", 5)))
            if "edge" in params:
                raw_edges = [list(params["edge"])]
                isolated = None
            else:
                raw_isolated = params.get("isolated_demes")
                if raw_isolated is None:
                    subset_size = max(1, min(len(demes) - 1, int(params.get("subset_size", max(1, len(demes) // 2)))))
                    isolated = sorted(rng.sample(range(len(demes)), subset_size))
                else:
                    isolated = sorted({int(index) for index in raw_isolated if 0 <= int(index) < len(demes)})
                outside = [index for index in range(len(demes)) if index not in isolated]
                raw_edges = [[left, right] for left in isolated for right in outside]

            edges = sorted({
                tuple(sorted((int(edge[0]), int(edge[1]))))
                for edge in raw_edges
                if len(edge) == 2 and int(edge[0]) != int(edge[1])
                and 0 <= int(edge[0]) < len(demes) and 0 <= int(edge[1]) < len(demes)
            })
            until = generation + duration - 1
            previous_until: dict[tuple[int, int], int] = {}
            for cut in runtime["migration_cuts"]:
                cut_edge = tuple(sorted((int(cut["edge"][0]), int(cut["edge"][1]))))
                previous_until[cut_edge] = max(previous_until.get(cut_edge, -1), int(cut["until"]))
            for edge in edges:
                old_until = previous_until.get(edge, -1)
                if old_until < 0:
                    runtime["migration_cuts"].append({"until": until, "edge": list(edge)})
                elif until > old_until:
                    for cut in runtime["migration_cuts"]:
                        if tuple(sorted(cut["edge"])) == edge:
                            cut["until"] = max(int(cut["until"]), until)
                blocked.add(edge)
                blocked.add((edge[1], edge[0]))
                affected_demes.update(edge)
            if isolated is not None:
                params["isolated_demes"] = isolated
            params.update({
                "duration": duration,
                "edges": [list(edge) for edge in edges],
                "edge": list(edges[0]) if len(edges) == 1 else None,
            })
            had_effect = any(until > previous_until.get(edge, -1) for edge in edges)
            if not had_effect:
                affected_demes.clear()
            chosen_deme = None

        record = {
            "generation": generation, "event": name, "deme": chosen_deme,
            "parameters": params,
            "effect": _effect(before_n, before_h, demes),
            "affected_demes": sorted(affected_demes),
            "deme_effects": _local_effects(before_demes, affected_demes, demes),
            "had_effect": had_effect,
        }
        logs.append(record)
    climate, capacities, mutagen, blocked = prepare_environment(
        runtime, base_climate or {"stack_bb": 100.0, "ante_bb": 0.0, "table_size": 6},
        resolved_base_capacities, generation,
    )
    return runtime, climate, capacities, mutagen, blocked, logs
