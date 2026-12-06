"""Per-generation population and genetic summary measurements."""

from __future__ import annotations

import hashlib
import math
from typing import Any

from .genetics import (
    GENE_LOCATIONS, GENE_NAMES, GENES_BY_CHROMOSOME, NEUTRAL_GENES, STRATEGY_GENES, Individual,
    deleterious_load_frequency, load_heterozygous_locus_count,
    load_homozygous_locus_count, mutation_multiplier,
)


ANCESTRY_AUTHORS = ("neon", "sol", "opus", "random")
MIN_NE_WINDOW = 15
NEUTRAL_DECAY_NE_NOTE = (
    "A diversity-decay proxy fitted to neutral alleles; it is not a pedigree- or "
    "variance-based effective population size."
)
PEDIGREE_INBREEDING_NOTE = (
    "Per-individual pedigree F recorded at birth from checkpointed parent kinship; "
    "founders and immigrants are excluded from this offspring-only summary."
)
KINSHIP_NOTE = (
    "Pedigree kinship uses a checkpointed matrix over living individuals. Legacy "
    "relationships are reconstructed from lineage.jsonl where possible; missing "
    "ancestry is treated as unrelated (kinship 0) and counted in "
    "legacy_kinship_assumed_unrelated_count."
)


def _gene_allele_values(individual: Individual, gene: str) -> tuple[float, float]:
    chrom, idx = GENE_LOCATIONS[gene]
    homologs = individual.genome["chromosomes"][chrom]
    return homologs[0]["alleles"][idx]["value"], homologs[1]["alleles"][idx]["value"]


def _mean_pairwise_distance(values: list[float]) -> float:
    """Mean |x-y| over distinct sampled alleles, computed in O(n log n)."""
    ordered = sorted(values)
    count = len(ordered)
    if count < 2:
        return 0.0
    total = sum((2 * index - count + 1) * value for index, value in enumerate(ordered))
    return total / (count * (count - 1) / 2)


def allele_diversity(individuals: list[Individual], genes: tuple[str, ...] = GENE_NAMES) -> float:
    """Mean pairwise continuous-allele distance, averaged equally by gene."""
    if not individuals or not genes:
        return 0.0
    values_by_gene = []
    for gene in genes:
        values = [value for individual in individuals for value in _gene_allele_values(individual, gene)]
        values_by_gene.append(_mean_pairwise_distance(values))
    return sum(values_by_gene) / len(values_by_gene)


def _adjacent_strategy_locus_ld(
    demes: list[list[Individual]], sample_limit: int = 128,
) -> dict[str, Any]:
    """Return adjacent-locus LD from one deterministic haplotype per adult.

    Samples are bounded and stratified across demes without consuming evolution
    RNG state. A stable hash chooses homolog 0 or 1 per individual so the two
    homologs of an inbred individual are not treated as independent samples.
    Demes with fewer than eight sampled individuals are excluded because their
    raw |r| and r-squared estimates are dominated by finite-sample noise.
    """
    minimum_deme_sample_size = 8
    deme_sizes = [len(deme) for deme in demes]
    population_size = sum(deme_sizes)
    sample_size = min(max(0, int(sample_limit)), population_size)
    sample_counts = [
        sample_size * deme_size // population_size if population_size else 0
        for deme_size in deme_sizes
    ]
    remainder_order = sorted(
        range(len(deme_sizes)),
        key=lambda index: (-(sample_size * deme_sizes[index] % population_size), index)
        if population_size else (0, index),
    )
    remaining = sample_size - sum(sample_counts)
    for index in remainder_order[:remaining]:
        sample_counts[index] += 1
    samples_by_deme: list[list[Individual]] = []
    for deme, count in zip(demes, sample_counts):
        samples_by_deme.append([
            deme[min(len(deme) - 1, int((sample_index + 0.5) * len(deme) / count))]
            for sample_index in range(count)
        ] if count > 0 else [])
    eligible_samples = [
        sample if len(sample) >= minimum_deme_sample_size else []
        for sample in samples_by_deme
    ]
    selected_haplotypes = [
        [
            (
                individual,
                hashlib.blake2b(
                    str(individual.id).encode("utf-8"), digest_size=1,
                    person=b"evopokerLD-v1",
                ).digest()[0] & 1,
            )
            for individual in sample
        ]
        for sample in eligible_samples
    ]
    strategy = set(STRATEGY_GENES)
    absolute_correlations: list[float] = []
    corrected_r_squared: list[float] = []
    observed_locus_pairs: set[tuple[str, int, int]] = set()
    for chromosome, genes in GENES_BY_CHROMOSOME.items():
        loci = [(index, gene) for index, gene in enumerate(genes) if gene in strategy]
        for (left_index, _), (right_index, _) in zip(loci, loci[1:]):
            for sample in selected_haplotypes:
                deme_sample_size = len(sample)
                if deme_sample_size < minimum_deme_sample_size:
                    continue
                left_values = [
                    float(individual.genome["chromosomes"][chromosome][homolog]["alleles"][left_index]["value"])
                    for individual, homolog in sample
                ]
                right_values = [
                    float(individual.genome["chromosomes"][chromosome][homolog]["alleles"][right_index]["value"])
                    for individual, homolog in sample
                ]
                left_mean = sum(left_values) / len(left_values)
                right_mean = sum(right_values) / len(right_values)
                left_variance = sum((value - left_mean) ** 2 for value in left_values)
                right_variance = sum((value - right_mean) ** 2 for value in right_values)
                if left_variance <= 1e-15 or right_variance <= 1e-15:
                    continue
                covariance = sum(
                    (left - left_mean) * (right - right_mean)
                    for left, right in zip(left_values, right_values)
                )
                correlation = max(
                    -1.0, min(1.0, covariance / math.sqrt(left_variance * right_variance)),
                )
                absolute_correlations.append(abs(correlation))
                corrected_r_squared.append(correlation * correlation - 1.0 / deme_sample_size)
                observed_locus_pairs.add((chromosome, left_index, right_index))
    sample_counts_used = [len(sample) for sample in eligible_samples]
    return {
        "mean_abs_r": (
            sum(absolute_correlations) / len(absolute_correlations)
            if absolute_correlations else None
        ),
        "mean_r_squared_corrected": (
            sum(corrected_r_squared) / len(corrected_r_squared)
            if corrected_r_squared else None
        ),
        "adjacent_strategy_locus_pair_count": len(observed_locus_pairs),
        "deme_locus_pair_sample_count": len(absolute_correlations),
        "sample_deme_count": sum(count >= minimum_deme_sample_size for count in sample_counts_used),
        "sample_individual_count": sum(sample_counts_used),
        "sample_individual_count_by_deme": sample_counts_used,
        "minimum_deme_sample_size": minimum_deme_sample_size,
        "sample_limit": max(0, int(sample_limit)),
    }


def _heterozygosity(individuals: list[Individual], genes: tuple[str, ...]) -> float:
    # Kept as a small compatibility wrapper for callers/tests using the old helper.
    return allele_diversity(individuals, genes)


def _fst_by_gene(demes: list[list[Individual]]) -> dict[str, float]:
    """Variance among deme means divided by total continuous-allele variance."""
    result: dict[str, float] = {}
    for gene in GENE_NAMES:
        allele_groups = [
            [value for individual in deme for value in _gene_allele_values(individual, gene)]
            for deme in demes
        ]
        allele_groups = [values for values in allele_groups if values]
        all_values = [value for values in allele_groups for value in values]
        if len(all_values) < 2:
            result[gene] = 0.0
            continue
        mean = sum(all_values) / len(all_values)
        total_variance = sum((value - mean) ** 2 for value in all_values) / len(all_values)
        if total_variance <= 1e-15:
            result[gene] = 0.0
            continue
        between_variance = sum(
            len(values) * (sum(values) / len(values) - mean) ** 2
            for values in allele_groups
        ) / len(all_values)
        result[gene] = min(1.0, max(0.0, between_variance / total_variance))
    return result


def _ancestry(individual: Individual) -> dict[str, float]:
    values = individual.ancestry
    if not values:
        raw_tag = (individual.founder or "random").lower()
        tag = raw_tag.removeprefix("random-fallback:")
        author = "random" if raw_tag.startswith("random-fallback:") else next(
            (name for name in ("neon", "sol", "opus") if name in tag), "random",
        )
        return {key: float(key == author) for key in ANCESTRY_AUTHORS}
    total = sum(max(0.0, float(values.get(key, 0.0))) for key in ANCESTRY_AUTHORS)
    if total <= 1e-12:
        return {key: float(key == "random") for key in ANCESTRY_AUTHORS}
    return {key: max(0.0, float(values.get(key, 0.0))) / total for key in ANCESTRY_AUTHORS}


def _pedigree_inbreeding_by_deme(
    demes: list[list[Individual]],
) -> tuple[list[float | None], list[int]]:
    """Summarize persistent per-individual F values in O(N) time."""
    means: list[float | None] = []
    counts: list[int] = []
    for deme in demes:
        estimates: list[float] = []
        for child in deme:
            if child.birth_generation <= 0 or child.birth_mode not in {"sexual", "selfed", "clone"}:
                continue
            estimates.append(min(1.0, max(0.0, float(child.pedigree_inbreeding))))
        counts.append(len(estimates))
        means.append(sum(estimates) / len(estimates) if estimates else None)
    return means, counts


def _linear_slope(points: list[tuple[int, float]]) -> float | None:
    clean = [(generation, value) for generation, value in points if value > 0]
    if len(clean) < 2:
        return None
    xs = [float(x) for x, _ in clean]
    ys = [math.log(value) for _, value in clean]
    x_mean, y_mean = sum(xs) / len(xs), sum(ys) / len(ys)
    denominator = sum((x - x_mean) ** 2 for x in xs)
    if denominator <= 0:
        return None
    return sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denominator


def _smooth_heterozygosity(points: list[tuple[int, float]], window: int = 3) -> list[tuple[int, float]]:
    """Apply a trailing mean before estimating the neutral-diversity slope."""
    ordered = sorted((int(generation), float(value)) for generation, value in points)
    result = []
    for index, (generation, _) in enumerate(ordered):
        recent = [max(0.0, value) for _, value in ordered[max(0, index - window + 1):index + 1]]
        result.append((generation, sum(recent) / len(recent)))
    return result


def snapshot_metrics(
    demes: list[list[Individual]], generation: int, capacities: list[int],
    climate: dict[str, Any], events: list[dict[str, Any]] | None = None,
    previous_neutral_het: float | None = None, baseline_neutral_het: float | None = None,
    selection_enabled: bool = True,
    neutral_het_history: list[tuple[int, float]] | None = None,
    neutral_het_history_by_deme: list[list[tuple[int, float]]] | None = None,
    legacy_kinship_assumed_unrelated_count: int = 0,
) -> dict[str, Any]:
    all_individuals = [ind for deme in demes for ind in deme]
    energies = [ind.energy for ind in all_individuals]
    mean_neutral = allele_diversity(all_individuals, NEUTRAL_GENES)
    mean_all = allele_diversity(all_individuals, GENE_NAMES)
    mean_strategy = allele_diversity(all_individuals, STRATEGY_GENES)
    gene_freqs = {}
    for gene in GENE_NAMES:
        vals = [v for ind in all_individuals for v in _gene_allele_values(ind, gene)]
        gene_freqs[gene] = sum(vals) / len(vals) if vals else 0.0

    fst_genes = _fst_by_gene(demes)
    h_exp_by_deme: list[float] = []
    h_obs_by_deme: list[float] = []
    f_is_by_deme: list[float] = []
    for deme in demes:
        h_exp = allele_diversity(deme, GENE_NAMES)
        pair_differences = [
            abs(a - b)
            for individual in deme
            for gene in GENE_NAMES
            for a, b in [_gene_allele_values(individual, gene)]
        ]
        h_obs = sum(pair_differences) / len(pair_differences) if pair_differences else 0.0
        h_exp_by_deme.append(h_exp)
        h_obs_by_deme.append(h_obs)
        f_is_by_deme.append(min(1.0, max(-1.0, 1.0 - h_obs / h_exp)) if h_exp > 1e-12 else 0.0)
    h_exp = sum(h_exp_by_deme) / len(h_exp_by_deme) if h_exp_by_deme else 0.0
    h_obs = sum(h_obs_by_deme) / len(h_obs_by_deme) if h_obs_by_deme else 0.0
    f_is = min(1.0, max(-1.0, 1.0 - h_obs / h_exp)) if h_exp > 1e-12 else 0.0
    pedigree_by_deme, pedigree_count_by_deme = _pedigree_inbreeding_by_deme(demes)
    pedigree_sample_count = sum(pedigree_count_by_deme)
    pedigree_estimate = (
        sum(float(value) * count for value, count in zip(pedigree_by_deme, pedigree_count_by_deme) if value is not None)
        / pedigree_sample_count
        if pedigree_sample_count else None
    )
    recent_offspring_count = sum(ind.birth_generation > 0 for ind in all_individuals)

    history = list(neutral_het_history or [])
    if previous_neutral_het is not None and not history:
        history.append((generation - 1, previous_neutral_het))
    history = [(int(gen), float(value)) for gen, value in history if int(gen) < generation]
    history.append((generation, mean_neutral))
    history = history[-20:]
    slope = _linear_slope(history) if mean_neutral > 0 else None

    def estimate_ne(points: list[tuple[int, float]], current: float) -> float | None:
        if current <= 0:
            return None
        regression_points = [(int(gen), float(value)) for gen, value in points if int(gen) < generation]
        regression_points.append((generation, current))
        regression_points = regression_points[-20:]
        if len(regression_points) < MIN_NE_WINDOW:
            return None
        if regression_points[-1][0] - regression_points[0][0] < MIN_NE_WINDOW - 1:
            return None
        fitted_slope = _linear_slope(_smooth_heterozygosity(regression_points))
        if fitted_slope is None or fitted_slope >= 0:
            return None
        decay = 1.0 - math.exp(fitted_slope)
        return min(1_000_000.0, 1.0 / (2.0 * decay)) if decay > 0 else None

    neutral_by_deme = [allele_diversity(deme, NEUTRAL_GENES) for deme in demes]
    input_histories = neutral_het_history_by_deme or []
    effective_by_deme = [
        estimate_ne(input_histories[index] if index < len(input_histories) else [], value)
        for index, value in enumerate(neutral_by_deme)
    ]
    metapopulation_effective_size = estimate_ne(history[:-1], mean_neutral)
    neutral_drift = None
    if baseline_neutral_het is not None:
        # This is a Wright-Fisher reference curve; measured Ne above also reflects
        # the run's actual overlapping-age replacement rate.
        total_n = max(1, len(all_individuals))
        neutral_drift = baseline_neutral_het * (1.0 - 1.0 / (2.0 * total_n)) ** max(0, generation)

    labels = {ind.species for ind in all_individuals}
    mutation_values = [mutation_multiplier(ind.genome) for ind in all_individuals]
    homozygous_load_values = [load_homozygous_locus_count(ind.genome) for ind in all_individuals]
    heterozygous_load_values = [load_heterozygous_locus_count(ind.genome) for ind in all_individuals]
    ancestry_by_deme = []
    for deme in demes:
        ancestry_rows = [_ancestry(ind) for ind in deme]
        ancestry_by_deme.append({
            author: sum(row[author] for row in ancestry_rows) / len(ancestry_rows) if ancestry_rows else 0.0
            for author in ANCESTRY_AUTHORS
        })
    return {
        "generation": generation,
        "population_snapshot_phase": "pre_reproduction",
        "population_by_deme": [len(deme) for deme in demes],
        "capacity_by_deme": list(capacities),
        "mean_energy": sum(energies) / len(energies) if energies else 0.0,
        "max_energy": max(energies, default=0.0),
        "mean_energy_by_deme": [sum(ind.energy for ind in deme) / len(deme) if deme else 0.0 for deme in demes],
        "max_energy_by_deme": [max((ind.energy for ind in deme), default=0.0) for deme in demes],
        "allele_frequencies": gene_freqs,
        "heterozygosity": {"overall": mean_all, "neutral": mean_neutral, "strategy": mean_strategy},
        "linkage_disequilibrium": _adjacent_strategy_locus_ld(demes),
        "heterozygosity_by_deme": h_exp_by_deme,
        "neutral_heterozygosity_by_deme": neutral_by_deme,
        "neutral_heterozygosity_log_slope": slope,
        "neutral_drift_expected": neutral_drift,
        "fst": sum(fst_genes.values()) / len(fst_genes) if fst_genes else 0.0,
        "fst_by_gene": fst_genes,
        "species_count": len(labels),
        # This is a diversity-decay proxy, not a pedigree-based or
        # variance-based effective population size. Keep the previous names as
        # read-compatible aliases for existing run files and downstream tools.
        "neutral_diversity_decay_ne": metapopulation_effective_size,
        "neutral_diversity_decay_ne_by_deme": effective_by_deme,
        "neutral_diversity_decay_ne_note": NEUTRAL_DECAY_NE_NOTE,
        "effective_population_size": metapopulation_effective_size,
        "metapopulation_effective_population_size": metapopulation_effective_size,
        "effective_population_size_by_deme": effective_by_deme,
        "pedigree_inbreeding_estimate": pedigree_estimate,
        "pedigree_inbreeding_by_deme": pedigree_by_deme,
        "pedigree_inbreeding_sample_count": pedigree_sample_count,
        "pedigree_inbreeding_sample_count_by_deme": pedigree_count_by_deme,
        "pedigree_inbreeding_coverage": pedigree_sample_count / recent_offspring_count if recent_offspring_count else 0.0,
        "pedigree_inbreeding_note": PEDIGREE_INBREEDING_NOTE,
        "kinship_note": KINSHIP_NOTE,
        "legacy_kinship_assumed_unrelated_count": max(0, int(legacy_kinship_assumed_unrelated_count)),
        "genetic_load_allele_frequency": deleterious_load_frequency([x.genome for x in all_individuals]),
        "genetic_load_mean_noise": sum(ind.load_noise() for ind in all_individuals) / len(all_individuals) if all_individuals else 0.0,
        "genetic_load_mean_homozygous_loci": sum(homozygous_load_values) / len(homozygous_load_values) if homozygous_load_values else 0.0,
        "genetic_load_mean_heterozygous_loci": sum(heterozygous_load_values) / len(heterozygous_load_values) if heterozygous_load_values else 0.0,
        "genetic_load_homozygous_loci_by_deme": [
            sum(load_homozygous_locus_count(ind.genome) for ind in deme) / len(deme) if deme else 0.0
            for deme in demes
        ],
        "inbreeding_coefficient": f_is,
        "inbreeding_by_deme": f_is_by_deme,
        "mean_mutation_multiplier": sum(mutation_values) / len(mutation_values) if mutation_values else 0.0,
        "ancestry_by_deme": ancestry_by_deme,
        "climate": dict(climate),
        "events": list(events or []),
        "migration_count_semantics": "realized_moves",
        "selection_enabled": selection_enabled,
        "champions": [
            {"id": x.id, "deme": x.deme, "energy": x.energy, "species": x.species, "founder": x.founder, "ancestry": _ancestry(x)}
            for x in sorted(all_individuals, key=lambda x: x.energy, reverse=True)[:5]
        ],
    }
