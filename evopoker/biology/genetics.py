"""Diploid genomes, linkage, mutation, and sexual reproduction."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SPEC_PATH = Path(__file__).resolve().parents[1] / "genome_spec.json"
with SPEC_PATH.open(encoding="utf-8") as _f:
    GENOME_SPEC = json.load(_f)

CHROMOSOMES = tuple(chrom["name"] for chrom in GENOME_SPEC["chromosomes"])
GENES_BY_CHROMOSOME: dict[str, tuple[str, ...]] = {
    chrom["name"]: tuple(gene["name"] for gene in chrom["genes"])
    for chrom in GENOME_SPEC["chromosomes"]
}
GENE_LOCATIONS = {
    name: (chrom, index)
    for chrom, names in GENES_BY_CHROMOSOME.items()
    for index, name in enumerate(names)
}
GENE_NAMES = tuple(name for chrom in CHROMOSOMES for name in GENES_BY_CHROMOSOME[chrom])
STRATEGY_GENES = tuple(
    gene for chrom in GENOME_SPEC["chromosomes"] if chrom.get("strategy")
    for gene in (item["name"] for item in chrom["genes"])
)
LIFE_HISTORY_GENES = GENES_BY_CHROMOSOME["life_history"]
NEUTRAL_GENES = GENES_BY_CHROMOSOME["neutral"]
DEFAULT_LOAD_LOCI = 24
INDIVIDUAL_SCHEMA_VERSION = 2


@dataclass
class Individual:
    """One diploid organism.

    Genome shape is JSON/pickle friendly:
    ``chromosomes[name]`` has two haplotypes, each containing ``alleles`` and
    inversion intervals; ``load`` stores two 0/1 alleles per load locus.
    """

    id: str
    genome: dict[str, Any]
    age: int = 0
    birth_generation: int = 0
    deme: int = 0
    parents: tuple[str | None, str | None] = (None, None)
    species: str = "unassigned"
    founder: str | None = None
    energy: float = 0.0
    fitness: float = 1.0
    energy_history: list[float] = field(default_factory=list)
    hands_history: list[int] = field(default_factory=list)
    ancestry: dict[str, float] = field(default_factory=dict)
    birth_mode: str = "founder"
    founder_genome_origin: str = "unspecified"
    founder_template_id: str | None = None
    founder_template_self_kinship: float | None = None
    pedigree_inbreeding: float = 0.0
    schema_version: int = INDIVIDUAL_SCHEMA_VERSION
    kinship: dict[str, dict[str, float]] = field(default_factory=dict, repr=False, compare=False)

    def phenotype(self) -> dict[str, float]:
        return phenotype(self.genome)

    def load_noise(self) -> float:
        return load_noise(self.genome)


def _allele(value: float, dominance: float) -> dict[str, float]:
    return {"value": min(1.0, max(0.0, float(value))), "dominance": min(1.0, max(0.0, float(dominance)))}


def random_genome(rng: random.Random, load_loci: int = DEFAULT_LOAD_LOCI) -> dict[str, Any]:
    chromosomes: dict[str, list[dict[str, Any]]] = {}
    for chrom in CHROMOSOMES:
        n = len(GENES_BY_CHROMOSOME[chrom])
        chromosomes[chrom] = [
            {"alleles": [_allele(rng.random(), rng.random()) for _ in range(n)], "inversions": []}
            for _ in range(2)
        ]
    return {"chromosomes": chromosomes, "load": [[0, 0] for _ in range(load_loci)]}


def founder_genome(
    genes: dict[str, float], rng: random.Random, life_history: dict[str, float] | None = None,
    load_loci: int = DEFAULT_LOAD_LOCI,
) -> dict[str, Any]:
    values = dict(genes)
    for gene in LIFE_HISTORY_GENES:
        if gene in (life_history or {}):
            values[gene] = float(life_history[gene])
        else:
            values.setdefault(gene, rng.random())
    for gene in NEUTRAL_GENES:
        values[gene] = rng.random()
    chromosomes: dict[str, list[dict[str, Any]]] = {}
    for chrom in CHROMOSOMES:
        values_for_chromosome = [values[name] for name in GENES_BY_CHROMOSOME[chrom]]
        # Founder values are homozygous; the two alleles receive independent
        # dominance modifiers, which are inherited normally in later generations.
        chromosomes[chrom] = [
            {"alleles": [_allele(value, rng.random()) for value in values_for_chromosome], "inversions": []}
            for _ in range(2)
        ]
    return {"chromosomes": chromosomes, "load": [[0, 0] for _ in range(load_loci)]}


def homozygous_genome(genome: dict[str, Any]) -> bool:
    """Return whether every allele pair is identical across the full genome."""
    for homologs in genome.get("chromosomes", {}).values():
        if len(homologs) != 2:
            return False
        first_alleles = homologs[0].get("alleles", [])
        second_alleles = homologs[1].get("alleles", [])
        if len(first_alleles) != len(second_alleles):
            return False
        if any(
            float(left.get("value", 0.0)) != float(right.get("value", 0.0))
            for left, right in zip(first_alleles, second_alleles)
        ):
            return False
    return all(len(pair) == 2 and pair[0] == pair[1] for pair in genome.get("load", []))


def _dominance_mean(a: dict[str, float], b: dict[str, float]) -> float:
    da, db = a["dominance"], b["dominance"]
    total = da + db
    if total <= 1e-12:
        return (a["value"] + b["value"]) / 2.0
    return (a["value"] * da + b["value"] * db) / total


def phenotype(genome: dict[str, Any]) -> dict[str, float]:
    result: dict[str, float] = {}
    chroms = genome["chromosomes"]
    for chrom in CHROMOSOMES:
        h1, h2 = chroms[chrom]
        for index, name in enumerate(GENES_BY_CHROMOSOME[chrom]):
            result[name] = _dominance_mean(h1["alleles"][index], h2["alleles"][index])
    return result


def expressed_genes(genome: dict[str, Any], names: tuple[str, ...] | list[str]) -> dict[str, float]:
    all_values = phenotype(genome)
    return {name: all_values[name] for name in names}


def load_noise(genome: dict[str, Any], per_homozygous_locus: float = 0.025) -> float:
    burden = load_homozygous_locus_count(genome)
    return min(1.0, burden * per_homozygous_locus)


def load_homozygous_locus_count(genome: dict[str, Any]) -> int:
    """Count load loci with two expressed deleterious alleles."""
    return sum(1 for pair in genome.get("load", []) if len(pair) == 2 and pair[0] and pair[1])


def load_heterozygous_locus_count(genome: dict[str, Any]) -> int:
    """Count load loci carrying exactly one deleterious allele."""
    return sum(1 for pair in genome.get("load", []) if len(pair) == 2 and bool(pair[0]) != bool(pair[1]))


def load_fitness_multiplier(
    genome: dict[str, Any], homozygous_cost: float = 0.04,
    heterozygous_dominance: float = 0.1,
) -> float:
    """Multiplicative viability/fecundity from recessive deleterious load.

    ``homozygous_cost`` is the fitness reduction per homozygous locus. A
    heterozygote incurs ``heterozygous_dominance`` times that cost, where the
    dominance parameter is the conventional ``h`` in ``1 - h*s``.
    """
    cost = min(1.0, max(0.0, float(homozygous_cost)))
    dominance = min(1.0, max(0.0, float(heterozygous_dominance)))
    heterozygous_cost = min(1.0, cost * dominance)
    homozygous_count = load_homozygous_locus_count(genome)
    heterozygous_count = load_heterozygous_locus_count(genome)
    return (1.0 - cost) ** homozygous_count * (1.0 - heterozygous_cost) ** heterozygous_count


def deleterious_load_frequency(genomes: list[dict[str, Any]]) -> float:
    alleles = [a for genome in genomes for pair in genome.get("load", []) for a in pair]
    return sum(alleles) / len(alleles) if alleles else 0.0


def neutral_values(genome: dict[str, Any]) -> dict[str, tuple[float, float]]:
    chroms = genome["chromosomes"]["neutral"]
    return {
        name: (chroms[0]["alleles"][i]["value"], chroms[1]["alleles"][i]["value"])
        for i, name in enumerate(NEUTRAL_GENES)
    }


def distance_vector(genome: dict[str, Any], strategy_only: bool = True) -> list[float]:
    """Flattened sorted allele pairs; mean |difference| of two vectors equals
    ``genetic_distance`` of the genomes, so callers can cache it per genome."""
    names = STRATEGY_GENES if strategy_only else GENE_NAMES
    out: list[float] = []
    for name in names:
        chrom, index = GENE_LOCATIONS[name]
        x = genome["chromosomes"][chrom][0]["alleles"][index]["value"]
        y = genome["chromosomes"][chrom][1]["alleles"][index]["value"]
        out.extend((x, y) if x <= y else (y, x))
    return out


def vector_distance(u: list[float], v: list[float]) -> float:
    return sum(abs(x - y) for x, y in zip(u, v)) / max(1, len(u))


def genetic_distance(a: dict[str, Any], b: dict[str, Any], strategy_only: bool = True) -> float:
    """Mean diploid allele distance over strategy loci (or all loci).

    Sorting each locus's two values makes this independent of arbitrary homolog
    labels while preserving hidden recessive variation for compatibility checks.
    """
    names = STRATEGY_GENES if strategy_only else GENE_NAMES
    total = 0.0
    for name in names:
        chrom, index = GENE_LOCATIONS[name]
        alleles_a = sorted(a["chromosomes"][chrom][homolog]["alleles"][index]["value"] for homolog in range(2))
        alleles_b = sorted(b["chromosomes"][chrom][homolog]["alleles"][index]["value"] for homolog in range(2))
        total += (abs(alleles_a[0] - alleles_b[0]) + abs(alleles_a[1] - alleles_b[1])) / 2.0
    return total / max(1, len(names))


def mutation_multiplier(genome: dict[str, Any]) -> float:
    """Map heritable mutation-rate allele 0..1 to the specified 0.2x..5x scale."""
    value = phenotype(genome)["lh_mutation_rate"]
    return math.exp(math.log(0.2) + value * (math.log(5.0) - math.log(0.2)))


def _inversion_contains(interval: list[int], point: int) -> bool:
    return interval[0] <= point < interval[1]


def _inversion_mismatch(h1: dict[str, Any], h2: dict[str, Any], point: int) -> bool:
    first = any(_inversion_contains(x, point) for x in h1.get("inversions", []))
    second = any(_inversion_contains(x, point) for x in h2.get("inversions", []))
    return first != second


def _poisson(rng: random.Random, mean: float) -> int:
    if mean <= 0:
        return 0
    # Knuth's exact sampler is appropriate here: expected crossover count <= 3.
    threshold = math.exp(-mean)
    product, count = 1.0, 0
    while product > threshold:
        count += 1
        product *= rng.random()
    return count - 1


def make_gamete(
    genome: dict[str, Any], rng: random.Random, base_mutation_rate: float = 0.0008,
    mutagen_multiplier: float = 1.0,
    diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    modifier = mutation_multiplier(genome)
    rate = max(0.0, base_mutation_rate * modifier * mutagen_multiplier)
    rec_rate = phenotype(genome)["lh_recombination"] * 3.0
    gamete: dict[str, Any] = {"chromosomes": {}, "load": []}
    if diagnostics is not None:
        diagnostics["gamete_count"] = int(diagnostics.get("gamete_count", 0)) + 1
    for chrom in CHROMOSOMES:
        h1, h2 = genome["chromosomes"][chrom]
        n = len(h1["alleles"])
        current = rng.randrange(2)
        alleles: list[dict[str, float]] = []
        crossovers = sorted(rng.randrange(1, n) for _ in range(_poisson(rng, rec_rate))) if n > 1 else []
        # Duplicate crossover positions cancel as expected for an even number of switches.
        counts: dict[int, int] = {}
        for point in crossovers:
            counts[point] = counts.get(point, 0) + 1
        source_indices: list[int] = []
        for i in range(n):
            if i in counts and counts[i] % 2:
                if not _inversion_mismatch(h1, h2, i):
                    current = 1 - current
            source = (h1, h2)[current]
            source_indices.append(current)
            item = dict(source["alleles"][i])
            if rng.random() < rate:
                draw = rng.random()
                if draw < 0.965:
                    item["value"] = min(1.0, max(0.0, item["value"] + rng.gauss(0.0, 0.035)))
                elif draw < 0.985:
                    item["value"] = rng.random()
                else:
                    item["dominance"] = min(1.0, max(0.0, item["dominance"] + rng.gauss(0.0, 0.12)))
            alleles.append(item)
        if diagnostics is not None:
            switch_count = sum(
                left != right for left, right in zip(source_indices, source_indices[1:])
            )
            switch_counts = diagnostics.setdefault("realized_switch_counts_by_chromosome", {})
            switch_counts[chrom] = int(switch_counts.get(chrom, 0)) + switch_count
        inversion_flags = []
        for index, source_index in enumerate(source_indices):
            inversion_flags.append(any(
                _inversion_contains(interval, index)
                for interval in (h1, h2)[source_index].get("inversions", [])
            ))
        inherited_inversions: list[list[int]] = []
        start = None
        for index, inverted in enumerate(inversion_flags + [False]):
            if inverted and start is None:
                start = index
            elif not inverted and start is not None:
                inherited_inversions.append([start, index])
                start = None
        # Rare inversion creation/deletion; inversion changes are chromosome-level mutations.
        if n > 2 and rng.random() < rate * 0.02:
            lo = rng.randrange(0, n - 1)
            hi = rng.randrange(lo + 2, n + 1)
            existing = next((x for x in inherited_inversions if x == [lo, hi]), None)
            if existing:
                inherited_inversions.remove(existing)
            else:
                inherited_inversions.append([lo, hi])
        gamete["chromosomes"][chrom] = {"alleles": alleles, "inversions": inherited_inversions}
    for pair in genome.get("load", []):
        allele = int(pair[rng.randrange(2)])
        if rng.random() < rate:
            allele = 0 if rng.random() < 0.015 else 1
        gamete["load"].append(allele)
    return gamete


def _offspring_genome(g1: dict[str, Any], g2: dict[str, Any]) -> dict[str, Any]:
    return {
        "chromosomes": {
            chrom: [g1["chromosomes"][chrom], g2["chromosomes"][chrom]]
            for chrom in CHROMOSOMES
        },
        "load": [[int(a), int(b)] for a, b in zip(g1["load"], g2["load"])],
    }


def make_offspring(
    child_id: str, parent_a: Individual, parent_b: Individual, rng: random.Random,
    generation: int, deme: int, base_mutation_rate: float = 0.0008,
    mutagen_multiplier: float = 1.0, founder: str | None = None,
    *, recombination_diagnostics: dict[str, Any] | None = None,
) -> Individual:
    gamete_a = make_gamete(
        parent_a.genome, rng, base_mutation_rate, mutagen_multiplier,
        recombination_diagnostics,
    )
    gamete_b = make_gamete(
        parent_b.genome, rng, base_mutation_rate, mutagen_multiplier,
        recombination_diagnostics,
    )
    lineage = founder or (parent_a.founder if parent_a.founder == parent_b.founder else "mixed")
    ancestry_a = parent_a.ancestry or _ancestry_from_founder(parent_a.founder)
    ancestry_b = parent_b.ancestry or _ancestry_from_founder(parent_b.founder)
    ancestry = {
        author: 0.5 * (ancestry_a.get(author, 0.0) + ancestry_b.get(author, 0.0))
        for author in ("neon", "sol", "opus", "random")
    }
    birth_mode = "selfed" if parent_a.id == parent_b.id else "sexual"
    matrix = _shared_kinship_matrix(parent_a, parent_b)
    pedigree_inbreeding = _parent_kinship(parent_a, parent_b, matrix)
    child = Individual(
        id=child_id, genome=_offspring_genome(gamete_a, gamete_b), age=0,
        birth_generation=generation, deme=deme, parents=(parent_a.id, parent_b.id),
        founder=lineage,
        species=parent_a.species if parent_a.species == parent_b.species else "hybrid",
        ancestry=ancestry,
        birth_mode=birth_mode, pedigree_inbreeding=pedigree_inbreeding,
    )
    if matrix is not None:
        _register_offspring_kinship(child, parent_a, parent_b, matrix)
    return child


def _recorded_parent_kinship(left: Individual, right: Individual) -> float:
    """Best direct-pedigree fallback when a live kinship matrix is unavailable."""
    if (
        left.parents == right.parents
        and left.parents[0] is not None
        and left.parents[0] == left.parents[1]
    ):
        if "fresh_random_draw" in {
            left.founder_genome_origin, right.founder_genome_origin,
        }:
            return 0.0
        if (
            left.founder_genome_origin == right.founder_genome_origin == "template_copy"
            and left.founder_template_id
            and left.founder_template_id == right.founder_template_id
        ):
            value = left.founder_template_self_kinship
            if value is None:
                value = 0.5 * (1.0 + left.pedigree_inbreeding)
            return min(1.0, max(0.0, float(value)))
        # The same diploid source can produce selfed offspring and clones.
        # Their per-individual F fields imply different source self-kinship.
        def source_diagonal(individual: Individual) -> float:
            mode = individual.birth_mode
            if mode == "founder":
                if individual.founder_genome_origin == "template_copy":
                    value = individual.founder_template_self_kinship
                    if value is not None:
                        return min(1.0, max(0.0, float(value)))
                return 0.0
            if mode == "selfed":
                return float(individual.pedigree_inbreeding)
            return 0.5 * (1.0 + float(individual.pedigree_inbreeding))

        return min(1.0, max(0.0, 0.5 * (source_diagonal(left) + source_diagonal(right))))
    if right.parents == (left.id, left.id):
        return min(1.0, max(0.0, 0.5 * (1.0 + left.pedigree_inbreeding)))
    if left.parents == (right.id, right.id):
        return min(1.0, max(0.0, 0.5 * (1.0 + right.pedigree_inbreeding)))
    if left.id in right.parents:
        return 0.25 * (1.0 + left.pedigree_inbreeding)
    if right.id in left.parents:
        return 0.25 * (1.0 + right.pedigree_inbreeding)
    shared_parents = len(
        {parent for parent in left.parents if parent is not None}
        & {parent for parent in right.parents if parent is not None}
    )
    return min(0.25, 0.125 * shared_parents)


def _ancestry_from_founder(founder: str | None) -> dict[str, float]:
    """Convert legacy founder tags to normalized author ancestry fractions."""
    raw_tag = (founder or "random").lower()
    tag = raw_tag.removeprefix("random-fallback:")
    author = "random" if raw_tag.startswith("random-fallback:") else next(
        (name for name in ("neon", "sol", "opus") if name in tag), "random",
    )
    return {name: float(name == author) for name in ("neon", "sol", "opus", "random")}


def clone_individual(
    source: Individual, clone_id: str, generation: int, deme: int,
    birth_mode: str = "clone",
) -> Individual:
    clone = Individual(
        id=clone_id, genome=json.loads(json.dumps(source.genome)), age=0,
        birth_generation=generation, deme=deme, parents=(source.id, source.id),
        founder=source.founder, species=source.species,
        ancestry=dict(source.ancestry or _ancestry_from_founder(source.founder)),
        birth_mode=birth_mode,
        founder_genome_origin=(
            "template_copy" if source.founder_genome_origin in {"template", "template_copy"}
            else source.founder_genome_origin
        ),
        founder_template_id=source.founder_template_id,
        founder_template_self_kinship=source.founder_template_self_kinship,
        pedigree_inbreeding=source.pedigree_inbreeding,
    )
    matrix = source.kinship if isinstance(source.kinship, dict) and source.kinship else None
    if matrix is not None:
        _register_clone_kinship(clone, source, matrix)
    return clone


def _shared_kinship_matrix(left: Individual, right: Individual) -> dict[str, dict[str, float]] | None:
    first = left.kinship if isinstance(left.kinship, dict) and left.kinship else None
    second = right.kinship if isinstance(right.kinship, dict) and right.kinship else None
    if first is not None and first is second:
        return first
    if first is not None and second is None:
        return first
    if second is not None and first is None:
        return second
    return None


def _parent_kinship(
    left: Individual, right: Individual, matrix: dict[str, dict[str, float]] | None,
) -> float:
    if matrix is not None and left.id in matrix and right.id in matrix[left.id]:
        return min(1.0, max(0.0, float(matrix[left.id][right.id])))
    if left.id == right.id:
        return min(1.0, max(0.0, 0.5 * (1.0 + float(left.pedigree_inbreeding))))
    return _recorded_parent_kinship(left, right)


def initialize_kinship_matrix(individuals: list[Individual]) -> dict[str, dict[str, float]]:
    """Initialize founder-template relationships and attach a shared matrix."""
    living = {individual.id: individual for individual in individuals}
    matrix: dict[str, dict[str, float]] = {
        identifier: {other_id: 0.0 for other_id in living}
        for identifier in living
    }
    for identifier, individual in living.items():
        diagonal = 0.5 * (1.0 + min(1.0, max(0.0, float(individual.pedigree_inbreeding))))
        matrix[identifier][identifier] = diagonal
    template_groups: dict[str, list[Individual]] = {}
    for individual in living.values():
        template_id = individual.founder_template_id
        if template_id and individual.founder_genome_origin in {"template", "template_copy"}:
            template_groups.setdefault(template_id, []).append(individual)
    for group in template_groups.values():
        for index, left in enumerate(group):
            for right in group[index + 1:]:
                left_kinship = left.founder_template_self_kinship
                right_kinship = right.founder_template_self_kinship
                raw_value = left_kinship if left_kinship is not None else right_kinship
                value = min(1.0, max(0.5, float(raw_value if raw_value is not None else 0.5)))
                matrix[left.id][right.id] = value
                matrix[right.id][left.id] = value
    for individual in living.values():
        individual.kinship = matrix
        schema_version = individual.__dict__.get("schema_version")
        if schema_version is None or (isinstance(schema_version, int) and not isinstance(schema_version, bool) and schema_version == 1):
            individual.schema_version = INDIVIDUAL_SCHEMA_VERSION
    return matrix


def attach_kinship_matrix(
    individuals: list[Individual], matrix: dict[str, dict[str, float]],
) -> None:
    """Attach the shared matrix and register template copies from their anchor row."""
    for individual in individuals:
        if individual.id not in matrix:
            template_id = individual.founder_template_id
            if (
                template_id and template_id in matrix
                and individual.founder_genome_origin == "template_copy"
            ):
                template_row = matrix[template_id]
                row = {other_id: float(value) for other_id, value in template_row.items()}
                template_self_kinship = float(
                    template_row.get(template_id, 0.5 * (1.0 + individual.pedigree_inbreeding))
                )
                row[individual.id] = template_self_kinship
                for other_id, other_row in matrix.items():
                    other_row[individual.id] = float(template_row.get(other_id, 0.0))
                matrix[individual.id] = row
            else:
                _register_unrelated_kinship(individual, matrix)
        individual.kinship = matrix
        schema_version = individual.__dict__.get("schema_version")
        if schema_version is None or (isinstance(schema_version, int) and not isinstance(schema_version, bool) and schema_version == 1):
            individual.schema_version = INDIVIDUAL_SCHEMA_VERSION
    template_groups: dict[str, list[Individual]] = {}
    for individual in individuals:
        template_id = individual.founder_template_id
        if template_id and individual.founder_genome_origin in {"template", "template_copy"}:
            template_groups.setdefault(template_id, []).append(individual)
    for group in template_groups.values():
        for index, left in enumerate(group):
            for right in group[index + 1:]:
                left_kinship = left.founder_template_self_kinship
                right_kinship = right.founder_template_self_kinship
                raw_value = left_kinship if left_kinship is not None else right_kinship
                value = min(1.0, max(0.5, float(raw_value if raw_value is not None else 0.5)))
                matrix[left.id][right.id] = value
                matrix[right.id][left.id] = value


def prune_kinship_matrix(
    individuals: list[Individual], matrix: dict[str, dict[str, float]],
    preserve_ids: set[str] | None = None,
) -> dict[str, dict[str, float]]:
    """Retain living IDs and requested template anchors for later births."""
    living_ids = {individual.id for individual in individuals}
    retained_ids = living_ids | set(preserve_ids or ())
    pruned = {
        identifier: {
            other: float(value)
            for other, value in row.items()
            if other in retained_ids
        }
        for identifier, row in matrix.items()
        if identifier in retained_ids
    }
    for identifier in retained_ids:
        pruned.setdefault(identifier, {})
        if identifier not in pruned[identifier]:
            pruned[identifier][identifier] = 0.5
    for individual in individuals:
        individual.kinship = pruned
    return pruned


def _register_unrelated_kinship(
    individual: Individual, matrix: dict[str, dict[str, float]],
) -> None:
    """Register a founder/immigrant as unrelated to every current individual."""
    identifier = individual.id
    for other_id, row in list(matrix.items()):
        row[identifier] = 0.0
    matrix[identifier] = {other_id: 0.0 for other_id in matrix}
    matrix[identifier][identifier] = 0.5 * (
        1.0 + min(1.0, max(0.0, float(individual.pedigree_inbreeding)))
    )
    individual.kinship = matrix


def _register_clone_kinship(
    clone: Individual, source: Individual, matrix: dict[str, dict[str, float]],
) -> None:
    """Give a clone the source's kinship row, including source self-kinship."""
    source_row = matrix.get(source.id, {})
    row = {other_id: float(value) for other_id, value in source_row.items()}
    row[clone.id] = float(source_row.get(source.id, 0.5 * (1.0 + source.pedigree_inbreeding)))
    for other_id, other_row in matrix.items():
        other_row[clone.id] = float(source_row.get(other_id, 0.0))
    matrix[clone.id] = row
    clone.kinship = matrix


def _register_offspring_kinship(
    child: Individual, parent_a: Individual, parent_b: Individual,
    matrix: dict[str, dict[str, float]],
) -> None:
    """Add offspring relatedness using the standard parent-average recurrence."""
    parent_row_a = matrix.get(parent_a.id, {})
    parent_row_b = matrix.get(parent_b.id, {})
    other_ids = set(matrix) | {child.id}
    row: dict[str, float] = {}
    for other_id in other_ids:
        if other_id == child.id:
            continue
        kinship_a = float(parent_row_a.get(other_id, 0.0))
        kinship_b = float(parent_row_b.get(other_id, 0.0))
        row[other_id] = 0.5 * (kinship_a + kinship_b)
    row[child.id] = child.pedigree_inbreeding * 0.5 + 0.5
    for other_id, other_row in matrix.items():
        other_row[child.id] = row.get(other_id, 0.0)
    matrix[child.id] = row
    child.kinship = matrix


def reconstruct_kinship_matrix(
    individuals: list[Individual], lineage_records: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, float]], int]:
    """Rebuild live kinship from recorded pedigree, assuming missing ancestry unrelated.

    The returned count reports live individuals whose pedigree could not be
    fully recovered. Reconstruction is iterative and replays the full lineage
    available in the run, including founder-template copies.
    """
    records = dict(lineage_records)
    for individual in individuals:
        state = individual.__dict__
        record = records.setdefault(individual.id, {})
        record.setdefault("id", individual.id)
        record.setdefault("birth_generation", state.get("birth_generation", 0))
        if "parents" not in record:
            parents = state.get("parents")
            record["parents"] = list(parents) if parents else [None, None]
        if "birth_mode" not in record and "birth_mode" in state:
            record["birth_mode"] = state["birth_mode"]
        if "pedigree_inbreeding" not in record and "pedigree_inbreeding" in state:
            record["pedigree_inbreeding"] = state["pedigree_inbreeding"]
        for field_name in (
            "founder_genome_origin", "founder_template_id",
            "founder_template_self_kinship",
        ):
            if field_name not in record and field_name in state:
                record[field_name] = state[field_name]

    def record_for(identifier: str) -> dict[str, Any] | None:
        item = records.get(identifier)
        return item if isinstance(item, dict) else None

    def parents_for(identifier: str) -> tuple[str | None, str | None]:
        record = record_for(identifier)
        if record is None:
            return None, None
        raw = record.get("parents", (None, None))
        if not isinstance(raw, (list, tuple)) or len(raw) != 2:
            return None, None
        return tuple(str(value) if value is not None else None for value in raw)  # type: ignore[return-value]

    def mode_for(identifier: str) -> str:
        record = record_for(identifier)
        return str(record.get("birth_mode", "unknown")) if record else "unknown"

    def birth_generation_for(identifier: str) -> int:
        record = record_for(identifier)
        try:
            return int(record.get("birth_generation", 0) or 0) if record else -1
        except (TypeError, ValueError):
            return -1

    def copied_source(identifier: str) -> str | None:
        record = record_for(identifier)
        first, second = parents_for(identifier)
        if first is None or (second is not None and second != first):
            return None
        is_template_copy = (
            isinstance(record, dict)
            and record.get("founder_genome_origin") == "template_copy"
        )
        if mode_for(identifier) in {"clone", "immigrant"} or is_template_copy:
            return first
        if mode_for(identifier) == "founder":
            template = record_for(first)
            if not isinstance(template, dict) or template.get("founder_genome_origin") != "template":
                return None
            fallback = str(template.get("founder", "")).startswith("random-fallback:")
            # Generation-zero fallback founders were independently drawn from
            # the fallback pool. Later founder-mode records with a single
            # template parent are exact event clones.
            if not fallback or birth_generation_for(identifier) > 0:
                return first
        return None

    def canonical(identifier: str) -> str:
        seen: set[str] = set()
        current = identifier
        while current not in seen:
            seen.add(current)
            source = copied_source(current)
            if source is None:
                break
            current = source
        return current

    living_generations = [birth_generation_for(item.id) for item in individuals]
    oldest_rebuilt_generation = 0

    def is_root(identifier: str) -> bool:
        record = record_for(identifier)
        if record is None:
            return True
        generation = birth_generation_for(identifier)
        mode = mode_for(identifier)
        if generation <= 0 or mode == "founder":
            return True
        if generation <= oldest_rebuilt_generation:
            return True
        return mode == "immigrant" and copied_source(identifier) is None

    def unknown_root(identifier: str) -> bool:
        record = record_for(identifier)
        if record is None:
            return True
        generation = birth_generation_for(identifier)
        if generation > 0 and generation <= oldest_rebuilt_generation:
            return True
        if generation <= 0 or mode_for(identifier) == "founder":
            return False
        if mode_for(identifier) == "immigrant" and copied_source(identifier) is None:
            return False
        first, second = parents_for(identifier)
        return first is None or second is None

    def pair_key(left: str, right: str) -> tuple[str, str]:
        left, right = canonical(left), canonical(right)
        return (left, right) if left <= right else (right, left)

    def relation_spec(
        pair: tuple[str, str],
    ) -> tuple[float | None, float, bool, list[tuple[tuple[str, str], float]]]:
        left, right = pair
        left_record, right_record = record_for(left), record_for(right)
        if left == right:
            if is_root(left):
                try:
                    inbreeding = float(left_record.get("pedigree_inbreeding", 0.0)) if left_record else 0.0
                except (TypeError, ValueError):
                    inbreeding = 0.0
                value = 0.5 * (1.0 + min(1.0, max(0.0, inbreeding)))
                return value, 0.0, unknown_root(left), []
            first, second = parents_for(left)
            if first is None or second is None:
                return None, 0.5, True, []
            dependency = pair_key(first, second)
            if dependency == pair:
                return None, 0.5, True, []
            return None, 0.5, False, [(dependency, 0.5)]

        if is_root(left) and is_root(right):
            return 0.0, 0.0, unknown_root(left) or unknown_root(right), []
        if left_record is None and right_record is None:
            return 0.0, 0.0, True, []
        if is_root(left) and not is_root(right):
            descendant, ancestor = right, left
        elif is_root(right) and not is_root(left):
            descendant, ancestor = left, right
        else:
            descendant = left if birth_generation_for(left) >= birth_generation_for(right) else right
            ancestor = right if descendant == left else left
        first, second = parents_for(descendant)
        if first is None and second is None:
            return 0.0, 0.0, True, []
        terms: list[tuple[tuple[str, str], float]] = []
        incomplete = first is None or second is None
        for parent in (first, second):
            if parent is None:
                continue
            dependency = pair_key(parent, ancestor)
            if dependency == pair:
                incomplete = True
                continue
            terms.append((dependency, 0.5))
        return None, 0.0, incomplete, terms

    def relatedness(
        left: str, right: str, memo: dict[tuple[str, str], tuple[float, bool]],
    ) -> tuple[float, bool]:
        root_pair = pair_key(left, right)
        stack: list[tuple[tuple[str, str], bool]] = [(root_pair, False)]
        active: set[tuple[str, str]] = set()
        while stack:
            pair, expanded = stack[-1]
            if pair in memo:
                active.discard(pair)
                stack.pop()
                continue
            base, offset, incomplete, terms = relation_spec(pair)
            if base is not None:
                memo[pair] = (min(1.0, max(0.0, base)), incomplete)
                active.discard(pair)
                stack.pop()
                continue
            if not expanded:
                active.add(pair)
                stack[-1] = (pair, True)
                for dependency, _ in reversed(terms):
                    if dependency not in memo and dependency not in active:
                        stack.append((dependency, False))
                continue
            value = offset + sum(weight * memo.get(dependency, (0.0, True))[0] for dependency, weight in terms)
            missing_ancestry = incomplete or any(
                memo.get(dependency, (0.0, True))[1]
                for dependency, _ in terms
            )
            memo[pair] = (min(1.0, max(0.0, value)), missing_ancestry)
            active.discard(pair)
            stack.pop()
        return memo[root_pair]

    live_ids = [individual.id for individual in individuals]
    matrix = {
        identifier: {other: 0.0 for other in live_ids}
        for identifier in live_ids
    }
    assumed_unrelated: set[str] = set()
    # Share resolved ancestor-pair coefficients across all living pairs. Most
    # pedigree dependencies repeat heavily among a finite deme's candidates.
    memo: dict[tuple[str, str], tuple[float, bool]] = {}
    for index, left in enumerate(live_ids):
        for right in live_ids[index:]:
            value, missing_ancestry = relatedness(left, right, memo)
            matrix[left][right] = value
            matrix[right][left] = value
            if left == right and missing_ancestry:
                assumed_unrelated.add(left)
    for individual in individuals:
        individual.kinship = matrix
        individual.pedigree_inbreeding = min(
            1.0, max(0.0, 2.0 * matrix[individual.id][individual.id] - 1.0),
        )
    return matrix, len(assumed_unrelated)


def transfer_segment(recipient: Individual, donor: Individual, rng: random.Random) -> dict[str, Any]:
    """Copy one homologous chromosome segment from donor into recipient."""
    chrom = rng.choice(CHROMOSOMES)
    ri, di = rng.randrange(2), rng.randrange(2)
    n = len(recipient.genome["chromosomes"][chrom][ri]["alleles"])
    if n < 2:
        lo, hi = 0, n
    else:
        lo = rng.randrange(n - 1)
        hi = rng.randrange(lo + 1, n + 1)
    dest = recipient.genome["chromosomes"][chrom][ri]
    src = donor.genome["chromosomes"][chrom][di]
    for idx in range(lo, hi):
        dest["alleles"][idx] = dict(src["alleles"][idx])
    dest["inversions"] = [
        list(interval) for interval in dest.get("inversions", [])
        if interval[1] <= lo or interval[0] >= hi
    ] + [
        list(interval) for interval in src.get("inversions", [])
        if lo <= interval[0] and interval[1] <= hi
    ]
    return {"chromosome": chrom, "recipient_homolog": ri, "donor_homolog": di, "start": lo, "end": hi}
