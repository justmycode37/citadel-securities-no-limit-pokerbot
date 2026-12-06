"""Evolution loop, table seating, checkpointing, and deterministic resume."""

from __future__ import annotations

import hashlib
import json
import fcntl
import math
import multiprocessing
import os
import pickle
import random
import uuid
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .biology.events import apply_events
from .biology.genetics import (
    CHROMOSOMES, INDIVIDUAL_SCHEMA_VERSION, LIFE_HISTORY_GENES, NEUTRAL_GENES, STRATEGY_GENES,
    Individual, attach_kinship_matrix, clone_individual, founder_genome, homozygous_genome,
    initialize_kinship_matrix, load_heterozygous_locus_count,
    load_homozygous_locus_count, mutation_multiplier,
    prune_kinship_matrix, random_genome, reconstruct_kinship_matrix,
)
from .biology.metrics import snapshot_metrics
from .biology.population import energy_fitness, migrate, reproduce_generation, shrunk_bb_per_100, shrunk_paired_bb_per_100
from .biology.speciation import detect_species, is_allocated_species_id, next_species_identifier
from .baselines import BASELINE_NAMES
from .founders import load_founders
from . import policy as _policy_module


CODE_VERSION = "evopoker-v10-pollendiscount-diagnostics"
PREVIOUS_CODE_VERSION = "evopoker-v9-loadcost-limppunisher-playoff"
GRADIENT_UNSTABLE_DESIGN_CONDITION_THRESHOLD = 30.0
KINSHIP_MODEL_VERSION = 3
TRAINING_PANEL_FORMAT_VERSION = 2
LEGACY_DEFAULT_BASELINE_ZOO = (
    "random-legal", "calling-station", "nit", "maniac", "tag", "lag", "pot-odds",
)
SHIPPED_DEFAULT_BASELINE_ZOO = (*LEGACY_DEFAULT_BASELINE_ZOO, "limp-punisher")
PENDING_BASELINES = {"limp-punisher"}


@dataclass(frozen=True)
class _Climate:
    stack_bb: float = 100.0
    ante_bb: float = 0.0
    table_size: int = 6


def _json_line(file_path: Path, record: dict[str, Any]) -> None:
    with file_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _fsync_directory(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_json_atomic(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    _fsync_directory(path.parent)


def _atomic_checkpoint(path: Path, checkpoint: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as stream:
        pickle.dump(checkpoint, stream, protocol=pickle.HIGHEST_PROTOCOL)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    _fsync_directory(path.parent)


def _offsets(run_dir: Path) -> dict[str, int]:
    result = {}
    for filename in ("metrics.jsonl", "events.jsonl", "lineage.jsonl", "fossils.jsonl"):
        path = run_dir / filename
        result[filename] = path.stat().st_size if path.exists() else 0
    return result


def _truncate_to_offsets(run_dir: Path, offsets: dict[str, int]) -> None:
    for filename, size in offsets.items():
        path = run_dir / filename
        path.touch(exist_ok=True)
        with path.open("r+b") as stream:
            stream.truncate(size)


def _lineage_record(ind: Individual) -> dict[str, Any]:
    return {
        "id": ind.id, "parents": list(ind.parents), "birth_generation": ind.birth_generation,
        "deme": ind.deme, "species": ind.species, "founder": ind.founder,
        "ancestry": dict(ind.ancestry), "birth_mode": ind.birth_mode,
        "founder_genome_origin": ind.founder_genome_origin,
        "founder_template_id": ind.founder_template_id,
        "founder_template_self_kinship": ind.founder_template_self_kinship,
        "pedigree_inbreeding": ind.pedigree_inbreeding,
    }


def _loaded_policy_code_version() -> str:
    explicit_version = getattr(_policy_module, "CODE_VERSION", None)
    if isinstance(explicit_version, str) and explicit_version:
        return explicit_version
    policy_path = Path(_policy_module.__file__)
    try:
        digest = hashlib.sha256(policy_path.read_bytes()).hexdigest()[:16]
    except OSError:
        return "unknown-policy"
    return f"sha256:{digest}"


_POLICY_CODE_VERSION = _loaded_policy_code_version()


def _policy_code_version() -> str:
    """Return the policy version captured when this process loaded the module."""
    return _POLICY_CODE_VERSION


def _effective_fitness_settings(
    ecology: dict[str, Any], duplicate_hand_fraction: float | None = None,
    biology: dict[str, Any] | None = None,
) -> dict[str, float | bool]:
    """Return the numeric settings actually used by selection and scoring."""
    selection_enabled = bool(ecology.get("selection_enabled", True))
    if duplicate_hand_fraction is None:
        duplicate_hand_fraction = float(ecology.get("duplicate_hand_fraction", 0.5))
        if not selection_enabled:
            duplicate_hand_fraction = 0.0
    return {
        "selection_enabled": selection_enabled,
        "load_selection_active": selection_enabled,
        "selection_strength": float(ecology.get("selection_strength", 0.7)),
        "duplicate_hand_fraction": max(0.0, min(1.0, float(duplicate_hand_fraction))),
        "within_deme_fitness_weight": max(0.0, float(ecology.get("within_deme_fitness_weight", 0.15))),
        "duplicate_fitness_weight": max(0.0, float(ecology.get("duplicate_fitness_weight", 0.85))),
        "fitness_transform_scale_bb_per_100": max(1e-9, float(ecology.get("fitness_transform_scale_bb_per_100", 50.0))),
        "selection_prior_variance": max(0.0, float(ecology.get("selection_prior_variance", 400.0))),
        "selection_noise_sd_per_200_hands": max(0.0, float(ecology.get("selection_noise_sd_per_200_hands", 65.0))),
        "duplicate_selection_prior_variance": max(0.0, float(ecology.get("duplicate_selection_prior_variance", 1000.0))),
        "duplicate_selection_noise_fallback_sd_per_200_hands": max(0.0, float(ecology.get("duplicate_selection_noise_fallback_sd_per_200_hands", 65.0))),
        "duplicate_noise_floor_sd_per_200_hands": max(0.0, float(ecology.get("duplicate_noise_floor_sd_per_200_hands", 5.0))),
        "load_homozygous_selection_cost": max(0.0, min(1.0, float((biology or {}).get("load_homozygous_selection_cost", 0.04)))),
        "load_heterozygous_dominance": max(0.0, min(1.0, float((biology or {}).get("load_heterozygous_dominance", 0.1)))),
        "pollen_discount": (
            max(0.0, min(1.0, float((biology or {}).get("pollen_discount", 0.5))))
            if selection_enabled else 0.0
        ),
    }


def _default_duplicate_fossil_min_hands(
    combined_minimum: int, duplicate_fraction: float, shipped_default_roster: bool = False,
) -> int:
    combined_minimum = max(0, int(combined_minimum))
    duplicate_fraction = min(1.0, max(0.0, float(duplicate_fraction)))
    if (
        shipped_default_roster and combined_minimum == 600
        and math.isclose(duplicate_fraction, 0.5, rel_tol=0.0, abs_tol=1e-12)
    ):
        return 450
    return int(math.ceil(combined_minimum * duplicate_fraction))


def _apply_resume_config_defaults(
    config: dict[str, Any], *, target_code_version: str = CODE_VERSION,
    source_code_version: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Apply only the config migrations between the checkpoint's code versions.

    Direct v9 runs receive only the v10 pollen defaults. Older runs first receive
    the v9 load/fitness migration, then the v10 pollen defaults. Passing no source
    version retains the legacy behavior for callers migrating pre-v9 checkpoints.
    """
    changes: dict[str, dict[str, Any]] = {}
    biology = config.setdefault("biology", {})
    ecology = config.setdefault("ecology", {})

    def set_missing(section: dict[str, Any], key: str, value: Any, path: str) -> None:
        if key not in section:
            section[key] = value
            changes[path] = {"from": None, "to": value}

    apply_v9 = (
        target_code_version == PREVIOUS_CODE_VERSION
        or source_code_version != PREVIOUS_CODE_VERSION
    )
    apply_v10 = target_code_version == CODE_VERSION
    if apply_v9:
        baseline_zoo = ecology.get("baseline_zoo")
        used_legacy_default_baselines = (
            isinstance(baseline_zoo, list) and tuple(baseline_zoo) == LEGACY_DEFAULT_BASELINE_ZOO
        )
        uses_shipped_default_baselines = (
            isinstance(baseline_zoo, list)
            and tuple(baseline_zoo) in (LEGACY_DEFAULT_BASELINE_ZOO, SHIPPED_DEFAULT_BASELINE_ZOO)
        )
        old_within_weight = ecology.get("within_deme_fitness_weight")
        old_duplicate_weight = ecology.get("duplicate_fitness_weight")
        legacy_default_weights = (
            used_legacy_default_baselines
            and (old_within_weight is None or (
                isinstance(old_within_weight, (int, float))
                and not isinstance(old_within_weight, bool)
                and math.isclose(float(old_within_weight), 0.35, rel_tol=0.0, abs_tol=1e-12)
            ))
            and (old_duplicate_weight is None or (
                isinstance(old_duplicate_weight, (int, float))
                and not isinstance(old_duplicate_weight, bool)
                and math.isclose(float(old_duplicate_weight), 0.65, rel_tol=0.0, abs_tol=1e-12)
            ))
        )

        set_missing(biology, "load_homozygous_selection_cost", 0.04, "biology.load_homozygous_selection_cost")
        set_missing(biology, "load_heterozygous_dominance", 0.1, "biology.load_heterozygous_dominance")
        set_missing(ecology, "within_deme_fitness_weight", 0.15, "ecology.within_deme_fitness_weight")
        if "duplicate_panel_fossil_min_hands" not in ecology:
            combined_minimum = max(0, int(config.get("fossil_min_hands", 600)))
            duplicate_fraction = min(1.0, max(0.0, float(ecology.get("duplicate_hand_fraction", 0.5))))
            minimum_duplicate_hands = _default_duplicate_fossil_min_hands(
                combined_minimum, duplicate_fraction, uses_shipped_default_baselines,
            )
            ecology["duplicate_panel_fossil_min_hands"] = minimum_duplicate_hands
            changes["ecology.duplicate_panel_fossil_min_hands"] = {
                "from": None, "to": minimum_duplicate_hands,
            }
        if "duplicate_fitness_weight" not in ecology:
            ecology["duplicate_fitness_weight"] = 0.85
            changes["ecology.duplicate_fitness_weight"] = {"from": None, "to": 0.85}
        elif (
            legacy_default_weights
            and isinstance(ecology["duplicate_fitness_weight"], (int, float))
            and not isinstance(ecology["duplicate_fitness_weight"], bool)
            and math.isclose(float(ecology["duplicate_fitness_weight"]), 0.65, rel_tol=0.0, abs_tol=1e-12)
        ):
            ecology["duplicate_fitness_weight"] = 0.85
            changes["ecology.duplicate_fitness_weight"] = {"from": 0.65, "to": 0.85}

        if legacy_default_weights and old_within_weight is not None:
            ecology["within_deme_fitness_weight"] = 0.15
            changes["ecology.within_deme_fitness_weight"] = {"from": old_within_weight, "to": 0.15}

        if (
            isinstance(baseline_zoo, list)
            and tuple(baseline_zoo) == LEGACY_DEFAULT_BASELINE_ZOO
            and "limp-punisher" not in baseline_zoo
        ):
            baseline_zoo.append("limp-punisher")
            changes["ecology.baseline_zoo"] = {
                "from": list(LEGACY_DEFAULT_BASELINE_ZOO), "to": list(baseline_zoo),
            }

    if apply_v10:
        set_missing(biology, "pollen_discount", 0.5, "biology.pollen_discount")
        set_missing(biology, "selfing_fallback", False, "biology.selfing_fallback")
    return changes


def _duplicate_fossil_min_hands(config: dict[str, Any]) -> int:
    ecology = config.get("ecology", {})
    if "duplicate_panel_fossil_min_hands" in ecology:
        return max(0, int(ecology["duplicate_panel_fossil_min_hands"]))
    return _default_duplicate_fossil_min_hands(
        config.get("fossil_min_hands", 600), ecology.get("duplicate_hand_fraction", 0.5),
        isinstance(ecology.get("baseline_zoo"), list)
        and tuple(ecology["baseline_zoo"]) in (LEGACY_DEFAULT_BASELINE_ZOO, SHIPPED_DEFAULT_BASELINE_ZOO),
    )


def _effective_run_settings(config: dict[str, Any]) -> dict[str, Any]:
    ecology = config.get("ecology", {})
    settings = _effective_fitness_settings(ecology, biology=config.get("biology", {}))
    settings["duplicate_panel_fossil_min_hands"] = _duplicate_fossil_min_hands(config)
    return settings


def _read_lineage_records(run_dir: Path, max_bytes: int | None = None) -> dict[str, dict[str, Any]]:
    path = run_dir / "lineage.jsonl"
    records: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return records
    try:
        with path.open("rb") as stream:
            contents = stream.read(max_bytes) if max_bytes is not None else stream.read()
            for raw_line in contents.splitlines():
                try:
                    record = json.loads(raw_line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                if isinstance(record, dict) and isinstance(record.get("id"), str):
                    records[record["id"]] = record
    except (OSError, UnicodeDecodeError):
        return records
    return records


def _recoverable_metadata_seed(path: Path) -> int | None:
    """Read a seed even when other run.json fields are invalid."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    seed = value.get("seed") if isinstance(value, dict) else None
    return seed if isinstance(seed, int) and not isinstance(seed, bool) else None


def _recoverable_metadata_run_id(path: Path) -> str | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    run_id = value.get("run_id") if isinstance(value, dict) else None
    return run_id if isinstance(run_id, str) and run_id else None


def _recoverable_fossil_run_id(path: Path, committed_bytes: int) -> str | None:
    """Recover a unique run identity from the committed fossil prefix."""
    if committed_bytes <= 0 or not path.is_file():
        return None
    run_ids: set[str] = set()
    try:
        with path.open("rb") as stream:
            for raw_line in stream.read(committed_bytes).splitlines():
                try:
                    record = json.loads(raw_line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                if isinstance(record, dict):
                    run_id = record.get("run_id")
                    if isinstance(run_id, str) and run_id:
                        run_ids.add(run_id)
    except OSError:
        return None
    if len(run_ids) > 1:
        raise RuntimeError(f"Cannot resume {path.parent}: committed fossils contain conflicting run_id values")
    return next(iter(run_ids), None)


def _upgrade_individual_schema(
    checkpoint: dict[str, Any], run_dir: Path,
    lineage_records: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Backfill instance fields hidden by dataclass class-level defaults."""
    population = checkpoint.get("population", [])
    founder_pool = checkpoint.get("founder_pool", [])
    if not isinstance(population, list) or not isinstance(founder_pool, list):
        return {}
    individuals = [item for deme in population if isinstance(deme, list) for item in deme]
    individuals.extend(founder_pool)
    lineage = lineage_records if lineage_records is not None else _read_lineage_records(run_dir)
    valid_birth_modes = {"founder", "sexual", "selfed", "clone", "immigrant"}
    for individual in individuals:
        state = getattr(individual, "__dict__", None)
        if not isinstance(state, dict):
            continue
        record = lineage.get(str(state.get("id", getattr(individual, "id", ""))), {})
        if "hands_history" not in state:
            individual.hands_history = []
        if "ancestry" not in state:
            individual.ancestry = dict(record.get("ancestry", {})) if isinstance(record.get("ancestry", {}), dict) else {}
        if "birth_mode" not in state:
            recovered_mode = record.get("birth_mode")
            individual.birth_mode = recovered_mode if recovered_mode in valid_birth_modes else "unknown"
        if "founder_genome_origin" not in state:
            individual.founder_genome_origin = str(record.get("founder_genome_origin", "unspecified"))
        if "founder_template_id" not in state:
            template_id = record.get("founder_template_id")
            individual.founder_template_id = template_id if isinstance(template_id, str) else None
        if "founder_template_self_kinship" not in state:
            raw_self_kinship = record.get("founder_template_self_kinship")
            try:
                individual.founder_template_self_kinship = (
                    min(1.0, max(0.5, float(raw_self_kinship)))
                    if raw_self_kinship is not None else None
                )
            except (TypeError, ValueError):
                individual.founder_template_self_kinship = None
        if "pedigree_inbreeding" not in state:
            raw_inbreeding = record.get("pedigree_inbreeding", 0.0)
            try:
                individual.pedigree_inbreeding = min(1.0, max(0.0, float(raw_inbreeding)))
            except (TypeError, ValueError):
                individual.pedigree_inbreeding = 0.0
        schema_version = state.get("schema_version")
        if schema_version is None or (isinstance(schema_version, int) and not isinstance(schema_version, bool) and schema_version == 1):
            individual.schema_version = INDIVIDUAL_SCHEMA_VERSION

    living = [item for deme in population if isinstance(deme, list) for item in deme]
    founder_pool_by_id = {item.id: item for item in founder_pool if isinstance(item, Individual)}
    for template in founder_pool_by_id.values():
        state = template.__dict__
        origin = state.get("founder_genome_origin", "unspecified")
        if origin == "unspecified" or (
            origin == "fresh_random_draw" and (template.founder or "").startswith("random-fallback:")
        ):
            # A fallback pool member is a fixed genome template. Initial
            # population members draw new random genomes from it, but event
            # clones can inherit this exact pooled genome.
            is_template = (template.founder or "").startswith("random-fallback:") or homozygous_genome(template.genome)
            origin = "template" if is_template else "fresh_random_draw"
        template_id = state.get("founder_template_id")
        self_kinship = state.get("founder_template_self_kinship")
        if origin == "template":
            template_id = template_id or template.id
            self_kinship = float(self_kinship if self_kinship is not None else (1.0 if homozygous_genome(template.genome) else 0.5))
            template.pedigree_inbreeding = 2.0 * self_kinship - 1.0
        template.founder_genome_origin = origin
        template.founder_template_id = template_id if isinstance(template_id, str) else None
        template.founder_template_self_kinship = self_kinship
        record = lineage.setdefault(template.id, _lineage_record(template))
        record.update({
            "founder_genome_origin": template.founder_genome_origin,
            "founder_template_id": template.founder_template_id,
            "founder_template_self_kinship": template.founder_template_self_kinship,
            "pedigree_inbreeding": template.pedigree_inbreeding,
        })

    # Backfill provenance for the whole committed pedigree before replay.
    # Most generation-zero copies have died in live runs, but their parent IDs
    # still identify the fixed template they copied. Random-fallback seeds are
    # the exception: generation-zero residents draw fresh genomes from that
    # pool entry rather than copying its genotype.
    for record in lineage.values():
        if not isinstance(record, dict):
            continue
        raw_parents = record.get("parents", ())
        if not isinstance(raw_parents, (list, tuple)) or len(raw_parents) != 2:
            continue
        parent_id = raw_parents[0] if raw_parents[0] == raw_parents[1] else None
        template = founder_pool_by_id.get(parent_id) if isinstance(parent_id, str) else None
        if template is None or template.founder_genome_origin != "template":
            continue
        mode = str(record.get("birth_mode", "unknown"))
        try:
            birth_generation = int(record.get("birth_generation", 0) or 0)
        except (TypeError, ValueError):
            birth_generation = 0
        fallback = (template.founder or "").startswith("random-fallback:")
        copied = mode in {"clone", "immigrant"} or (
            mode == "founder" and (not fallback or birth_generation > 0)
        )
        if copied:
            self_kinship = float(
                template.founder_template_self_kinship
                if template.founder_template_self_kinship is not None else 0.5
            )
            record.update({
                "founder_genome_origin": "template_copy",
                "founder_template_id": template.founder_template_id or template.id,
                "founder_template_self_kinship": self_kinship,
                "pedigree_inbreeding": 2.0 * self_kinship - 1.0,
            })
        elif mode == "founder" and fallback and birth_generation <= 0:
            record.update({
                "founder_genome_origin": "fresh_random_draw",
                "founder_template_id": None,
                "founder_template_self_kinship": None,
            })

    for individual in living:
        state = individual.__dict__
        record = lineage.setdefault(individual.id, _lineage_record(individual))
        origin = state.get("founder_genome_origin", "unspecified")
        template_id = state.get("founder_template_id")
        self_kinship = state.get("founder_template_self_kinship")
        recovered_origin = record.get("founder_genome_origin")
        if recovered_origin == "template_copy" and origin in {"unspecified", "fresh_random_draw"}:
            origin = recovered_origin
            template_id = record.get("founder_template_id")
            self_kinship = record.get("founder_template_self_kinship")
        parents = record.get("parents", state.get("parents", (None, None)))
        parent_id = parents[0] if isinstance(parents, (list, tuple)) and len(parents) == 2 and parents[0] == parents[1] else None
        source = founder_pool_by_id.get(parent_id) if isinstance(parent_id, str) else None
        copied_template = bool(
            source and source.founder_genome_origin == "template"
            and individual.genome == source.genome
        )
        if copied_template and origin in {"unspecified", "fresh_random_draw"}:
            origin = "template_copy"
            template_id = source.founder_template_id or source.id
            self_kinship = source.founder_template_self_kinship
            individual.pedigree_inbreeding = 2.0 * float(self_kinship or 0.5) - 1.0
        elif origin == "unspecified" and individual.birth_generation == 0 and individual.birth_mode == "founder":
            # The seeded population's random-fallback entries draw a new genome
            # instead of copying the fallback template's exact genome.
            origin = "fresh_random_draw"
        individual.founder_genome_origin = origin
        individual.founder_template_id = template_id if isinstance(template_id, str) else None
        individual.founder_template_self_kinship = self_kinship
        record.update({
            "founder_genome_origin": individual.founder_genome_origin,
            "founder_template_id": individual.founder_template_id,
            "founder_template_self_kinship": individual.founder_template_self_kinship,
            "pedigree_inbreeding": individual.pedigree_inbreeding,
        })

    matrix = checkpoint.get("kinship")
    living_ids = {item.id for item in living}
    template_ids = {item.id for item in founder_pool if item.founder_genome_origin == "template"}
    matrix_ids = living_ids | template_ids
    matrix_is_usable = (
        isinstance(matrix, dict)
        and all(isinstance(matrix.get(identifier), dict) for identifier in matrix_ids)
        and all(
            isinstance(matrix[identifier].get(other), (int, float))
            for identifier in matrix_ids for other in matrix_ids
        )
    )
    if matrix_is_usable and checkpoint.get("kinship_model_version") == KINSHIP_MODEL_VERSION:
        attach_kinship_matrix(living, matrix)
        attach_kinship_matrix(founder_pool, matrix)
        checkpoint["kinship"] = prune_kinship_matrix(living, matrix, template_ids)
        checkpoint.setdefault("legacy_kinship_assumed_unrelated_count", 0)
    else:
        reconstructed, assumed_unrelated = reconstruct_kinship_matrix(living + founder_pool, lineage)
        attach_kinship_matrix(living, reconstructed)
        attach_kinship_matrix(founder_pool, reconstructed)
        reconstructed = prune_kinship_matrix(living, reconstructed, template_ids)
        checkpoint["kinship"] = reconstructed
        checkpoint["legacy_kinship_assumed_unrelated_count"] = assumed_unrelated
    attach_kinship_matrix(founder_pool, checkpoint["kinship"])
    checkpoint["kinship_model_version"] = KINSHIP_MODEL_VERSION
    for individual in founder_pool:
        schema_version = individual.__dict__.get("schema_version")
        if schema_version is None or (isinstance(schema_version, int) and not isinstance(schema_version, bool) and schema_version == 1):
            individual.schema_version = INDIVIDUAL_SCHEMA_VERSION
        if "kinship" not in individual.__dict__:
            individual.kinship = {}
    return lineage


def _upgrade_duplicate_fitness_history(checkpoint: dict[str, Any]) -> None:
    """Keep old absolute panel scores diagnostic-only after centered fitness ships."""
    if checkpoint.get("duplicate_fitness_model_version") == 1:
        return
    population = checkpoint.get("population", [])
    for individual in (item for deme in population if isinstance(deme, list) for item in deme):
        absolute_history = list(getattr(individual, "duplicate_score_history", []))
        panel_history = list(getattr(individual, "duplicate_panel_score_history", []))
        if absolute_history and not panel_history:
            individual.duplicate_panel_score_history = absolute_history
        # Legacy values contain the shared panel offset and cannot be centered
        # after the fact because dead candidates and generation labels are gone.
        individual.duplicate_score_history = []
        individual.duplicate_hands_history = []
        individual.duplicate_noise_history = []
    checkpoint["duplicate_fitness_model_version"] = 1


def _backfill_score_history_provenance(
    checkpoint: dict[str, Any], run_dir: Path,
) -> None:
    """Backfill provenance from committed metrics and transfer records only."""
    individuals = [
        item for deme in checkpoint.get("population", []) if isinstance(deme, list)
        for item in deme
    ]
    duplicate_needed = {
        item.id for item in individuals
        if len(getattr(item, "duplicate_ranking_history", []))
        < min(len(getattr(item, "duplicate_score_history", [])), len(getattr(item, "duplicate_hands_history", [])))
    }
    within_needed = {
        item.id for item in individuals
        if len(getattr(item, "within_deme_ranking_history", []))
        < min(
            len(getattr(item, "within_deme_energy_history", item.energy_history)),
            len(getattr(item, "within_deme_hands_history", item.hands_history)),
        )
    }
    if not duplicate_needed and not within_needed:
        return

    offsets = checkpoint.get("output_offsets", {})
    metric_rows_by_id: dict[str, list[dict[str, Any]]] = {identifier: [] for identifier in duplicate_needed}
    metrics_offset = int(offsets.get("metrics.jsonl", 0))
    metrics_path = run_dir / "metrics.jsonl"
    if duplicate_needed and metrics_offset > 0 and metrics_path.is_file():
        try:
            with metrics_path.open("rb") as stream:
                content = stream.read(metrics_offset)
            for raw_line in content.splitlines():
                try:
                    row = json.loads(raw_line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                if not isinstance(row, dict) or not isinstance(row.get("generation"), int):
                    continue
                accounting = row.get("energy_accounting", {})
                panel = accounting.get("duplicate_panel", {}) if isinstance(accounting, dict) else {}
                hands_map = panel.get("hands_by_individual", {}) if isinstance(panel, dict) else {}
                if not isinstance(hands_map, dict):
                    continue
                for identifier in duplicate_needed:
                    hands = hands_map.get(identifier, 0)
                    if isinstance(hands, (int, float)) and hands > 0:
                        fitness = accounting.get("fitness_configuration", {}) if isinstance(accounting, dict) else {}
                        metric_rows_by_id[identifier].append({
                            "generation": int(row["generation"]), "hands": int(hands),
                            "panel_id": row.get("training_panel_id") or fitness.get("panel_id"),
                            "code_version": row.get("code_version"),
                            "policy_code_version": row.get("policy_code_version"),
                        })
        except OSError:
            pass

    committed_events: list[dict[str, Any]] = []
    events_offset = int(offsets.get("events.jsonl", 0))
    events_path = run_dir / "events.jsonl"
    if events_offset > 0 and events_path.is_file():
        try:
            with events_path.open("rb") as stream:
                content = stream.read(events_offset)
            for raw_line in content.splitlines():
                try:
                    row = json.loads(raw_line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                if isinstance(row, dict):
                    committed_events.append(row)
        except OSError:
            committed_events = []

    code_upgrades = sorted(
        (
            (int(event["generation"]), event.get("from_version"), event.get("to_version"))
            for event in committed_events
            if event.get("event") == "code_upgrade"
            and isinstance(event.get("generation"), int)
        ),
        key=lambda item: item[0],
    )

    def code_version_for_generation(generation: int) -> str:
        if not code_upgrades:
            return "unknown"
        version = code_upgrades[0][1]
        for upgrade_generation, _, upgraded_version in code_upgrades:
            if upgrade_generation > generation:
                break
            version = upgraded_version
        return version if isinstance(version, str) and version else "unknown"

    ambiguous_hgt_ids: set[str] = set()
    ambiguous_hgt_all = False
    for event in committed_events:
        if event.get("event") != "horizontal_gene_transfer":
            continue
        parameters = event.get("parameters", {})
        recipient = parameters.get("recipient") if isinstance(parameters, dict) else None
        changed = parameters.get("strategy_phenotype_changed") if isinstance(parameters, dict) else None
        if changed is False:
            continue
        if isinstance(recipient, str) and recipient:
            if changed is not True:
                ambiguous_hgt_ids.add(recipient)
        elif changed is not True:
            ambiguous_hgt_all = True

    for individual in individuals:
        if ambiguous_hgt_all or individual.id in ambiguous_hgt_ids:
            # Older HGT records omit whether the expressed strategy changed.
            # The historical scores cannot be tied safely to the present genome.
            for name in (
                "energy_history", "hands_history", "within_deme_energy_history",
                "within_deme_hands_history", "within_deme_ranking_history",
                "duplicate_score_history", "duplicate_panel_score_history",
                "duplicate_hands_history", "duplicate_noise_history", "duplicate_ranking_history",
            ):
                setattr(individual, name, [])
            individual.fitness = 1.0
            continue

        score_history = list(getattr(individual, "duplicate_score_history", []))
        hands_history = [int(value) for value in getattr(individual, "duplicate_hands_history", [])]
        n_duplicate = min(len(score_history), len(hands_history))
        if n_duplicate:
            score_history = score_history[-n_duplicate:]
            hands_history = hands_history[-n_duplicate:]
            individual.duplicate_score_history = score_history
            individual.duplicate_hands_history = hands_history
            individual.duplicate_noise_history = list(getattr(individual, "duplicate_noise_history", []))[-n_duplicate:]
            individual.duplicate_panel_score_history = list(getattr(individual, "duplicate_panel_score_history", []))[-n_duplicate:]
        provenance = list(getattr(individual, "duplicate_ranking_history", []))[-n_duplicate:] if n_duplicate else []
        missing = max(0, n_duplicate - len(provenance))
        if missing:
            candidate_rows = metric_rows_by_id.get(individual.id, [])[-n_duplicate:]
            exact_match = len(candidate_rows) == n_duplicate and [row["hands"] for row in candidate_rows] == hands_history
            inferred: list[dict[str, Any]] = []
            if exact_match:
                for row in candidate_rows[:missing]:
                    code_version = row.get("code_version")
                    if not isinstance(code_version, str) or not code_version:
                        code_version = code_version_for_generation(row["generation"])
                    recovered = bool(row.get("panel_id")) and code_version != "unknown"
                    inferred.append({
                        **row, "code_version": code_version,
                        **({} if recovered else {"provenance_recovered": False}),
                    })
            else:
                inferred = [
                    {
                        "generation": None, "hands": hand, "panel_id": None,
                        "code_version": "unknown", "policy_code_version": None,
                        "provenance_recovered": False,
                    }
                    for hand in hands_history[:missing]
                ]
            individual.duplicate_ranking_history = inferred + provenance
        elif n_duplicate:
            individual.duplicate_ranking_history = provenance

        within_energy = list(getattr(individual, "within_deme_energy_history", individual.energy_history))
        within_hands = [int(value) for value in getattr(individual, "within_deme_hands_history", individual.hands_history)]
        n_within = min(len(within_energy), len(within_hands))
        within_provenance = list(getattr(individual, "within_deme_ranking_history", []))[-n_within:] if n_within else []
        missing_within = max(0, n_within - len(within_provenance))
        if missing_within:
            placeholders = [
                {
                    "generation": None, "hands": hand, "panel_id": None,
                    "code_version": "unknown", "policy_code_version": None,
                    "provenance_recovered": False,
                }
                for hand in within_hands[:missing_within]
            ]
            individual.within_deme_ranking_history = placeholders + within_provenance


def _min_mating_success(speciation: dict[str, Any]) -> float:
    """Read the current threshold or convert the legacy isolation measure."""
    if "min_mating_success" in speciation:
        return float(speciation["min_mating_success"])
    if "isolation_threshold" in speciation:
        return 1.0 - float(speciation["isolation_threshold"])
    return 0.28


class _RunLock:
    """Advisory single-writer lock held for the complete run operation."""

    def __init__(self, run_dir: Path) -> None:
        self.path = run_dir / "run.lock"
        self.pid = os.getpid()
        self.descriptor: int | None = None

    def __enter__(self) -> "_RunLock":
        descriptor = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            try:
                os.lseek(descriptor, 0, os.SEEK_SET)
                lock_info = os.read(descriptor, 64).decode("ascii", errors="replace").strip()
            finally:
                os.close(descriptor)
            detail = f" (PID {lock_info})" if lock_info.isdigit() else ""
            raise RuntimeError(f"Run directory is locked by another writer{detail}: {self.path.parent}") from exc
        except BaseException:
            os.close(descriptor)
            raise
        try:
            os.ftruncate(descriptor, 0)
            os.lseek(descriptor, 0, os.SEEK_SET)
            os.write(descriptor, f"{self.pid}\n".encode("ascii"))
            os.fsync(descriptor)
        except BaseException:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
            finally:
                os.close(descriptor)
            raise
        self.descriptor = descriptor
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if self.descriptor is not None:
            try:
                fcntl.flock(self.descriptor, fcntl.LOCK_UN)
            finally:
                os.close(self.descriptor)
                self.descriptor = None


def _build_founder_pool(config: dict[str, Any], rng: random.Random, load_loci: int) -> tuple[list[Individual], list[str]]:
    founder_cfg = config.get("founders", {})
    records, notices = load_founders(founder_cfg.get("directory"))
    pool: list[Individual] = []
    author_alias = {"neon": "neon", "sol": "sol", "opus": "opus"}
    for idx, record in enumerate(records):
        source_file = str(record.get("source_file", "")).removesuffix(".json")
        tag = source_file or str(record.get("author_model", "unknown"))
        author = next((name for name in ("neon", "sol", "opus") if name in tag.lower()), "random")
        genome = founder_genome(record["genes"], rng, record.get("life_history"), load_loci)
        identifier = f"founder-{tag}-{idx:03d}"
        self_kinship = 1.0 if homozygous_genome(genome) else 0.5
        pool.append(Individual(
            id=identifier, genome=genome, age=1, birth_generation=0,
            founder=tag, species="founder",
            ancestry={name: float(name == author) for name in ("neon", "sol", "opus", "random")},
            founder_genome_origin="template", founder_template_id=identifier,
            founder_template_self_kinship=self_kinship,
            pedigree_inbreeding=2.0 * self_kinship - 1.0,
        ))
    requested_authors: set[str] = set()
    for deme in config.get("demes", []):
        requested_authors.update(deme.get("founder_authors", []))
    if not pool:
        for author in sorted(requested_authors or {"random"}):
            identifier = f"founder-random-{author}"
            genome = random_genome(rng, load_loci)
            self_kinship = 1.0 if homozygous_genome(genome) else 0.5
            pool.append(Individual(
                id=identifier, genome=genome,
                age=1, birth_generation=0, founder=f"random-fallback:{author}", species="founder",
                ancestry={"neon": 0.0, "sol": 0.0, "opus": 0.0, "random": 1.0},
                founder_genome_origin="template", founder_template_id=identifier,
                founder_template_self_kinship=self_kinship,
                pedigree_inbreeding=2.0 * self_kinship - 1.0,
            ))
    else:
        # Keep a random-genome lineage available for any author with missing source data.
        present = {x.founder for x in pool}
        for author in sorted(requested_authors - {"mixed"}):
            if author not in present and author_alias.get(author, author) not in present:
                notices.append(f"No founder record for {author}; a random genome will seed that lineage.")
                warnings.warn(notices[-1], RuntimeWarning, stacklevel=2)
                identifier = f"founder-random-{author}"
                genome = random_genome(rng, load_loci)
                self_kinship = 1.0 if homozygous_genome(genome) else 0.5
                pool.append(Individual(
                    id=identifier, genome=genome,
                    age=1, birth_generation=0, founder=f"random-fallback:{author}", species="founder",
                    ancestry={"neon": 0.0, "sol": 0.0, "opus": 0.0, "random": 1.0},
                    founder_genome_origin="template", founder_template_id=identifier,
                    founder_template_self_kinship=self_kinship,
                    pedigree_inbreeding=2.0 * self_kinship - 1.0,
                ))
    return pool, notices


_EXECUTOR: tuple[int, ProcessPoolExecutor] | None = None


def _shared_executor(workers: int) -> ProcessPoolExecutor:
    """One long-lived worker pool per process, so workers pay import and table
    warm-up costs once per run instead of once per generation."""
    global _EXECUTOR
    workers = min(2, max(1, workers))
    if _EXECUTOR is None or _EXECUTOR[0] != workers:
        if _EXECUTOR is not None:
            _EXECUTOR[1].shutdown(wait=True, cancel_futures=True)
        context = multiprocessing.get_context("spawn")
        _EXECUTOR = (workers, ProcessPoolExecutor(max_workers=workers, mp_context=context))
    return _EXECUTOR[1]


def _shutdown_executor() -> None:
    global _EXECUTOR
    if _EXECUTOR is not None:
        _, executor = _EXECUTOR
        _EXECUTOR = None
        executor.shutdown(wait=True, cancel_futures=True)


def _seed_population(
    config: dict[str, Any], rng: random.Random, next_id: int = 0,
    species_label_counter: list[int] | None = None,
) -> tuple[list[list[Individual]], list[int], int, list[dict[str, Any]], list[Individual]]:
    population_cfg = config.get("population", {})
    n_demes = int(population_cfg.get("demes", len(config.get("demes", [])) or 4))
    default_k = int(population_cfg.get("capacity", 48))
    deme_specs = [dict(spec) for spec in config.get("demes", [])]
    while len(deme_specs) < n_demes:
        deme_specs.append({"name": f"deme-{len(deme_specs)}", "founder_authors": []})
    capacities = [int(deme_specs[i].get("capacity", default_k)) for i in range(n_demes)]
    load_loci = int(config.get("biology", {}).get("load_loci", 24))
    founder_pool, _ = _build_founder_pool(config, rng, load_loci)
    population: list[list[Individual]] = []
    roots = []
    for template in founder_pool:
        roots.append(_lineage_record(template))
    for deme_index, capacity in enumerate(capacities):
        spec = deme_specs[deme_index] if deme_index < len(deme_specs) else {}
        authors = set(spec.get("founder_authors", []))
        candidates = [x for x in founder_pool if x.founder and (x.founder in authors or x.founder.removeprefix("random-fallback:") in authors)]
        if not candidates and "mixed" in authors:
            candidates = founder_pool
        if not candidates:
            candidates = founder_pool
        deme: list[Individual] = []
        for _ in range(capacity):
            source = rng.choice(candidates) if candidates else None
            if source and not (source.founder or "").startswith("random-fallback:"):
                individual = clone_individual(source, f"i{next_id:09d}", 0, deme_index, birth_mode="founder")
                individual.age = rng.randint(1, 3)
                individual.founder = source.founder
            elif source:
                individual = Individual(
                    f"i{next_id:09d}", random_genome(rng, load_loci), age=rng.randint(1, 3),
                    birth_generation=0, deme=deme_index, parents=(source.id, source.id),
                    founder=source.founder,
                    ancestry={"neon": 0.0, "sol": 0.0, "opus": 0.0, "random": 1.0},
                    founder_genome_origin="fresh_random_draw",
                )
            else:
                individual = Individual(
                    f"i{next_id:09d}", random_genome(rng, load_loci), age=1,
                    birth_generation=0, deme=deme_index, founder="random",
                    ancestry={"neon": 0.0, "sol": 0.0, "opus": 0.0, "random": 1.0},
                    founder_genome_origin="fresh_random_draw",
                )
            next_id += 1
            deme.append(individual)
        population.append(deme)
    label_counter = species_label_counter if species_label_counter is not None else [0]
    ecology = config.get("ecology", {})
    speciation = config.get("speciation", {})
    detect_species(
        [x for deme in population for x in deme],
        float(speciation.get("genetic_threshold", 0.20)),
        hybrid_strength=float(config.get("biology", {}).get("hybrid_incompatibility", 10.0)),
        generation=0,
        min_mating_success=_min_mating_success(speciation),
        mating_attempts=int(ecology.get("mating_attempts", 3)),
        selection_enabled=bool(ecology.get("selection_enabled", True)),
        label_factory=lambda: _next_species_identifier(label_counter),
    )
    roots.extend(_lineage_record(x) for deme in population for x in deme)
    return population, capacities, next_id, roots, founder_pool


def _make_table_groups(
    demes: list[list[Individual]], table_size: int, rng: random.Random,
    visitor_rate: float, baseline_fraction: float, baseline_names: list[str],
) -> list[tuple[int | None, list[Individual | dict[str, Any]]]]:
    groups: list[tuple[int | None, list[Individual | dict[str, Any]]]] = []
    singletons: list[Individual] = []
    for deme_index, deme in enumerate(demes):
        shuffled = list(deme)
        rng.shuffle(shuffled)
        while shuffled:
            use_baseline = bool(baseline_names) and rng.random() < baseline_fraction and table_size >= 2
            genome_slots = table_size - int(use_baseline)
            group = shuffled[:genome_slots]
            del shuffled[:genome_slots]
            if use_baseline and group:
                group.append({"kind": "baseline", "id": f"baseline-{rng.getrandbits(32):08x}", "name": rng.choice(baseline_names)})  # type: ignore[arg-type]
            if sum(isinstance(x, Individual) for x in group) >= 2 or (len(group) >= 2 and any(isinstance(x, dict) for x in group)):
                groups.append((deme_index, group))
            else:
                singletons.extend(x for x in group if isinstance(x, Individual))
    rng.shuffle(singletons)
    for start in range(0, len(singletons), table_size):
        group = singletons[start:start + table_size]
        if len(group) >= 2:
            groups.append((None, group))
        elif group and baseline_names and table_size >= 2 and baseline_fraction > 0 and rng.random() < baseline_fraction:
            groups.append((group[0].deme, [group[0], {"kind": "baseline", "id": f"baseline-{rng.getrandbits(32):08x}", "name": rng.choice(baseline_names)}]))
    # Trade one seat between selected tables to model visitors without seating any
    # organism twice or changing the number of participants.
    if len(groups) > 1:
        for idx in range(len(groups)):
            if rng.random() < visitor_rate:
                other = rng.randrange(len(groups) - 1)
                if other >= idx:
                    other += 1
                genome_a = [i for i, x in enumerate(groups[idx][1]) if isinstance(x, Individual)]
                genome_b = [i for i, x in enumerate(groups[other][1]) if isinstance(x, Individual)]
                if genome_a and genome_b:
                    a, b = genome_a[-1], genome_b[-1]
                    groups[idx][1][a], groups[other][1][b] = groups[other][1][b], groups[idx][1][a]
    return groups


def _run_table_call(args: tuple[Any, list[dict[str, Any]], int, Any, int]) -> Any:
    function, seats, hands, climate, seed = args
    return function(seats, hands, climate, seed)


def _seat_spec(ind: Individual) -> dict[str, Any]:
    expressed = ind.phenotype()
    return {
        "kind": "genome", "id": ind.id,
        "phenotype": {gene: expressed[gene] for gene in STRATEGY_GENES},
        "load_noise": ind.load_noise(),
    }


def _paired_seed(run_seed: int, generation: int, deme: int, rotation: int) -> int:
    payload = f"evopoker-paired-duplicate-v1:{run_seed}:{generation}:{deme}:{rotation}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _read_training_fossils(path: Path | None, generation: int, min_age: int) -> list[dict[str, Any]]:
    if path is None or not path.is_file():
        return []
    eligible_by_genome: dict[str, dict[str, Any]] = {}
    try:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except (json.JSONDecodeError, TypeError):
                    continue
                fossil_generation = row.get("generation")
                phenotype = row.get("phenotype")
                fossil_id = row.get("id")
                if (
                    not isinstance(fossil_generation, int)
                    or generation - fossil_generation < min_age
                    or not isinstance(phenotype, dict)
                    or not isinstance(fossil_id, str)
                ):
                    continue
                genome = row.get("genome")
                identity = genome if isinstance(genome, dict) else phenotype
                genome_hash = hashlib.sha256(
                    json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
                ).hexdigest()
                item = {
                    "kind": "genome",
                    "id": f"training-fossil-{fossil_id}-g{fossil_generation}",
                    "phenotype": {gene: float(phenotype[gene]) for gene in STRATEGY_GENES if gene in phenotype},
                    "load_noise": max(0.0, min(1.0, float(row.get("load_noise", 0.0)))),
                    "source_id": fossil_id,
                    "source_generation": fossil_generation,
                    "genome_hash": genome_hash,
                }
                current = eligible_by_genome.get(genome_hash)
                if current is None or fossil_generation > current["source_generation"]:
                    eligible_by_genome[genome_hash] = item
    except OSError:
        return []
    return sorted(
        eligible_by_genome.values(),
        key=lambda item: (item["source_generation"], item["source_id"]),
    )


def _training_panel_id(seats: list[dict[str, Any]]) -> str:
    payload = json.dumps(seats, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return "panel-" + hashlib.sha256(payload.encode()).hexdigest()[:16]


def _registered_baseline_names(ecology: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Return installed baseline names and the one supported pending name."""
    configured = [name for name in ecology.get("baseline_zoo", []) if isinstance(name, str)]
    available = set(BASELINE_NAMES)
    unavailable = sorted(set(configured) - available)
    unsupported = [name for name in unavailable if name not in PENDING_BASELINES]
    if unsupported:
        raise ValueError(f"Unknown baseline names in ecology.baseline_zoo: {', '.join(unsupported)}")
    return [name for name in dict.fromkeys(configured) if name in available], unavailable


def _training_panel_rotation_orders(
    seats: list[dict[str, Any]], run_seed: int, generation: int,
) -> dict[str, list[str]]:
    orders: dict[str, list[str]] = {"baseline": [], "founder": [], "fossil": []}
    for seat in seats:
        identifier = str(seat.get("id", ""))
        category = (
            "baseline" if identifier.startswith("training-baseline-") else
            "fossil" if identifier.startswith("training-fossil-") else
            "founder" if identifier.startswith("training-founder-") else None
        )
        if category:
            orders[category].append(identifier)
    seed_payload = f"evopoker-panel-rotation-v1:{run_seed}:{generation}".encode()
    seed = int.from_bytes(hashlib.sha256(seed_payload).digest()[:8], "big")
    rng = random.Random(seed)
    for identifiers in orders.values():
        rng.shuffle(identifiers)
    return orders


def _panel_category_counts(
    opponent_count: int, orders: dict[str, list[str]],
    generation: int = 0, deme_index: int = 0, rotation: int = 0,
    table_size: int = 6,
) -> dict[str, int]:
    present = [name for name in ("baseline", "founder", "fossil") if orders.get(name)]
    if not present or opponent_count <= 0:
        return {name: 0 for name in ("baseline", "founder", "fossil")}
    counts = {name: 0 for name in ("baseline", "founder", "fossil")}
    if opponent_count < len(present):
        offset = (
            int(generation) * max(1, int(table_size))
            + int(deme_index) * max(1, int(table_size))
            + int(rotation)
        ) % len(present)
        for index in range(opponent_count):
            counts[present[(offset + index) % len(present)]] += 1
        return counts

    available = {name: len(orders[name]) for name in present}
    cap_counts_to_available = sum(available.values()) >= opponent_count
    for name in present:
        counts[name] = 1
    weights = {"baseline": 0.2, "founder": 0.6, "fossil": 0.2}
    total_weight = sum(weights[name] for name in present)
    targets = {name: opponent_count * weights[name] / total_weight for name in present}
    while sum(counts.values()) < opponent_count:
        eligible = [
            name for name in present
            if not cap_counts_to_available or counts[name] < available[name]
        ]
        if not eligible:
            break
        selected = max(
            eligible,
            key=lambda name: (targets[name] - counts[name], name == "founder", name == "baseline"),
        )
        counts[selected] += 1
    return counts


def _panel_lineups(
    panel_state: dict[str, Any], table_size: int, generation: int, deme_index: int,
    run_seed: int = 0,
) -> list[list[dict[str, Any]]]:
    """Build the deme's per-seat opponent rotations with 1:3:1 six-max mix."""
    seats = panel_state.get("seats", [])
    by_id = {str(seat.get("id")): seat for seat in seats if isinstance(seat, dict)}
    orders = panel_state.get("rotation_orders")
    if not isinstance(orders, dict):
        orders = _training_panel_rotation_orders(
            seats, run_seed, int(panel_state.get("last_refresh_generation", 0)),
        )
    orders = {
        category: list(orders.get(category, []))
        for category in ("baseline", "founder", "fossil")
    }
    seed_payload = f"evopoker-panel-season-permutation-v1:{run_seed}:{generation}:{deme_index}".encode()
    season_seed = int.from_bytes(hashlib.sha256(seed_payload).digest()[:8], "big")
    season_rng = random.Random(season_seed)
    opponent_count = max(0, int(table_size) - 1)
    rotations = max(1, int(table_size))
    lineups: list[list[dict[str, Any]]] = []
    for rotation in range(rotations):
        counts = _panel_category_counts(
            opponent_count, orders, generation, deme_index, rotation, table_size,
        )
        opponents: list[dict[str, Any]] = []
        for category in ("baseline", "founder", "fossil"):
            identifiers = orders.get(category, [])
            count = counts[category]
            if not identifiers or count <= 0:
                continue
            start = (
                int(generation) * rotations * count
                + int(deme_index) * rotations * count
                + rotation * count
            ) % len(identifiers)
            for offset in range(count):
                identifier = identifiers[(start + offset) % len(identifiers)]
                seat = by_id.get(identifier)
                if seat is not None:
                    opponents.append(dict(seat))
        season_rng.shuffle(opponents)
        lineups.append(opponents)
    # Reassign the six precomputed opponent sets to hero rotations each season.
    # The returned mapping is shared by every candidate in this deme-season.
    season_rng.shuffle(lineups)
    return lineups


def _refresh_training_panel(
    checkpoint_state: dict[str, Any], ecology: dict[str, Any], generation: int,
    founder_pool: list[Individual] | None, fossils_path: Path | None, run_seed: int,
) -> dict[str, Any]:
    configured_baseline_names, unavailable_baseline_names = _registered_baseline_names(ecology)
    existing = checkpoint_state.get("training_panel")
    refresh_every = max(1, int(ecology.get("duplicate_panel_refresh_generations", 25)))
    last_refresh = existing.get("last_refresh_generation") if isinstance(existing, dict) else None
    if (
        isinstance(existing, dict)
        and isinstance(existing.get("seats"), list)
        and existing.get("format_version") == TRAINING_PANEL_FORMAT_VERSION
        and isinstance(last_refresh, int)
        and generation - last_refresh < refresh_every
    ):
        if not isinstance(existing.get("panel_id"), str):
            existing["panel_id"] = _training_panel_id(existing["seats"])
        if not isinstance(existing.get("rotation_orders"), dict):
            existing["rotation_orders"] = _training_panel_rotation_orders(
                existing["seats"], run_seed, int(last_refresh),
            )
        return existing

    baseline_names = [
        name for name in dict.fromkeys((*BASELINE_NAMES, *configured_baseline_names))
    ]
    panel = [
        {"kind": "baseline", "id": f"training-baseline-{name}", "name": name}
        for name in baseline_names
    ]
    for founder in founder_pool or []:
        if not founder.founder or founder.founder.startswith("random-fallback:"):
            continue
        seat = _seat_spec(founder)
        seat["id"] = f"training-founder-{founder.id}"
        panel.append(seat)

    min_fossil_age = max(0, int(ecology.get("duplicate_panel_fossil_min_age", 25)))
    fossil_limit = max(0, int(ecology.get("duplicate_panel_fossil_count", 12)))
    eligible = _read_training_fossils(fossils_path, generation, min_fossil_age)
    if fossil_limit and eligible:
        sample_seed_payload = f"evopoker-panel-sample-v1:{run_seed}:{generation}".encode()
        sample_seed = int.from_bytes(hashlib.sha256(sample_seed_payload).digest()[:8], "big")
        sample_rng = random.Random(sample_seed)
        selected = sample_rng.sample(eligible, min(fossil_limit, len(eligible)))
        panel.extend(
            {key: value for key, value in item.items() if not key.startswith("source_") and key != "genome_hash"}
            for item in selected
        )

    refreshed = {
        "format_version": TRAINING_PANEL_FORMAT_VERSION,
        "version": TRAINING_PANEL_FORMAT_VERSION,
        "last_refresh_generation": generation,
        "seats": panel,
        "baseline_count": len(baseline_names),
        "founder_count": sum(1 for seat in panel if seat["id"].startswith("training-founder-")),
        "fossil_count": sum(1 for seat in panel if seat["id"].startswith("training-fossil-")),
        "unavailable_baseline_names": unavailable_baseline_names,
    }
    refreshed["panel_id"] = _training_panel_id(panel)
    refreshed["rotation_orders"] = _training_panel_rotation_orders(panel, run_seed, generation)
    checkpoint_state["training_panel"] = refreshed
    return refreshed


def _paired_noise_sd_by_deme(
    blocks_by_deme: list[list[tuple[str, int, float, int]]], floor: float,
) -> list[float]:
    estimates = []
    for rows in blocks_by_deme:
        if not rows:
            estimates.append(floor)
            continue
        person_totals: dict[str, tuple[float, int]] = {}
        rotation_totals: dict[int, tuple[float, int]] = {}
        total_bb = 0.0
        total_hands = 0
        for person, rotation, bb, hands in rows:
            person_bb, person_hands = person_totals.get(person, (0.0, 0))
            person_totals[person] = person_bb + bb, person_hands + hands
            rotation_bb, rotation_hands = rotation_totals.get(rotation, (0.0, 0))
            rotation_totals[rotation] = rotation_bb + bb, rotation_hands + hands
            total_bb += bb
            total_hands += hands
        person_means = {
            person: 100.0 * bb / hands for person, (bb, hands) in person_totals.items() if hands > 0
        }
        rotation_means = {
            rotation: 100.0 * bb / hands for rotation, (bb, hands) in rotation_totals.items() if hands > 0
        }
        overall_mean = 100.0 * total_bb / total_hands if total_hands else 0.0
        residual_sum = 0.0
        for person, rotation, bb, hands in rows:
            if hands <= 0:
                continue
            rate = 100.0 * bb / hands
            residual = rate - person_means[person] - rotation_means[rotation] + overall_mean
            residual_sum += residual ** 2 * hands / 200.0
        degrees_of_freedom = max(
            1, len(rows) - len(person_means) - len(rotation_means) + 1,
        )
        estimates.append(max(floor, math.sqrt(max(0.0, residual_sum / degrees_of_freedom))))
    return estimates


def _mean_sd(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return mean, math.sqrt(max(0.0, variance))


def _align_ranking_provenance(
    provenance: list[dict[str, Any]], hands_history: list[int],
) -> list[dict[str, Any]]:
    """Pad missing historical metadata at the front before new scores append."""
    if not hands_history:
        return []
    provenance = provenance[-len(hands_history):]
    missing = len(hands_history) - len(provenance)
    placeholders = [
        {
            "generation": None, "hands": int(hands), "panel_id": None,
            "code_version": "unknown", "policy_code_version": None,
            "provenance_recovered": False,
        }
        for hands in hands_history[:missing]
    ]
    return placeholders + provenance


def play_season(
    demes: list[list[Individual]], climate_values: dict[str, Any], ecology: dict[str, Any],
    rng: random.Random, play_table: Callable[..., Any] | None = None, workers: int = 1,
    *, generation: int = 0, founder_pool: list[Individual] | None = None,
    fossils_path: Path | None = None, run_seed: int = 0,
    checkpoint_state: dict[str, Any] | None = None,
    fossil_min_hands: int = 600,
    biology: dict[str, Any] | None = None,
) -> dict[str, Any]:
    table_size = int(climate_values["table_size"])
    base_names, unavailable_baseline_names = _registered_baseline_names(ecology)
    adult_demes = [[individual for individual in deme if individual.age >= 1] for deme in demes]
    tables_per_individual = max(1, int(ecology.get("tables_per_individual_per_season", 3)))
    base_hands_per_table = max(0, int(ecology.get("hands_per_table", 100)))
    paired_enabled = checkpoint_state is not None and bool(ecology.get("selection_enabled", True))
    panel_state = None
    panel_seats: list[dict[str, Any]] = []
    if paired_enabled:
        panel_state = _refresh_training_panel(
            checkpoint_state, ecology, generation, founder_pool, fossils_path, run_seed,
        )
        panel_seats = list(panel_state.get("seats", []))
    duplicate_share = max(0.0, min(1.0, float(ecology.get("duplicate_hand_fraction", 0.5)))) if paired_enabled else 0.0
    normal_hands = int(round(base_hands_per_table * (1.0 - duplicate_share)))
    if base_hands_per_table > 0 and duplicate_share < 1.0:
        normal_hands = max(1, normal_hands)
    groups: list[tuple[int | None, list[Individual | dict[str, Any]]]] = []
    if normal_hands > 0:
        for _ in range(tables_per_individual):
            groups.extend(_make_table_groups(
                adult_demes, table_size, rng,
                float(ecology.get("cross_deme_visitor_rate", 0.04)),
                float(ecology.get("baseline_table_fraction", 0.0)), base_names,
            ))
    for individual in (x for deme in demes for x in deme):
        individual.energy = 0.0
    calls = []
    participants = []
    table_homes: list[int | None] = []
    hands_played: dict[str, int] = {}
    exposure_net = {"home_deme": 0.0, "visitor": 0.0, "cross_deme_table": 0.0}
    exposure_hands = {key: 0 for key in exposure_net}
    exposure_participation = {key: 0 for key in exposure_net}
    exposure_individuals: dict[str, set[str]] = {key: set() for key in exposure_net}
    home_table_net_by_deme = [0.0 for _ in demes]
    visitor_net_by_home_deme = [0.0 for _ in demes]
    visitor_net_by_host_deme = [0.0 for _ in demes]
    net_by_home_deme = [0.0 for _ in demes]
    baseline_net_bb = 0.0
    baseline_seats = 0
    baseline_hands = 0
    table_call = None
    climate: Any = None
    if groups:
        if play_table is None:
            from .arena import Climate, play_table as actual_play_table  # lazy by contract
            table_call = actual_play_table
            climate: Any = Climate(**climate_values)
        else:
            table_call = play_table
            climate = _Climate(**climate_values)
        for table_home, group in groups:
            seats: list[dict[str, Any]] = []
            living: list[Individual | None] = []
            for item in group:
                if isinstance(item, Individual):
                    seats.append(_seat_spec(item))
                    living.append(item)
                else:
                    seats.append(item)
                    living.append(None)
            if len(seats) < 2:
                continue
            calls.append((table_call, seats, normal_hands, climate, rng.getrandbits(64)))
            participants.append(living)
            table_homes.append(table_home)
    if calls:
        if workers > 1 and len(calls) > 1:
            executor = _shared_executor(workers)
            chunk = max(1, len(calls) // (workers * 4))
            results = list(executor.map(_run_table_call, calls, chunksize=chunk))
        else:
            results = [_run_table_call(call) for call in calls]
        for call, living, table_home, result in zip(calls, participants, table_homes, results):
            net = result.net_bb if hasattr(result, "net_bb") else result["net_bb"]
            if len(net) != len(living):
                raise ValueError(f"play_table returned {len(net)} net_bb values for {len(living)} seats")
            for seat, individual, energy in zip(call[1], living, net):
                if individual is not None:
                    individual.energy += float(energy)
                    hands_played[individual.id] = hands_played.get(individual.id, 0) + normal_hands
                    home_deme = int(individual.deme)
                    if table_home is None:
                        exposure = "cross_deme_table"
                    elif home_deme == table_home:
                        exposure = "home_deme"
                        home_table_net_by_deme[home_deme] += float(energy)
                    else:
                        exposure = "visitor"
                        visitor_net_by_home_deme[home_deme] += float(energy)
                        visitor_net_by_host_deme[int(table_home)] += float(energy)
                    exposure_net[exposure] += float(energy)
                    exposure_hands[exposure] += normal_hands
                    exposure_participation[exposure] += 1
                    exposure_individuals[exposure].add(individual.id)
                    net_by_home_deme[home_deme] += float(energy)
                elif seat.get("kind") == "baseline":
                    baseline_net_bb += float(energy)
                    baseline_seats += 1
                    baseline_hands += normal_hands

    duplicate_calls: list[tuple[tuple[Any, list[dict[str, Any]], int, Any, int], Individual, int, int, int]] = []
    duplicate_blocks_by_deme: list[list[tuple[str, int, float, int]]] = [[] for _ in demes]
    duplicate_net_by_individual: dict[str, float] = {}
    duplicate_hands_by_individual: dict[str, int] = {}
    panel_seat_ids_by_deme: list[set[str]] = [set() for _ in demes]
    if (
        paired_enabled and duplicate_share > 0.0 and panel_seats
        and table_size >= 2 and base_hands_per_table > 0
    ):
        if table_call is None:
            if play_table is None:
                from .arena import Climate, play_table as actual_play_table
                table_call = actual_play_table
                climate = Climate(**climate_values)
            else:
                table_call = play_table
                climate = _Climate(**climate_values)
        required_opponents = table_size - 1
        duplicate_hands_total = max(
            table_size,
            int(round(base_hands_per_table * tables_per_individual * duplicate_share)),
        )
        hands_by_rotation = [
            duplicate_hands_total // table_size + int(rotation < duplicate_hands_total % table_size)
            for rotation in range(table_size)
        ]
        for deme_index, adults in enumerate(adult_demes):
            opponent_lineups = _panel_lineups(panel_state, table_size, generation, deme_index, run_seed)
            for candidate in adults:
                for rotation, rotation_hands in enumerate(hands_by_rotation):
                    opponents = []
                    for index, panel_seat in enumerate(opponent_lineups[rotation]):
                        opponent = dict(panel_seat)
                        panel_seat_id = str(opponent.get("id", "panel"))
                        panel_seat_ids_by_deme[deme_index].add(panel_seat_id)
                        opponent["panel_seat_id"] = panel_seat_id
                        opponent["id"] = f"{opponent.get('id', 'panel')}-d{deme_index}-r{rotation}-o{index}"
                        opponents.append(opponent)
                    if len(opponents) != required_opponents:
                        raise ValueError(
                            f"training panel produced {len(opponents)} opponents for a {table_size}-max table"
                        )
                    candidate_seat = _seat_spec(candidate)
                    candidate_seat["paired_source_id"] = candidate.id
                    candidate_seat["id"] = f"training-candidate-d{deme_index}-r{rotation}"
                    seats = opponents[:rotation] + [candidate_seat] + opponents[rotation:]
                    call = (
                        table_call, seats, rotation_hands, climate,
                        _paired_seed(run_seed, generation, deme_index, rotation),
                    )
                    duplicate_calls.append((call, candidate, deme_index, rotation, rotation_hands))

    if duplicate_calls:
        duplicate_table_calls = [item[0] for item in duplicate_calls]
        if workers > 1 and len(duplicate_table_calls) > 1:
            executor = _shared_executor(workers)
            chunk = max(1, len(duplicate_table_calls) // (workers * 4))
            duplicate_results = list(executor.map(_run_table_call, duplicate_table_calls, chunksize=chunk))
        else:
            duplicate_results = [_run_table_call(call) for call in duplicate_table_calls]
        for (_, candidate, deme_index, rotation, hands), result in zip(duplicate_calls, duplicate_results):
            net = result.net_bb if hasattr(result, "net_bb") else result["net_bb"]
            if len(net) != table_size:
                raise ValueError(f"play_table returned {len(net)} net_bb values for {table_size} duplicate seats")
            bb = float(net[rotation])
            duplicate_net_by_individual[candidate.id] = duplicate_net_by_individual.get(candidate.id, 0.0) + bb
            duplicate_hands_by_individual[candidate.id] = duplicate_hands_by_individual.get(candidate.id, 0) + hands
            duplicate_blocks_by_deme[deme_index].append((candidate.id, rotation, bb, hands))

    absolute_duplicate_score_by_individual: dict[str, float] = {}
    centered_duplicate_score_by_individual: dict[str, float] = {}
    absolute_duplicate_mean_by_deme: list[float | None] = []
    for adults in adult_demes:
        scores = {
            individual.id: 100.0 * duplicate_net_by_individual[individual.id]
            / duplicate_hands_by_individual[individual.id]
            for individual in adults
            if duplicate_hands_by_individual.get(individual.id, 0) > 0
        }
        absolute_duplicate_score_by_individual.update(scores)
        absolute_mean = sum(scores.values()) / len(scores) if scores else None
        absolute_duplicate_mean_by_deme.append(absolute_mean)
        if absolute_mean is not None:
            centered_duplicate_score_by_individual.update({
                identifier: score - absolute_mean for identifier, score in scores.items()
            })

    history_limit = max(1, int(ecology.get("history_seasons", 10)))
    for individual in (x for deme in demes for x in deme):
        normal_hands = hands_played.get(individual.id, 0)
        duplicate_hands = duplicate_hands_by_individual.get(individual.id, 0)
        total_hands = normal_hands + duplicate_hands
        if total_hands > 0:
            within_energy_history = list(getattr(individual, "within_deme_energy_history", individual.energy_history))
            within_hands_history = list(getattr(individual, "within_deme_hands_history", individual.hands_history))
            within_ranking_history = _align_ranking_provenance(
                list(getattr(individual, "within_deme_ranking_history", [])),
                [int(value) for value in within_hands_history],
            )
            if normal_hands > 0:
                within_energy_history.append(individual.energy)
                within_hands_history.append(normal_hands)
                within_ranking_history.append({
                    "generation": int(generation), "hands": normal_hands,
                    "panel_id": None, "code_version": CODE_VERSION,
                    "policy_code_version": _policy_code_version(),
                })
            total_energy = individual.energy + duplicate_net_by_individual.get(individual.id, 0.0)
            individual.energy_history.append(total_energy)
            individual.hands_history.append(total_hands)
            del individual.energy_history[:-history_limit]
            del individual.hands_history[:-history_limit]
            setattr(individual, "within_deme_energy_history", within_energy_history[-history_limit:])
            setattr(individual, "within_deme_hands_history", within_hands_history[-history_limit:])
            setattr(individual, "within_deme_ranking_history", within_ranking_history[-history_limit:])

    duplicate_noise_floor = max(0.0, float(ecology.get("duplicate_noise_floor_sd_per_200_hands", 5.0)))
    duplicate_noise_by_deme = _paired_noise_sd_by_deme(duplicate_blocks_by_deme, duplicate_noise_floor)
    for deme_index, adults in enumerate(adult_demes):
        noise_sd = duplicate_noise_by_deme[deme_index]
        for individual in adults:
            hands = duplicate_hands_by_individual.get(individual.id, 0)
            if hands <= 0:
                continue
            absolute_score = absolute_duplicate_score_by_individual[individual.id]
            centered_score = centered_duplicate_score_by_individual[individual.id]
            score_history = list(getattr(individual, "duplicate_score_history", []))
            absolute_history = list(getattr(individual, "duplicate_panel_score_history", []))
            hands_history = list(getattr(individual, "duplicate_hands_history", []))
            noise_history = list(getattr(individual, "duplicate_noise_history", []))
            ranking_history = _align_ranking_provenance(
                list(getattr(individual, "duplicate_ranking_history", [])),
                [int(value) for value in hands_history],
            )
            score_history.append(centered_score)
            absolute_history.append(absolute_score)
            hands_history.append(hands)
            noise_history.append(noise_sd)
            ranking_history.append({
                "generation": int(generation), "hands": hands,
                "panel_id": panel_state.get("panel_id") if panel_state else None,
                "code_version": CODE_VERSION,
                "policy_code_version": _policy_code_version(),
            })
            setattr(individual, "duplicate_score_history", score_history[-history_limit:])
            setattr(individual, "duplicate_panel_score_history", absolute_history[-history_limit:])
            setattr(individual, "duplicate_hands_history", hands_history[-history_limit:])
            setattr(individual, "duplicate_noise_history", noise_history[-history_limit:])
            setattr(individual, "duplicate_ranking_history", ranking_history[-history_limit:])

    def bb_per_100(bb: float, hands: int) -> float | None:
        return 100.0 * bb / hands if hands else None

    fitness_configuration = _effective_fitness_settings(ecology, duplicate_share, biology)
    nominal_duplicate_share = min(1.0, max(0.0, float(ecology.get("duplicate_hand_fraction", 0.5))))
    fitness_configuration["duplicate_panel_fossil_min_hands"] = max(
        0, int(ecology.get(
            "duplicate_panel_fossil_min_hands",
            _default_duplicate_fossil_min_hands(
                fossil_min_hands, nominal_duplicate_share,
                isinstance(ecology.get("baseline_zoo"), list)
                and tuple(ecology["baseline_zoo"]) in (LEGACY_DEFAULT_BASELINE_ZOO, SHIPPED_DEFAULT_BASELINE_ZOO),
            ),
        )),
    )
    accounting = {
        "baseline_bots": {
            "net_bb": baseline_net_bb, "seats": baseline_seats,
            "hands": baseline_hands,
            "bb_per_100": bb_per_100(baseline_net_bb, baseline_hands),
        },
        "by_exposure": {
            key: {
                "net_bb": exposure_net[key], "hands": exposure_hands[key],
                "bb_per_100": bb_per_100(exposure_net[key], exposure_hands[key]),
                "participation": exposure_participation[key],
                "unique_individuals": len(exposure_individuals[key]),
            }
            for key in exposure_net
        },
        "net_bb_by_home_deme": net_by_home_deme,
        "home_table_net_bb_by_deme": home_table_net_by_deme,
        "visitor_net_bb_by_home_deme": visitor_net_by_home_deme,
        "visitor_net_bb_by_host_deme": visitor_net_by_host_deme,
        "fitness_configuration": {
            **fitness_configuration,
            "duplicate_noise_sd_per_200_hands": duplicate_noise_by_deme,
            "duplicate_panel_refresh_generations": int(ecology.get("duplicate_panel_refresh_generations", 25)),
            "duplicate_panel_fossil_min_age": int(ecology.get("duplicate_panel_fossil_min_age", 25)),
            "panel_size": len(panel_seats),
            "panel_last_refresh_generation": panel_state.get("last_refresh_generation") if panel_state else None,
            "panel_id": panel_state.get("panel_id") if panel_state else None,
        },
        "duplicate_panel": {
            "baseline_count": int(panel_state.get("baseline_count", 0)) if panel_state else 0,
            "unavailable_baseline_names": unavailable_baseline_names,
            "founder_count": int(panel_state.get("founder_count", 0)) if panel_state else 0,
            "fossil_count": int(panel_state.get("fossil_count", 0)) if panel_state else 0,
            "panel_id": panel_state.get("panel_id") if panel_state else None,
            "played_panel_ids_by_deme": [sorted(identifiers) for identifiers in panel_seat_ids_by_deme],
            "played_panel_ids": sorted(set().union(*panel_seat_ids_by_deme)) if panel_seat_ids_by_deme else [],
            "absolute_mean_bb_per_100_by_deme": absolute_duplicate_mean_by_deme,
            "hands_by_individual": duplicate_hands_by_individual,
        },
    }

    if not ecology.get("selection_enabled", True):
        for individual in (x for deme in demes for x in deme):
            individual.fitness = 1.0
        accounting["fitness_components"] = []
        accounting["duplicate_score_sd_bb_per_100"] = None
        return accounting

    strength = float(ecology.get("selection_strength", 0.7))
    scale = max(1e-9, float(ecology.get("fitness_transform_scale_bb_per_100", 50.0)))
    within_weight = max(0.0, float(ecology.get("within_deme_fitness_weight", 0.15)))
    duplicate_weight = max(0.0, float(ecology.get("duplicate_fitness_weight", 0.85)))
    fitness_components = []
    all_duplicate_scores = []
    for deme_index, deme in enumerate(demes):
        ecology_scores = []
        duplicate_scores = []
        weighted_ecology_contributions = []
        weighted_duplicate_contributions = []
        combined_scores = []
        fitness_values = []
        for individual in deme:
            ecology_score, duplicate_score, active_weights, has_ecology, has_duplicate, combined_score = (
                _individual_fitness_score_components(individual, ecology)
            )
            weight_total = sum(active_weights)
            if weight_total <= 0.0:
                individual.fitness = 1.0
                weighted_ecology_contributions.append(0.0)
                weighted_duplicate_contributions.append(0.0)
                continue
            weighted_ecology_contributions.append(active_weights[0] * ecology_score / weight_total)
            weighted_duplicate_contributions.append(active_weights[1] * duplicate_score / weight_total)
            individual.fitness = energy_fitness(combined_score, 100, strength, scale)
            if has_ecology:
                ecology_scores.append(ecology_score)
            if has_duplicate:
                duplicate_scores.append(duplicate_score)
                all_duplicate_scores.append(duplicate_score)
            combined_scores.append(combined_score)
            fitness_values.append(individual.fitness)
        ecology_mean, ecology_sd = _mean_sd(ecology_scores)
        duplicate_mean, duplicate_sd = _mean_sd(duplicate_scores)
        _, weighted_ecology_sd = _mean_sd(weighted_ecology_contributions)
        _, weighted_duplicate_sd = _mean_sd(weighted_duplicate_contributions)
        combined_mean, combined_sd = _mean_sd(combined_scores)
        fitness_mean, _ = _mean_sd(fitness_values)
        fitness_components.append({
            "deme": deme_index,
            "individuals": len(combined_scores),
            "within_deme": {
                "weight": within_weight,
                "mean_shrunk_bb_per_100": ecology_mean if ecology_scores else None,
                "sd_shrunk_bb_per_100": ecology_sd if ecology_scores else None,
                "weighted_marginal_sd_bb_per_100": weighted_ecology_sd if ecology_scores else None,
            },
            "duplicate": {
                "weight": duplicate_weight,
                "mean_shrunk_bb_per_100": duplicate_mean if duplicate_scores else None,
                "sd_shrunk_bb_per_100": duplicate_sd if duplicate_scores else None,
                "weighted_marginal_sd_bb_per_100": weighted_duplicate_sd if duplicate_scores else None,
                "noise_sd_per_200_hands": duplicate_noise_by_deme[deme_index],
                "panel_absolute_mean_bb_per_100": absolute_duplicate_mean_by_deme[deme_index],
            },
            "combined": {
                "mean_bb_per_100": combined_mean if combined_scores else None,
                "sd_bb_per_100": combined_sd if combined_scores else None,
                "mean_fitness": fitness_mean if fitness_values else None,
            },
        })
    accounting["fitness_components"] = fitness_components
    accounting["duplicate_panel_absolute_mean_bb_per_100_by_deme"] = absolute_duplicate_mean_by_deme
    _, duplicate_score_sd = _mean_sd(all_duplicate_scores)
    accounting["duplicate_score_sd_bb_per_100"] = duplicate_score_sd if all_duplicate_scores else None
    accounting["fitness_transform_saturation_bb_per_100"] = 3.0 * scale / max(1e-9, strength)
    return accounting


def _duplicate_fossil_score(individual: Individual, ecology: dict[str, Any]) -> float | None:
    """Return the shrunk multi-season mean of centered panel differences."""
    score_history = list(getattr(individual, "duplicate_score_history", []))
    hands_history = list(getattr(individual, "duplicate_hands_history", []))
    if not score_history or not hands_history:
        return None
    return shrunk_paired_bb_per_100(
        score_history, hands_history,
        list(getattr(individual, "duplicate_noise_history", [])),
        max(0.0, float(ecology.get("duplicate_selection_prior_variance", 1000.0))),
        max(0.0, float(ecology.get("duplicate_selection_noise_fallback_sd_per_200_hands", 65.0))),
    )


def _individual_combined_score(individual: Individual, ecology: dict[str, Any]) -> float:
    return _individual_fitness_score_components(individual, ecology)[-1]


def _individual_fitness_score_components(
    individual: Individual, ecology: dict[str, Any],
) -> tuple[float, float, tuple[float, float], bool, bool, float]:
    """Compute the active score components and normalized score used by fitness."""
    if not ecology.get("selection_enabled", True):
        return 0.0, 0.0, (0.0, 0.0), False, False, 0.0
    within_energy_history = list(getattr(individual, "within_deme_energy_history", individual.energy_history))
    within_hands_history = list(getattr(individual, "within_deme_hands_history", individual.hands_history))
    has_ecology = bool(within_energy_history and within_hands_history)
    duplicate_score = _duplicate_fossil_score(individual, ecology)
    has_duplicate = duplicate_score is not None
    ecology_score = shrunk_bb_per_100(
        within_energy_history, within_hands_history,
        max(0.0, float(ecology.get("selection_prior_variance", 400.0))),
        max(0.0, float(ecology.get("selection_noise_sd_per_200_hands", 65.0))),
    ) if has_ecology else 0.0
    if duplicate_score is None:
        duplicate_score = 0.0
    within_weight = max(0.0, float(ecology.get("within_deme_fitness_weight", 0.15)))
    duplicate_weight = max(0.0, float(ecology.get("duplicate_fitness_weight", 0.85)))
    active_weights = (
        within_weight if has_ecology else 0.0,
        duplicate_weight if has_duplicate else 0.0,
    )
    weight_total = sum(active_weights)
    if weight_total <= 0.0:
        return ecology_score, duplicate_score, active_weights, has_ecology, has_duplicate, 0.0
    combined_score = (
        active_weights[0] * ecology_score + active_weights[1] * duplicate_score
    ) / weight_total
    return ecology_score, duplicate_score, active_weights, has_ecology, has_duplicate, combined_score


def _fossil_score(individual: Individual, ecology: dict[str, Any]) -> float:
    duplicate_score = _duplicate_fossil_score(individual, ecology)
    if duplicate_score is not None:
        return duplicate_score
    within_energy_history = list(getattr(individual, "within_deme_energy_history", individual.energy_history))
    within_hands_history = list(getattr(individual, "within_deme_hands_history", individual.hands_history))
    return shrunk_bb_per_100(
        within_energy_history, within_hands_history,
        float(ecology.get("selection_prior_variance", 400.0)),
        float(ecology.get("selection_noise_sd_per_200_hands", 65.0)),
    )


def _fossil_ranking_provenance(
    individual: Individual, ecology: dict[str, Any],
) -> dict[str, Any]:
    """Describe the exact season observations used by this fossil score."""
    duplicate_source = _duplicate_fossil_score(individual, ecology) is not None
    if duplicate_source:
        source = "centered_duplicate"
        scores = list(getattr(individual, "duplicate_score_history", []))
        hands = list(getattr(individual, "duplicate_hands_history", []))
        history = list(getattr(individual, "duplicate_ranking_history", []))
    else:
        source = "within_deme"
        scores = list(getattr(individual, "within_deme_energy_history", individual.energy_history))
        hands = list(getattr(individual, "within_deme_hands_history", individual.hands_history))
        history = list(getattr(individual, "within_deme_ranking_history", []))

    observations = []
    for index, (_, raw_hands) in enumerate(zip(scores, hands)):
        observation_hands = max(0, int(raw_hands))
        if observation_hands <= 0:
            continue
        metadata = dict(history[index]) if index < len(history) and isinstance(history[index], dict) else {}
        observations.append({
            "generation": metadata.get("generation"),
            "hands": observation_hands,
            "panel_id": metadata.get("panel_id"),
            "code_version": metadata.get("code_version", "unknown"),
            "policy_code_version": metadata.get("policy_code_version"),
            **({"provenance_recovered": False} if metadata.get("provenance_recovered") is False else {}),
        })
    panel_ids = list(dict.fromkeys(
        item["panel_id"] for item in observations if isinstance(item.get("panel_id"), str)
    ))
    code_versions = list(dict.fromkeys(
        str(item["code_version"]) for item in observations if item.get("code_version")
    ))
    policy_versions = list(dict.fromkeys(
        str(item["policy_code_version"]) for item in observations if item.get("policy_code_version")
    ))
    return {
        "source": source,
        "hands": sum(item["hands"] for item in observations),
        "seasons": len(observations),
        "panel_ids": panel_ids,
        "code_versions": code_versions,
        "policy_code_versions": policy_versions,
        "observations": observations,
    }


def _selection_parent_snapshot(
    demes: list[list[Individual]], ecology: dict[str, Any],
    biology: dict[str, Any] | None = None, mutagen_multiplier: float = 1.0,
) -> list[dict[str, Any]]:
    """Capture selection traits before reproduction mutates survivor ages."""
    base_mutation_rate = max(0.0, float((biology or {}).get("base_mutation_rate", 0.0008)))
    snapshot = []
    for individual in sorted(
        (item for deme in demes for item in deme if item.age >= 1),
        key=lambda item: item.id,
    ):
        traits = individual.phenotype()
        snapshot.append({
            "individual": individual.id,
            "age": float(individual.age),
            "deme": individual.deme,
            "species": individual.species,
            "poker_score": _individual_combined_score(individual, ecology),
            "fecundity": traits["lh_fecundity"],
            "selfing": traits["lh_selfing"],
            "load_homozygous_loci": float(load_homozygous_locus_count(individual.genome)),
            "load_heterozygous_loci": float(load_heterozygous_locus_count(individual.genome)),
            "expressed_mutation_rate": (
                base_mutation_rate * mutation_multiplier(individual.genome)
                * max(0.0, float(mutagen_multiplier))
            ),
        })
    return snapshot


def _reproduction_metrics(
    parent_snapshot: list[dict[str, Any]], children: list[Individual],
    reproductive_diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize gamete contributions, marginal differentials and joint gradients."""
    parent_counts: Counter[str] = Counter()
    parentage_demes = {item["individual"]: item["deme"] for item in parent_snapshot}
    parentage_species = {item["individual"]: item["species"] for item in parent_snapshot}
    selfed = 0
    cross_deme = 0
    cross_species = 0
    for child in children:
        first, second = child.parents
        if first:
            parent_counts[first] += 1
        if second:
            parent_counts[second] += 1
        if first and second and first == second:
            selfed += 1
        if first in parentage_demes and second in parentage_demes and parentage_demes[first] != parentage_demes[second]:
            cross_deme += 1
        if first in parentage_species and second in parentage_species and parentage_species[first] != parentage_species[second]:
            cross_species += 1

    score_by_id = {item["individual"]: item["poker_score"] for item in parent_snapshot}
    fecundity_by_id = {item["individual"]: item["fecundity"] for item in parent_snapshot}
    selfing_by_id = {item["individual"]: item["selfing"] for item in parent_snapshot}
    age_by_id = {item["individual"]: item["age"] for item in parent_snapshot}
    has_load_predictor = any("load_homozygous_loci" in item for item in parent_snapshot)
    has_heterozygous_load_predictor = any("load_heterozygous_loci" in item for item in parent_snapshot)
    has_mutation_predictor = any("expressed_mutation_rate" in item for item in parent_snapshot)
    load_by_id = {
        item["individual"]: float(item.get("load_homozygous_loci", 0.0))
        for item in parent_snapshot
    } if has_load_predictor else {}
    heterozygous_load_by_id = {
        item["individual"]: float(item.get("load_heterozygous_loci", 0.0))
        for item in parent_snapshot
    } if has_heterozygous_load_predictor else {}
    mutation_rate_by_id = {
        item["individual"]: float(item.get("expressed_mutation_rate", 0.0))
        for item in parent_snapshot
    } if has_mutation_predictor else {}

    def covariance(values: dict[str, float]) -> float:
        if not parent_snapshot:
            return 0.0
        offspring_mean = sum(parent_counts[item["individual"]] for item in parent_snapshot) / len(parent_snapshot)
        value_mean = sum(values[item["individual"]] for item in parent_snapshot) / len(parent_snapshot)
        return sum(
            (parent_counts[item["individual"]] - offspring_mean) * (values[item["individual"]] - value_mean)
            for item in parent_snapshot
        ) / len(parent_snapshot)

    counts_by_parent = [
        {"individual": item["individual"], "offspring_count": parent_counts[item["individual"]]}
        for item in parent_snapshot
    ]
    count_distribution = Counter(parent_counts[item["individual"]] for item in parent_snapshot)

    traits = {
        "poker_score": score_by_id,
        "fecundity": fecundity_by_id,
        "selfing": selfing_by_id,
        "age": age_by_id,
    }
    if has_load_predictor:
        traits["load_homozygous_loci"] = load_by_id
    if has_heterozygous_load_predictor:
        traits["load_heterozygous_loci"] = heterozygous_load_by_id
    if has_mutation_predictor:
        traits["expressed_mutation_rate"] = mutation_rate_by_id
    differential_numerators = {name: 0.0 for name in traits}
    differential_denominators = {name: 0.0 for name in traits}
    gradient_demes = 0
    trait_names = list(traits)
    gradient_gram = [[0.0 for _ in trait_names] for _ in trait_names]
    gradient_response = [0.0 for _ in trait_names]
    snapshots_by_deme: dict[int, list[dict[str, Any]]] = {}
    for item in parent_snapshot:
        snapshots_by_deme.setdefault(int(item["deme"]), []).append(item)
    for items in snapshots_by_deme.values():
        total_gametes = sum(parent_counts[item["individual"]] for item in items)
        if not items or total_gametes <= 0:
            continue
        mean_gametes = total_gametes / len(items)
        relative_gametes = [parent_counts[item["individual"]] / mean_gametes for item in items]
        gradient_demes += 1
        z_by_name: dict[str, list[float]] = {}
        for name, values in traits.items():
            trait_values = [values[item["individual"]] for item in items]
            trait_mean = sum(trait_values) / len(trait_values)
            trait_variance = sum((value - trait_mean) ** 2 for value in trait_values) / len(trait_values)
            if trait_variance <= 1e-15:
                z_by_name[name] = [0.0 for _ in items]
                continue
            trait_sd = math.sqrt(trait_variance)
            z_values = [(value - trait_mean) / trait_sd for value in trait_values]
            z_by_name[name] = z_values
            differential_numerators[name] += sum(
                z_value * (relative - 1.0)
                for z_value, relative in zip(z_values, relative_gametes)
            )
            differential_denominators[name] += sum(value * value for value in z_values)

        z_rows = [
            [z_by_name[name][row] for name in trait_names]
            for row in range(len(items))
        ]
        for z_row, relative in zip(z_rows, relative_gametes):
            response = relative - 1.0
            for left in range(len(trait_names)):
                gradient_response[left] += z_row[left] * response
                for right in range(len(trait_names)):
                    gradient_gram[left][right] += z_row[left] * z_row[right]

    standardized_differentials = {
        name: differential_numerators[name] / differential_denominators[name]
        if differential_denominators[name] > 0 else 0.0
        for name in traits
    }
    active_traits = [
        index for index, name in enumerate(trait_names)
        if differential_denominators[name] > 0
    ]
    if active_traits:
        active_gram = [[gradient_gram[i][j] for j in active_traits] for i in active_traits]
        active_response = [gradient_response[i] for i in active_traits]
        active_coefficients, rank = _solve_linear_system(active_gram, active_response)
    else:
        active_gram = []
        active_coefficients, rank = [], 0
    rank_deficient = bool(active_traits and rank < len(active_traits))
    gradient_condition_number_design = _symmetric_matrix_condition_number(active_gram)
    gradient_unstable = rank_deficient or (
        gradient_condition_number_design is not None
        and gradient_condition_number_design > GRADIENT_UNSTABLE_DESIGN_CONDITION_THRESHOLD
    )
    identifiable_local_indices = set()
    for local_index in range(len(active_traits)):
        reduced = [
            [value for column, value in enumerate(row) if column != local_index]
            for row_index, row in enumerate(active_gram)
            if row_index != local_index
        ]
        _, reduced_rank = _solve_linear_system(reduced, [0.0] * len(reduced))
        if rank == reduced_rank + 1:
            identifiable_local_indices.add(local_index)
    standardized_gradients: dict[str, float | None] = {name: None for name in traits}
    for local_index, (trait_index, coefficient) in enumerate(zip(active_traits, active_coefficients)):
        if local_index in identifiable_local_indices:
            standardized_gradients[trait_names[trait_index]] = coefficient
    unidentifiable_predictors = [
        name for name in trait_names if standardized_gradients[name] is None
    ]
    selection_differentials = {
        "parent_count": len(parent_snapshot),
        "covariance_offspring_count_poker_score": covariance(score_by_id),
        "covariance_offspring_count_fecundity": covariance(fecundity_by_id),
        "covariance_offspring_count_selfing": covariance(selfing_by_id),
        "covariance_offspring_count_age": covariance(age_by_id),
    }
    if has_load_predictor:
        selection_differentials["covariance_offspring_count_load_homozygous_loci"] = covariance(load_by_id)
    if has_heterozygous_load_predictor:
        selection_differentials["covariance_offspring_count_load_heterozygous_loci"] = covariance(heterozygous_load_by_id)
    if has_mutation_predictor:
        selection_differentials["covariance_offspring_count_expressed_mutation_rate"] = covariance(mutation_rate_by_id)
    raw_diagnostics = reproductive_diagnostics or {}
    recombination = raw_diagnostics.get("recombination", {})
    gamete_count = max(0, int(recombination.get("gamete_count", 0)))
    raw_switch_counts = recombination.get("realized_switch_counts_by_chromosome", {})
    mean_switches_by_chromosome = {
        chromosome: (
            int(raw_switch_counts.get(chromosome, 0)) / gamete_count
            if gamete_count else None
        )
        for chromosome in CHROMOSOMES
    }
    switch_means = [value for value in mean_switches_by_chromosome.values() if value is not None]
    result = {
        "offspring_count": len(children),
        "selfed_offspring_count": selfed,
        "selfed_offspring_fraction": selfed / len(children) if children else 0.0,
        "offspring_count_distribution": {str(key): count_distribution[key] for key in sorted(count_distribution)},
        "offspring_counts_by_parent": counts_by_parent,
        "selection_differentials": selection_differentials,
        "standardized_selection_differentials": {
            **standardized_differentials,
            "pooled_deme_count": gradient_demes,
            "response": "marginal relative gamete contributions within parental deme",
        },
        "standardized_selection_gradients": {
            **standardized_gradients,
            "pooled_deme_count": gradient_demes,
            "response": (
                "joint relative gamete contributions within parental deme; unidentifiable coefficients are null"
                if unidentifiable_predictors
                else "joint relative gamete contributions within parental deme"
            ),
        },
        "standardized_selection_gradient_diagnostics": {
            "method": "pooled within-deme standardized multiple regression",
            "active_predictor_count": len(active_traits),
            "design_rank": rank,
            "rank_deficient": rank_deficient,
            "gradient_condition_number_design": gradient_condition_number_design,
            "gradient_condition_number_definition": (
                "kappa(X) = sqrt(lambda_max(X'X) / lambda_min(X'X))"
            ),
            "gradient_unstable": gradient_unstable,
            "gradient_unstable_condition_threshold_design": GRADIENT_UNSTABLE_DESIGN_CONDITION_THRESHOLD,
            "unidentifiable_predictors": unidentifiable_predictors,
            "rank_deficient_fallback": "identifiable_coefficients_only" if rank_deficient else None,
        },
        "gradient_condition_number_design": gradient_condition_number_design,
        "gradient_unstable": gradient_unstable,
        "realized_parentage": {
            "cross_deme_offspring_count": cross_deme,
            "cross_deme_offspring_fraction": cross_deme / len(children) if children else 0.0,
            "cross_species_offspring_count": cross_species,
            "cross_species_offspring_fraction": cross_species / len(children) if children else 0.0,
        },
    }
    for key in (
        "outcross_attempts", "outcross_failures", "outcross_mate_rejections",
        "outcross_no_eligible_donor_count", "outcross_no_mate_count",
        "outcross_fallback_selfing_count", "outcross_failed_reproduction_count",
    ):
        result[key] = max(0, int(raw_diagnostics.get(key, 0)))
    result["recombination_diagnostics"] = {
        "gamete_count": gamete_count,
        "mean_realized_homolog_switches_by_chromosome": mean_switches_by_chromosome,
        "mean_realized_homolog_switches_per_gamete_per_chromosome": (
            sum(switch_means) / len(switch_means) if switch_means else None
        ),
    }
    return result


def _solve_linear_system(matrix: list[list[float]], vector: list[float]) -> tuple[list[float], int]:
    """Solve a small dense system with partial pivoting; return rank for diagnostics."""
    size = len(vector)
    if size == 0:
        return [], 0
    augmented = [list(row) + [float(rhs)] for row, rhs in zip(matrix, vector)]
    scale = max((abs(value) for row in matrix for value in row), default=0.0)
    tolerance = max(1e-12, scale * 1e-10)
    pivot_columns: list[int] = []
    pivot_row = 0
    for column in range(size):
        candidate = max(range(pivot_row, size), key=lambda row: abs(augmented[row][column]), default=pivot_row)
        if pivot_row >= size or abs(augmented[candidate][column]) <= tolerance:
            continue
        augmented[pivot_row], augmented[candidate] = augmented[candidate], augmented[pivot_row]
        pivot = augmented[pivot_row][column]
        augmented[pivot_row] = [value / pivot for value in augmented[pivot_row]]
        for row in range(size):
            if row == pivot_row:
                continue
            factor = augmented[row][column]
            if abs(factor) > tolerance:
                augmented[row] = [
                    value - factor * pivot_value
                    for value, pivot_value in zip(augmented[row], augmented[pivot_row])
                ]
        pivot_columns.append(column)
        pivot_row += 1
        if pivot_row >= size:
            break
    solution = [0.0 for _ in range(size)]
    for row, column in enumerate(pivot_columns):
        solution[column] = augmented[row][-1]
    return solution, len(pivot_columns)


def _symmetric_matrix_condition_number(matrix: list[list[float]]) -> float | None:
    """Estimate the design condition number from a symmetric normal matrix.

    The selection-gradient solver has at most seven predictors, so a Jacobi
    eigensolver is inexpensive and avoids a numerical-library dependency.
    """
    size = len(matrix)
    if size == 0:
        return None
    values = [list(map(float, row)) for row in matrix]
    for _ in range(max(1, 50 * size * size)):
        p, q, largest_off_diagonal = 0, 0, 0.0
        for row in range(size):
            for column in range(row + 1, size):
                magnitude = abs(values[row][column])
                if magnitude > largest_off_diagonal:
                    p, q, largest_off_diagonal = row, column, magnitude
        diagonal_scale = max((abs(values[index][index]) for index in range(size)), default=0.0)
        if largest_off_diagonal <= max(1e-15, diagonal_scale * 1e-14):
            break
        off_diagonal = values[p][q]
        tau = (values[q][q] - values[p][p]) / (2.0 * off_diagonal)
        tangent = (
            math.copysign(1.0, tau) / (abs(tau) + math.sqrt(1.0 + tau * tau))
            if tau else 1.0
        )
        cosine = 1.0 / math.sqrt(1.0 + tangent * tangent)
        sine = tangent * cosine
        pp, qq = values[p][p], values[q][q]
        values[p][p] = pp - tangent * off_diagonal
        values[q][q] = qq + tangent * off_diagonal
        values[p][q] = values[q][p] = 0.0
        for index in range(size):
            if index in (p, q):
                continue
            ip, iq = values[index][p], values[index][q]
            values[index][p] = values[p][index] = cosine * ip - sine * iq
            values[index][q] = values[q][index] = sine * ip + cosine * iq
    eigenvalues = [values[index][index] for index in range(size)]
    maximum = max(eigenvalues, default=0.0)
    minimum = min(eigenvalues, default=0.0)
    if maximum <= 0.0:
        return None
    minimum_tolerance = max(1e-15, maximum * 1e-15)
    if minimum <= minimum_tolerance:
        # Report a finite lower bound when roundoff makes the smallest eigenvalue
        # indistinguishable from zero; this must still trip the instability flag.
        return max(1.0, math.sqrt(maximum / minimum_tolerance))
    # Eigenvalues of X'X are squared singular values of the standardized design.
    return math.sqrt(maximum / minimum)


def _append_generation_outputs(
    run_dir: Path, generation: int, demes: list[list[Individual]], metrics: dict[str, Any],
    event_logs: list[dict[str, Any]], lineage_records: list[dict[str, Any]], config: dict[str, Any],
    run_seed: int = 0, run_id: str = "unknown",
) -> None:
    for event in event_logs:
        _json_line(run_dir / "events.jsonl", event)
    _json_line(run_dir / "metrics.jsonl", metrics)
    for record in lineage_records:
        _json_line(run_dir / "lineage.jsonl", record)
    count = int(config.get("fossil_count", 3))
    ecology = config.get("ecology", {})
    minimum_hands = max(0, int(config.get("fossil_min_hands", 600)))
    minimum_duplicate_hands = _duplicate_fossil_min_hands(config)
    eligible: list[tuple[Individual, dict[str, Any]]] = []
    for individual in (x for deme in demes for x in deme):
        if not individual.energy_history:
            continue
        ranking_provenance = _fossil_ranking_provenance(individual, ecology)
        threshold = minimum_duplicate_hands if ranking_provenance["source"] == "centered_duplicate" else minimum_hands
        if ranking_provenance["hands"] >= threshold:
            eligible.append((individual, ranking_provenance))
    champions = sorted(
        eligible, key=lambda pair: _fossil_score(pair[0], ecology), reverse=True,
    )[:max(0, count)]
    for individual, ranking_provenance in champions:
        expressed = individual.phenotype()
        total_hands = sum(individual.hands_history)
        mean_bb_per_100 = 100.0 * sum(individual.energy_history) / max(1, total_hands)
        shrunk_score = _fossil_score(individual, ecology)
        _json_line(run_dir / "fossils.jsonl", {
            "generation": generation, "id": individual.id,
            "run_seed": run_seed, "run_id": run_id,
            "effective_fitness_settings": metrics.get("effective_fitness_settings", _effective_run_settings(config)),
            "policy_code_version": metrics.get("policy_code_version", _policy_code_version()),
            "training_panel_id": metrics.get("training_panel_id"),
            "shrunk_score": shrunk_score, "hands": total_hands,
            "ranking_hands": ranking_provenance["hands"],
            "ranking_seasons": ranking_provenance["seasons"],
            "ranking_panel_ids": ranking_provenance["panel_ids"],
            "ranking_code_versions": ranking_provenance["code_versions"],
            "ranking_policy_code_versions": ranking_provenance["policy_code_versions"],
            "ranking_provenance": ranking_provenance,
            "multi_season_energy": sum(individual.energy_history) / max(1, len(individual.energy_history)),
            "multi_season_energy_stats": {
                "seasons": len(individual.energy_history),
                "mean_net_bb_per_season": sum(individual.energy_history) / max(1, len(individual.energy_history)),
                "mean_bb_per_100": mean_bb_per_100,
                "total_hands": total_hands,
                "energy_history": list(individual.energy_history),
                "hands_history": list(individual.hands_history),
            },
            "energy_history": list(individual.energy_history), "hands_history": list(individual.hands_history),
            "genome": individual.genome,
            "phenotype": {gene: expressed[gene] for gene in STRATEGY_GENES},
            "life_history": {gene: expressed[gene] for gene in LIFE_HISTORY_GENES},
            "neutral": {gene: expressed[gene] for gene in NEUTRAL_GENES},
            "load_noise": individual.load_noise(), "species": individual.species,
            "deme": individual.deme, "founder": individual.founder,
            "ancestry": dict(individual.ancestry),
        })


def _initial_checkpoint(
    run_dir: Path, config: dict[str, Any], population: list[list[Individual]], capacities: list[int],
    rng: random.Random, next_id: int, roots: list[dict[str, Any]], founder_pool: list[Individual], seed: int,
    next_species_label: int = 0, run_id: str | None = None,
) -> dict[str, Any]:
    for record in roots:
        _json_line(run_dir / "lineage.jsonl", record)
    living = [individual for deme in population for individual in deme]
    kinship = initialize_kinship_matrix(living + founder_pool)
    checkpoint = {
        "version": 2, "config": config, "population": population, "capacities": capacities,
        "rng_state": rng.getstate(), "next_id": next_id, "next_generation": 0,
        "previous_neutral_het": None, "baseline_neutral_het": None, "neutral_het_history": [],
        "neutral_het_history_by_deme": [],
        "species_labels": sorted({
            individual.species for deme in population for individual in deme
            if is_allocated_species_id(individual.species)
        }),
        "next_species_label": int(next_species_label),
        "runtime": {"climate_shifts": [], "capacity_changes": [], "mutagen_bursts": [], "migration_cuts": []},
        "founder_pool": founder_pool, "seed": seed, "run_id": run_id or uuid.uuid4().hex,
        "code_version": CODE_VERSION, "individual_schema_version": INDIVIDUAL_SCHEMA_VERSION,
        "kinship_model_version": KINSHIP_MODEL_VERSION, "duplicate_fitness_model_version": 1,
        "kinship": kinship, "legacy_kinship_assumed_unrelated_count": 0,
        "output_offsets": _offsets(run_dir),
    }
    _atomic_checkpoint(run_dir / "checkpoint.pkl", checkpoint)
    return checkpoint


def _save_run_metadata(
    run_dir: Path, config: dict[str, Any], seed: int, run_id: str | None = None,
) -> None:
    payload = {
        "seed": seed, "config": config, "format": 2,
        "effective_fitness_settings": _effective_run_settings(config),
        "policy_code_version": _policy_code_version(),
    }
    if run_id is not None:
        payload["run_id"] = run_id
    _write_json_atomic(run_dir / "run.json", payload)
    for filename in ("metrics.jsonl", "events.jsonl", "lineage.jsonl", "fossils.jsonl"):
        (run_dir / filename).touch(exist_ok=True)


def evolve(
    config: dict[str, Any] | str | Path, out_dir: str | Path, generations: int | None = None,
    workers: int | None = None, seed: int | None = None, play_table: Callable[..., Any] | None = None,
) -> Path:
    if isinstance(config, (str, Path)):
        config_data = json.loads(Path(config).read_text(encoding="utf-8"))
    else:
        config_data = json.loads(json.dumps(config))
    if generations is not None:
        config_data["generations"] = int(generations)
    if workers is not None:
        config_data.setdefault("runtime", {})["workers"] = min(2, max(1, int(workers)))
    if seed is not None:
        config_data["seed"] = int(seed)
    master_seed = int(config_data.get("seed", 20261204))
    run_dir = Path(out_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    with _RunLock(run_dir):
        if (run_dir / "checkpoint.pkl").exists():
            raise FileExistsError(f"Run directory is already initialized: {run_dir}; use resume_run()")
        unexpected = [path.name for path in run_dir.iterdir() if path.name != "run.lock"]
        if unexpected:
            raise FileExistsError(
                f"Run directory contains existing files with unknown provenance: {', '.join(sorted(unexpected))}; "
                "choose an empty directory"
            )
        run_id = uuid.uuid4().hex
        _save_run_metadata(run_dir, config_data, master_seed, run_id)
        rng = random.Random(master_seed)
        species_label_counter = [0]
        population, capacities, next_id, roots, founder_pool = _seed_population(
            config_data, rng, species_label_counter=species_label_counter,
        )
        checkpoint = _initial_checkpoint(
            run_dir, config_data, population, capacities, rng, next_id, roots, founder_pool,
            master_seed, species_label_counter[0], run_id,
        )
        _continue(checkpoint, run_dir, play_table, workers)
    return run_dir


def resume_run(
    run_dir: str | Path, generations: int | None = None, workers: int | None = None,
    play_table: Callable[..., Any] | None = None,
) -> Path:
    directory = Path(run_dir).resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"Cannot resume: run directory does not exist or is not a directory: {directory}")
    with _RunLock(directory):
        metadata_path = directory / "run.json"
        checkpoint_path = directory / "checkpoint.pkl"
        readable_metadata_seed: int | None = None
        readable_metadata_run_id: str | None = None
        try:
            metadata = _load_run_metadata(metadata_path)
        except RuntimeError:
            if not checkpoint_path.is_file():
                raise
            readable_metadata_seed = _recoverable_metadata_seed(metadata_path)
            readable_metadata_run_id = _recoverable_metadata_run_id(metadata_path)
            metadata = None
        if not checkpoint_path.is_file():
            raise RuntimeError(f"Cannot resume {directory}: checkpoint.pkl is missing; existing run outputs were left untouched")
        try:
            with checkpoint_path.open("rb") as stream:
                checkpoint = pickle.load(stream)
        except Exception as exc:
            raise RuntimeError(f"Cannot resume {directory}: checkpoint.pkl cannot be read") from exc
        if metadata is not None:
            metadata = _recover_interrupted_config_migration(checkpoint, metadata)
        _validate_checkpoint(checkpoint, directory, metadata, validate_instance_schema=False)
        if readable_metadata_seed is not None and readable_metadata_seed != checkpoint["seed"]:
            raise RuntimeError(f"Cannot resume {directory}: readable run.json seed conflicts with checkpoint provenance")
        if (
            readable_metadata_run_id is not None
            and checkpoint.get("run_id") is not None
            and readable_metadata_run_id != checkpoint.get("run_id")
        ):
            raise RuntimeError(f"Cannot resume {directory}: readable run.json run_id conflicts with checkpoint provenance")
        fossil_run_id = _recoverable_fossil_run_id(
            directory / "fossils.jsonl",
            int(checkpoint.get("output_offsets", {}).get("fossils.jsonl", 0)),
        )
        known_run_ids = {
            value for value in (
                checkpoint.get("run_id"),
                metadata.get("run_id") if metadata is not None else readable_metadata_run_id,
                fossil_run_id,
            )
            if isinstance(value, str) and value
        }
        if len(known_run_ids) > 1:
            raise RuntimeError(f"Cannot resume {directory}: checkpoint, metadata, and fossil run IDs conflict")
        resolved_run_id = checkpoint.get("run_id")
        if resolved_run_id is None:
            resolved_run_id = (
                (metadata.get("run_id") if metadata is not None else readable_metadata_run_id)
                or fossil_run_id
            )
        if not resolved_run_id:
            resolved_run_id = uuid.uuid4().hex
        checkpoint["run_id"] = resolved_run_id
        committed_lineage = _read_lineage_records(
            directory, int(checkpoint.get("output_offsets", {}).get("lineage.jsonl", 0)),
        )
        lineage = _upgrade_individual_schema(checkpoint, directory, committed_lineage)
        provenance_fields = (
            "founder_genome_origin", "founder_template_id",
            "founder_template_self_kinship", "pedigree_inbreeding",
        )
        lineage_patches = [
            record for identifier, record in lineage.items()
            if any(
                committed_lineage.get(identifier, {}).get(field) != record.get(field)
                for field in provenance_fields
            )
        ]
        _upgrade_duplicate_fitness_history(checkpoint)
        old_code_version = str(checkpoint.get("code_version") or "6aeae03")
        _backfill_score_history_provenance(checkpoint, directory)
        config_default_changes = (
            _apply_resume_config_defaults(
                checkpoint["config"], source_code_version=old_code_version,
            )
            if old_code_version != CODE_VERSION else {}
        )
        if metadata is not None:
            # The checkpoint remains authoritative; account for this release's
            # intentional default migration during the second identity check.
            metadata["config"] = json.loads(json.dumps(checkpoint["config"]))
        if generations is not None:
            checkpoint["config"]["generations"] = int(generations)
        if workers is not None:
            checkpoint["config"].setdefault("runtime", {})["workers"] = min(2, max(1, int(workers)))
        if checkpoint.get("individual_schema_version") in (None, 1):
            checkpoint["individual_schema_version"] = INDIVIDUAL_SCHEMA_VERSION
        if old_code_version != CODE_VERSION:
            # Recovery needs the original source version to repeat precisely the
            # same migration if checkpoint commit succeeds but run.json replace fails.
            checkpoint["config_migration_from_version"] = old_code_version
        checkpoint["code_version"] = CODE_VERSION
        _validate_checkpoint(checkpoint, directory, metadata)

        # Keep the existing run files untouched unless the in-memory upgrade
        # passed full schema and provenance validation.
        _truncate_to_offsets(directory, checkpoint["output_offsets"])
        for record in lineage_patches:
            _json_line(directory / "lineage.jsonl", record)
        if old_code_version != CODE_VERSION:
            _json_line(directory / "events.jsonl", {
                "event": "code_upgrade",
                "generation": int(checkpoint["next_generation"]),
                "from_version": old_code_version,
                "to_version": CODE_VERSION,
                "config_defaults_applied": config_default_changes,
                "effective_fitness_settings": _effective_run_settings(checkpoint["config"]),
            })
        checkpoint["output_offsets"] = _offsets(directory)
        # Commit mutable run settings before publishing them in run.json. If a
        # later generation is interrupted, the checkpoint remains authoritative.
        _atomic_checkpoint(checkpoint_path, checkpoint)
        _write_json_atomic(directory / "run.json", {
            "seed": checkpoint["seed"], "run_id": checkpoint["run_id"],
            "config": checkpoint["config"], "format": 2,
            "effective_fitness_settings": _effective_run_settings(checkpoint["config"]),
            "policy_code_version": _policy_code_version(),
        })
        _continue(checkpoint, directory, play_table, workers)
    return directory


def _load_run_metadata(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise RuntimeError(f"Cannot resume: valid run.json is required at {path}")
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot resume: run.json is unreadable or invalid JSON: {path}") from exc
    metadata_format = metadata.get("format", 1) if isinstance(metadata, dict) else None
    if (
        not isinstance(metadata, dict)
        or not isinstance(metadata.get("config"), dict)
        or not isinstance(metadata.get("seed"), int)
        or isinstance(metadata.get("seed"), bool)
        or isinstance(metadata_format, bool)
        or metadata_format not in (1, 2)
        or ("run_id" in metadata and (not isinstance(metadata.get("run_id"), str) or not metadata["run_id"]))
    ):
        raise RuntimeError(f"Cannot resume: run.json has an invalid format or is missing config/seed: {path}")
    return metadata


def _run_identity_config(config: dict[str, Any]) -> dict[str, Any]:
    identity = json.loads(json.dumps(config))
    identity.pop("generations", None)
    runtime = identity.get("runtime")
    if isinstance(runtime, dict):
        runtime.pop("workers", None)
        if not runtime:
            identity.pop("runtime", None)
    return identity


def _recover_interrupted_config_migration(
    checkpoint: dict[str, Any], metadata: dict[str, Any],
) -> dict[str, Any]:
    """Accept run.json from immediately before an atomically saved upgrade.

    A resume commits its checkpoint before replacing run.json. If that final
    replace is interrupted, only the known default migration may explain the
    identity mismatch; any custom or unrelated config difference still fails.
    """
    checkpoint_code_version = checkpoint.get("code_version")
    if (
        checkpoint_code_version not in (CODE_VERSION, PREVIOUS_CODE_VERSION)
        or not isinstance(checkpoint.get("config"), dict)
        or not isinstance(metadata.get("config"), dict)
        or _run_identity_config(checkpoint["config"]) == _run_identity_config(metadata["config"])
    ):
        return metadata
    source_code_version = checkpoint.get("config_migration_from_version")
    if checkpoint_code_version == PREVIOUS_CODE_VERSION:
        # The historical v9 updater had no source marker; its only migration
        # target was v9, so a stale config is necessarily pre-v9.
        source_code_version = None
    elif not isinstance(source_code_version, str):
        return metadata
    migrated_config = json.loads(json.dumps(metadata["config"]))
    changes = _apply_resume_config_defaults(
        migrated_config, target_code_version=checkpoint_code_version,
        source_code_version=source_code_version,
    )
    if changes and _run_identity_config(migrated_config) == _run_identity_config(checkpoint["config"]):
        recovered = dict(metadata)
        recovered["config"] = migrated_config
        return recovered
    return metadata


def _validate_checkpoint(
    checkpoint: Any, directory: Path, metadata: dict[str, Any] | None,
    validate_instance_schema: bool = True,
) -> None:
    if not isinstance(checkpoint, dict):
        raise RuntimeError(f"Cannot resume {directory}: checkpoint is not a valid object")
    if checkpoint.get("version") != 2:
        raise RuntimeError(
            f"Cannot resume {directory}: checkpoint format {checkpoint.get('version')!r} is unsupported; "
            "format 2 is required because older runs lack hands_history/ancestry state"
        )
    required = {
        "config", "population", "capacities", "rng_state", "next_id", "next_generation",
        "previous_neutral_het", "baseline_neutral_het", "neutral_het_history",
        "neutral_het_history_by_deme", "next_species_label", "species_labels",
        "runtime", "founder_pool", "seed", "output_offsets",
    }
    missing = required - checkpoint.keys()
    if missing:
        raise RuntimeError(f"Cannot resume {directory}: checkpoint is missing fields: {', '.join(sorted(missing))}")
    if not isinstance(checkpoint.get("config"), dict):
        raise RuntimeError(f"Cannot resume {directory}: checkpoint config is invalid")
    if not isinstance(checkpoint.get("seed"), int) or isinstance(checkpoint.get("seed"), bool):
        raise RuntimeError(f"Cannot resume {directory}: checkpoint seed is invalid")
    checkpoint_schema_version = checkpoint.get("individual_schema_version")
    if (
        isinstance(checkpoint_schema_version, bool)
        or checkpoint_schema_version not in (None, 1, INDIVIDUAL_SCHEMA_VERSION)
    ):
        raise RuntimeError(f"Cannot resume {directory}: checkpoint individual schema version is unsupported")
    kinship_model_version = checkpoint.get("kinship_model_version")
    if isinstance(kinship_model_version, bool) or kinship_model_version not in (None, 1, 2, KINSHIP_MODEL_VERSION):
        raise RuntimeError(f"Cannot resume {directory}: kinship model version is unsupported")
    duplicate_model_version = checkpoint.get("duplicate_fitness_model_version")
    if isinstance(duplicate_model_version, bool) or duplicate_model_version not in (None, 1):
        raise RuntimeError(f"Cannot resume {directory}: duplicate fitness model version is unsupported")
    checkpoint_run_id = checkpoint.get("run_id")
    if checkpoint_run_id is not None and (not isinstance(checkpoint_run_id, str) or not checkpoint_run_id):
        raise RuntimeError(f"Cannot resume {directory}: checkpoint run_id is invalid")
    if metadata is not None and checkpoint.get("seed") != metadata["seed"]:
        raise RuntimeError(f"Cannot resume {directory}: run.json seed does not match checkpoint provenance")
    if (
        metadata is not None
        and metadata.get("run_id") is not None
        and checkpoint_run_id is not None
        and checkpoint_run_id != metadata["run_id"]
    ):
        raise RuntimeError(f"Cannot resume {directory}: run.json run_id does not match checkpoint provenance")
    if (
        metadata is not None
        and _run_identity_config(checkpoint["config"]) != _run_identity_config(metadata["config"])
    ):
        raise RuntimeError(f"Cannot resume {directory}: run.json config conflicts with checkpoint run identity")
    population = checkpoint["population"]
    if not isinstance(population, list) or any(not isinstance(deme, list) for deme in population):
        raise RuntimeError(f"Cannot resume {directory}: checkpoint population structure is invalid")
    founder_pool = checkpoint["founder_pool"]
    if not isinstance(founder_pool, list):
        raise RuntimeError(f"Cannot resume {directory}: checkpoint founder pool is invalid")
    checkpoint_individuals = [individual for deme in population for individual in deme] + founder_pool
    for individual in checkpoint_individuals:
        if not isinstance(individual, Individual):
            raise RuntimeError(f"Cannot resume {directory}: checkpoint contains an invalid individual")
        state = getattr(individual, "__dict__", {})
        instance_schema_version = state.get("schema_version")
        if (
            isinstance(instance_schema_version, bool)
            or instance_schema_version not in (None, 1, INDIVIDUAL_SCHEMA_VERSION)
        ):
            raise RuntimeError(f"Cannot resume {directory}: checkpoint contains an unsupported individual instance schema")
        if not validate_instance_schema:
            continue
        if not all(name in state for name in (
            "hands_history", "ancestry", "birth_mode", "pedigree_inbreeding",
            "schema_version", "kinship",
        )) or state.get("schema_version") != INDIVIDUAL_SCHEMA_VERSION:
            raise RuntimeError(
                f"Cannot resume {directory}: checkpoint contains an unsupported individual instance schema"
            )
    offsets = checkpoint["output_offsets"]
    if not isinstance(offsets, dict):
        raise RuntimeError(f"Cannot resume {directory}: checkpoint output offsets are invalid")
    for filename in ("metrics.jsonl", "events.jsonl", "lineage.jsonl", "fossils.jsonl"):
        size = offsets.get(filename)
        path = directory / filename
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise RuntimeError(f"Cannot resume {directory}: checkpoint offset for {filename} is invalid")
        if size > 0 and (not path.is_file() or path.stat().st_size < size):
            raise RuntimeError(f"Cannot resume {directory}: {filename} is shorter than its committed checkpoint offset")


def _continue(checkpoint: dict[str, Any], run_dir: Path, play_table: Callable[..., Any] | None, workers_arg: int | None) -> None:
    try:
        _continue_generations(checkpoint, run_dir, play_table, workers_arg)
    finally:
        _shutdown_executor()


def _continue_generations(checkpoint: dict[str, Any], run_dir: Path, play_table: Callable[..., Any] | None, workers_arg: int | None) -> None:
    config = checkpoint["config"]
    rng = random.Random()
    rng.setstate(checkpoint["rng_state"])
    population: list[list[Individual]] = checkpoint["population"]
    capacities: list[int] = checkpoint["capacities"]
    next_id = checkpoint["next_id"]
    runtime = checkpoint["runtime"]
    start = checkpoint["next_generation"]
    stop = int(config.get("generations", 1))
    configured_workers = config.get("runtime", {}).get("workers")
    if workers_arg is not None:
        workers = min(2, max(1, int(workers_arg)))
    elif configured_workers is None or int(configured_workers) <= 0:
        workers = min(2, max(1, multiprocessing.cpu_count() - 1))
    else:
        workers = min(2, max(1, int(configured_workers)))
    base_climate = dict(config.get("climate", {"stack_bb": 100.0, "ante_bb": 0.0, "table_size": 6}))
    ecology = config.get("ecology", {})
    event_config = config.get("events", {})
    migration_cfg = config.get("migration", {})
    previous_neutral = checkpoint.get("previous_neutral_het")
    baseline_neutral = checkpoint.get("baseline_neutral_het")
    neutral_history = list(checkpoint.get("neutral_het_history", []))
    neutral_history_by_deme = list(checkpoint.get("neutral_het_history_by_deme", []))
    for generation in range(start, stop):
        pre_event_ids = {x.id for deme in population for x in deme}
        old_species = {
            label for label in checkpoint.get("species_labels", [])
            if is_allocated_species_id(label)
        }
        runtime, climate, capacities, mutagen, blocked, event_logs = apply_events(
            population, generation, event_config, runtime, rng,
            new_id=lambda: _next_identifier(checkpoint),
            founder_pool=checkpoint.get("founder_pool", []), base_climate=base_climate,
            base_capacities=checkpoint["capacities"], load_loci=int(config.get("biology", {}).get("load_loci", 24)),
        )
        attach_kinship_matrix(
            [individual for deme in population for individual in deme],
            checkpoint["kinship"],
        )
        # synchronize IDs allocated inside event handlers, then replace closure with
        # a generator bound to the same monotonic counter for reproduction.
        next_id = checkpoint["next_id"]
        energy_accounting = play_season(
            population, climate, ecology, rng, play_table, workers,
            generation=generation, founder_pool=checkpoint.get("founder_pool", []),
            fossils_path=run_dir / "fossils.jsonl", run_seed=int(checkpoint["seed"]),
            checkpoint_state=checkpoint,
            fossil_min_hands=int(config.get("fossil_min_hands", 600)),
            biology=config.get("biology", {}),
        )
        speciation = config.get("speciation", {})
        speciation_diagnostics = detect_species(
            [x for deme in population for x in deme],
            float(speciation.get("genetic_threshold", 0.20)),
            hybrid_strength=float(config.get("biology", {}).get("hybrid_incompatibility", 10.0)),
            generation=generation,
            min_mating_success=_min_mating_success(speciation),
            mating_attempts=int(ecology.get("mating_attempts", 3)),
            selection_enabled=bool(ecology.get("selection_enabled", True)),
            label_factory=lambda: _next_species_identifier(checkpoint),
            return_diagnostics=True,
        )
        metrics = snapshot_metrics(
            population, generation, capacities, climate, event_logs,
            previous_neutral, baseline_neutral, bool(ecology.get("selection_enabled", True)),
            neutral_history, neutral_history_by_deme,
            int(checkpoint.get("legacy_kinship_assumed_unrelated_count", 0)),
        )
        metrics["energy_accounting"] = energy_accounting
        effective_settings = energy_accounting.get("fitness_configuration", {})
        effective_settings.update(_effective_fitness_settings(
            ecology, effective_settings.get("duplicate_hand_fraction"), config.get("biology", {}),
        ))
        effective_settings["duplicate_panel_fossil_min_hands"] = _duplicate_fossil_min_hands(config)
        metrics["effective_fitness_settings"] = {
            key: effective_settings[key]
            for key in (
                "selection_enabled", "load_selection_active", "selection_strength",
                "duplicate_hand_fraction", "within_deme_fitness_weight",
                "duplicate_fitness_weight", "fitness_transform_scale_bb_per_100",
                "selection_prior_variance", "selection_noise_sd_per_200_hands",
                "duplicate_selection_prior_variance",
                "duplicate_selection_noise_fallback_sd_per_200_hands",
                "duplicate_noise_floor_sd_per_200_hands",
                "load_homozygous_selection_cost", "load_heterozygous_dominance",
                "pollen_discount",
                "duplicate_panel_fossil_min_hands",
            )
            if key in effective_settings
        }
        metrics["code_version"] = CODE_VERSION
        metrics["policy_code_version"] = _policy_code_version()
        metrics["training_panel_id"] = effective_settings.get("panel_id")
        metrics["training_panel_seat_ids_played_by_deme"] = energy_accounting.get(
            "duplicate_panel", {},
        ).get("played_panel_ids_by_deme", [])
        if isinstance(speciation_diagnostics, dict):
            metrics["reproductive_compatibility"] = {
                key: value for key, value in speciation_diagnostics.items() if key != "groups"
            }
        current_h = metrics["heterozygosity"]["neutral"]
        if baseline_neutral is None:
            baseline_neutral = current_h
        current_species = {
            individual.species for deme in population for individual in deme
            if is_allocated_species_id(individual.species)
        }
        current_heterozygosity = metrics["heterozygosity"]["overall"]
        species_counts: dict[str, int] = {}
        for deme in population:
            for individual in deme:
                species_counts[individual.species] = species_counts.get(individual.species, 0) + 1
        new_species = current_species if generation == 0 else current_species - old_species
        for species in sorted(new_species):
            event_logs.append({
                "generation": generation, "event": "speciation", "deme": None,
                "parameters": {"species": species, "population": species_counts.get(species, 0), "initial": generation == 0},
                "effect": {"heterozygosity_before": current_heterozygosity, "heterozygosity_after": current_heterozygosity, "heterozygosity_change": 0.0},
            })
        for species in sorted(old_species - current_species) if generation > 0 else ():
            event_logs.append({
                "generation": generation, "event": "species_extinction", "deme": None,
                "parameters": {"species": species},
                "effect": {"heterozygosity_before": current_heterozygosity, "heterozygosity_after": current_heterozygosity, "heterozygosity_change": 0.0},
            })
        metrics["events"] = list(event_logs)
        metrics["species_births"] = sum(1 for event in event_logs if event.get("generation") == generation and event.get("event") == "speciation")
        metrics["species_extinctions"] = sum(1 for event in event_logs if event.get("generation") == generation and event.get("event") == "species_extinction")
        event_lineage = [_lineage_record(x) for deme in population for x in deme if x.id not in pre_event_ids]
        # Current event-affected capacities are used during selection/regrowth.
        parent_snapshot = _selection_parent_snapshot(
            population, ecology, config.get("biology", {}), mutagen,
        )
        reproduction_diagnostics: dict[str, Any] = {}
        next_population, next_id, children = reproduce_generation(
            population, capacities, generation, rng, config, next_id, mutagen,
            reproduction_diagnostics=reproduction_diagnostics,
        )
        metrics.update(_reproduction_metrics(parent_snapshot, children, reproduction_diagnostics))
        migration_proposals: list[dict[str, Any]] = []
        move_records = migrate(
            next_population, float(migration_cfg.get("rate", 0.01)),
            str(migration_cfg.get("model", "island")), rng, capacities, blocked,
            proposal_sink=migration_proposals,
        )
        metrics["migration_count"] = len(move_records)
        metrics["migration_realized_count"] = len(move_records)
        metrics["migration_proposal_count"] = len(migration_proposals)
        metrics["migration_proposals"] = migration_proposals
        for record in move_records:
            event_logs.append({
                "generation": generation, "event": "migration", "deme": record["from"],
                "parameters": dict(record),
                "effect": {"heterozygosity_before": current_heterozygosity, "heterozygosity_after": current_heterozygosity, "heterozygosity_change": 0.0},
            })
        metrics["events"] = list(event_logs)
        metrics["species_births"] = sum(1 for event in event_logs if event.get("generation") == generation and event.get("event") == "speciation")
        metrics["species_extinctions"] = sum(1 for event in event_logs if event.get("generation") == generation and event.get("event") == "species_extinction")
        for child in children:
            child_lineage = _lineage_record(child)
            event_lineage.append(child_lineage)
        # Reproduction IDs are monotonic, and the checkpoint is only committed after
        # every append has reached disk. Extra pre-checkpoint writes are rolled back.
        _append_generation_outputs(
            run_dir, generation, population, metrics, event_logs, event_lineage, config,
            int(checkpoint["seed"]), str(checkpoint["run_id"]),
        )
        previous_neutral = current_h
        neutral_history.append((generation, current_h))
        neutral_history = neutral_history[-20:]
        current_neutral_by_deme = metrics["neutral_heterozygosity_by_deme"]
        while len(neutral_history_by_deme) < len(current_neutral_by_deme):
            neutral_history_by_deme.append([])
        neutral_history_by_deme = neutral_history_by_deme[:len(current_neutral_by_deme)]
        for index, value in enumerate(current_neutral_by_deme):
            neutral_history_by_deme[index].append((generation, value))
            neutral_history_by_deme[index] = neutral_history_by_deme[index][-20:]
        kinship = prune_kinship_matrix(
            [individual for deme in next_population for individual in deme],
            checkpoint["kinship"],
            {individual.id for individual in checkpoint.get("founder_pool", []) if individual.founder_genome_origin == "template"},
        )
        attach_kinship_matrix(checkpoint.get("founder_pool", []), kinship)
        checkpoint.update({
            "population": next_population, "capacities": checkpoint["capacities"],
            "rng_state": rng.getstate(), "next_id": next_id,
            "next_generation": generation + 1, "previous_neutral_het": previous_neutral,
            "baseline_neutral_het": baseline_neutral, "neutral_het_history": neutral_history,
            "neutral_het_history_by_deme": neutral_history_by_deme,
            "species_labels": sorted(current_species), "runtime": runtime,
            "kinship": kinship, "code_version": CODE_VERSION,
            "individual_schema_version": INDIVIDUAL_SCHEMA_VERSION,
            "output_offsets": _offsets(run_dir),
        })
        _atomic_checkpoint(run_dir / "checkpoint.pkl", checkpoint)
        population = next_population


def _next_identifier(checkpoint: dict[str, Any]) -> str:
    value = checkpoint["next_id"]
    checkpoint["next_id"] = value + 1
    return f"i{value:09d}"


def _next_species_identifier(checkpoint_or_counter: dict[str, Any] | list[int]) -> str:
    if isinstance(checkpoint_or_counter, list):
        return next_species_identifier(checkpoint_or_counter)
    counter = [int(checkpoint_or_counter.get("next_species_label", 0))]
    label = next_species_identifier(counter)
    checkpoint_or_counter["next_species_label"] = counter[0]
    return label
