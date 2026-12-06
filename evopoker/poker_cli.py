"""Command-line entry points for poker benchmarking and hand playback."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

from .arena import _build_policy
from .baselines import BASELINE_NAMES
from .cards import cards_text
from .engine import play_hand
from .benchmark import (BENCHMARK_TABLE_SIZE,
                        CHAMPION_DEFAULT_DEAL_SETS,
                        CHAMPION_FINAL_DEFAULT_DEAL_SETS,
                        CHAMPION_FINAL_SESSION_HANDS,
                        CHAMPION_PLAYOFF_FINALISTS,
                        CHAMPION_PLAYOFF_POOL_SIZE,
                        CHAMPION_PLAYOFF_STAGE1_DEAL_SETS,
                        CHAMPION_PLAYOFF_STAGE1_SESSION_HANDS,
                        CHAMPION_PLAYOFF_STAGE2_DEAL_SETS,
                        CHAMPION_PLAYOFF_STAGE2_SESSION_HANDS,
                        CHAMPION_PLAYOFF_STAGE3_DEAL_SETS,
                        CHAMPION_PLAYOFF_STAGE3_SESSION_HANDS,
                        CHAMPION_VALIDATION_SESSION_HANDS,
                        DEFAULT_DEAL_SETS, MIN_CI_SESSIONS,
                        _summary as _benchmark_summary, run_benchmark,
                        run_mixed_table_benchmark)
from .policy import STRATEGY_GENES
from .unseen import unseen_panel

MIN_SHORTLIST_HANDS = 600
MAX_HELD_OUT_FOSSILS = 12
DEFAULT_CHAMPION_POOL_SIZE = 24
DEFAULT_CHAMPION_SHORTLIST = 3
CHAMPION_GENERATION_BIN_SIZE = 25
UNSEEN_RANKING_GROUP_CAP_BB_PER_100 = 500.0
STAGE2_GAP_CAVEAT = "exploratory (same deals that selected the leader; optimistic)"


def _load_json(path: str | Path) -> Any:
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def _phenotype_from_record(record: dict[str, Any]) -> dict[str, float] | None:
    phenotype = record.get("phenotype")
    if phenotype is None:
        phenotype = record.get("genes")
    if phenotype is None and isinstance(record.get("individual"), dict):
        phenotype = record["individual"].get("phenotype", record["individual"].get("genes"))
    return phenotype if isinstance(phenotype, dict) else None


def _strategy_phenotype(phenotype: dict[str, Any]) -> dict[str, float]:
    return {name: float(phenotype[name]) for name in STRATEGY_GENES if name in phenotype}


def _fossil_records(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if source.is_dir():
        source = source / "fossils.jsonl"
    text = source.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = []
        for line_no, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL in {source} at line {line_no}") from exc
            if isinstance(row, dict):
                data.append(row)
    if isinstance(data, dict):
        if _phenotype_from_record(data) is not None:
            data = [data]
        else:
            data = data.get("fossils", data.get("champions", []))
    if not isinstance(data, list):
        raise ValueError(f"{source} must contain a fossil list or JSONL records")
    return [record for record in data if isinstance(record, dict)]


def _fossil_source_path(path: str | Path) -> Path:
    """Resolve a run directory or fossil file to its underlying record file."""
    source = Path(path).expanduser()
    if source.is_dir():
        source = source / "fossils.jsonl"
    return source.resolve()


def _same_fossil_source(first: str | Path, second: str | Path) -> bool:
    first_path = _fossil_source_path(first)
    second_path = _fossil_source_path(second)
    if first_path == second_path:
        return True
    try:
        return first_path.samefile(second_path)
    except (OSError, RuntimeError):
        return False


def _run_seed(path: str | Path) -> int | None:
    seeds = _run_seed_values(path)
    if len(seeds) != 1:
        return None
    return int(next(iter(seeds)))


def _run_seed_values(path: str | Path) -> set[str]:
    """Read every recognized metadata seed so contradictory aliases stay visible."""
    source = Path(path).expanduser().resolve()
    run_dir = _run_metadata_directory(source)
    if run_dir is None:
        return set()
    metadata = run_dir / "run.json"
    try:
        if not metadata.is_file():
            return set()
        data = _load_json(metadata)
    except (OSError, RuntimeError, ValueError, TypeError, RecursionError):
        # Sidecar metadata is optional evidence. Corrupt metadata must not
        # suppress complete provenance stored directly on fossil rows.
        return set()
    if not isinstance(data, dict):
        return set()
    seeds = {
        normalized for raw in (data.get("seed"), data.get("run_seed"))
        if (normalized := _normalize_run_seed(raw)) is not None
    }
    config = data.get("config")
    config_data: dict[str, Any] | None = None
    if isinstance(config, dict):
        config_data = config
    elif isinstance(config, str):
        try:
            config_path = Path(config).expanduser()
            if not config_path.is_absolute():
                config_path = run_dir / config_path
            if config_path.is_file():
                loaded_config = _load_json(config_path)
                if isinstance(loaded_config, dict):
                    config_data = loaded_config
        except (OSError, RuntimeError, ValueError, TypeError, RecursionError):
            # Bad or unresolved optional paths do not invalidate row evidence.
            pass
    if config_data is not None:
        normalized = _normalize_run_seed(config_data.get("seed"))
        if normalized is not None:
            seeds.add(normalized)
    return seeds


def _run_id(path: str | Path) -> str | None:
    source = Path(path).expanduser().resolve()
    run_dir = _run_metadata_directory(source)
    if run_dir is None:
        return None
    metadata = run_dir / "run.json"
    try:
        if not metadata.is_file():
            return None
        data = _load_json(metadata)
    except (OSError, RuntimeError, ValueError, TypeError, RecursionError):
        return None
    if isinstance(data, dict):
        return _normalize_run_id(data.get("run_id"))
    return None


def _run_metadata_directory(source: Path) -> Path | None:
    """Read run.json only when the caller supplied a run directory.

    Explicit file inputs are standalone archives, even when named
    ``fossils.jsonl`` beside an unrelated run.json; they need row identity or
    a file-hash-bound provenance sidecar.
    """
    if source.is_dir():
        return source
    return None


def _file_manifest_identity(path: Path) -> tuple[set[str], set[str]]:
    """Read provenance from a sidecar only when its SHA-256 binds this file."""
    manifest_path = Path(f"{path}.provenance.json")
    try:
        manifest = _load_json(manifest_path)
        if not isinstance(manifest, dict):
            return set(), set()
        expected = str(manifest.get("sha256", "")).strip().lower()
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        actual = digest.hexdigest()
        if expected != actual:
            return set(), set()
    except (OSError, RuntimeError, ValueError, TypeError, RecursionError):
        return set(), set()
    seeds = {seed for raw in (manifest.get("run_seed"), manifest.get("seed"))
             if (seed := _normalize_run_seed(raw)) is not None}
    run_ids = {run_id for raw in (manifest.get("run_id"),)
               if (run_id := _normalize_run_id(raw)) is not None}
    return seeds, run_ids


def _normalize_run_seed(value: Any) -> str | None:
    """Canonicalize integer seeds consistently across metadata and fossil rows."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, float) and not value.is_integer():
        return None
    try:
        return str(int(value))
    except (TypeError, ValueError, OverflowError):
        return None


def _normalize_run_id(value: Any) -> str | None:
    """Accept only a nonempty string as a run identifier."""
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    return normalized or None


def _provenance_identity(path: str | Path) -> dict[str, Any]:
    """Read all seed/run-ID evidence without hiding conflicts or missing rows."""
    source = Path(path).expanduser().resolve()
    seed_values: set[str] = set()
    run_id_values: set[str] = set()
    row_keys: list[set[str]] = []
    metadata_seeds = _run_seed_values(source)
    run_id = _run_id(source)
    metadata_keys: set[str] = set()
    if metadata_seeds:
        seed_values.update(metadata_seeds)
        metadata_keys.add("seed")
    if run_id is not None:
        run_id_values.add(run_id)
        metadata_keys.add("run_id")

    fossil_path = source / "fossils.jsonl" if source.is_dir() else source
    if not source.is_dir() and _run_metadata_directory(source) is None:
        manifest_seeds, manifest_run_ids = _file_manifest_identity(source)
        if manifest_seeds:
            seed_values.update(manifest_seeds)
            metadata_keys.add("seed")
        if manifest_run_ids:
            run_id_values.update(manifest_run_ids)
            metadata_keys.add("run_id")
    usable_rows = 0
    if fossil_path.is_file():
        for record in _fossil_records(fossil_path):
            if _phenotype_from_record(record) is None:
                continue
            usable_rows += 1
            row_identity: set[str] = set()
            row_seed = _normalize_run_seed(record.get("run_seed"))
            if row_seed is not None:
                seed_values.add(row_seed)
                row_identity.add("seed")
            row_run_id = _normalize_run_id(record.get("run_id"))
            if row_run_id is not None:
                run_id_values.add(row_run_id)
                row_identity.add("run_id")
            row_keys.append(row_identity)

    return {
        "values": {"seed": seed_values, "run_id": run_id_values},
        "conflicted": len(seed_values) > 1 or len(run_id_values) > 1,
        "metadata_keys": metadata_keys,
        "usable_rows": usable_rows,
        "row_keys": row_keys,
    }


def _provenance_complete_for_key(identity: dict[str, Any], key: str) -> bool:
    """Whether metadata or every usable fossil row supports one identity key."""
    if key in identity["metadata_keys"]:
        return True
    return (identity["usable_rows"] > 0
            and all(key in row_keys for row_keys in identity["row_keys"]))


def _require_different_runs(candidate_run: str | Path, other_run: str | Path,
                            other_label: str = "--other-run",
                            candidate_label: str = "--run",
                            allow_unverified: bool = False) -> bool:
    """Require evidence that held-out fossils come from another run.

    Returns False only when the caller explicitly permits unknown provenance.
    """
    if _same_fossil_source(candidate_run, other_run):
        raise ValueError(f"{other_label} must identify a different run from {candidate_label}")
    candidate_identity = _provenance_identity(candidate_run)
    other_identity = _provenance_identity(other_run)
    if candidate_identity["conflicted"] or other_identity["conflicted"]:
        raise ValueError(
            f"{other_label} or {candidate_label} has conflicting provenance; "
            "use a fossil archive from one run"
        )
    candidate_values = candidate_identity["values"]
    other_values = other_identity["values"]
    comparable = [key for key in ("seed", "run_id")
                  if candidate_values[key] and other_values[key]]
    overlaps = [key for key in comparable
                if candidate_values[key] & other_values[key]]
    if overlaps:
        if "seed" in overlaps:
            raise ValueError(f"{other_label} must have a different run seed or run id from {candidate_label}")
        raise ValueError(f"{other_label} must have a different run id from {candidate_label}")

    comparable_complete = [
        key for key in comparable
        if _provenance_complete_for_key(candidate_identity, key)
        and _provenance_complete_for_key(other_identity, key)
    ]
    if comparable_complete:
        return True
    if allow_unverified:
        return False
    raise ValueError(
        f"held-out provenance is unknown for {other_label}; provide row-level run_seed/run_id values "
        "or a SHA-256-bound <file>.provenance.json manifest, or use "
        "--allow-unverified-heldout to label the result unverified"
    )


def _require_known_provenance(path: str | Path, label: str,
                              allow_unverified: bool = False) -> bool:
    """Check that a fossil archive has complete, consistent run provenance."""
    identity = _provenance_identity(path)
    if identity["conflicted"]:
        raise ValueError(f"{label} has conflicting provenance; use a fossil archive from one run")
    values = identity["values"]
    has_identity = bool(values["seed"] or values["run_id"])
    rows_complete = any(_provenance_complete_for_key(identity, key)
                        for key in ("seed", "run_id"))
    if has_identity and rows_complete:
        return True
    if allow_unverified:
        return False
    raise ValueError(
        f"held-out provenance is unknown for {label}; provide run_seed/run_id on every fossil row, "
        "a canonical run.json, or a SHA-256-bound <file>.provenance.json manifest, or use "
        "--allow-unverified-heldout to label the result unverified"
    )


def _shortlist_score(record: dict[str, Any]) -> tuple[float, str] | None:
    try:
        hands = int(record.get("hands", 0))
        if hands < MIN_SHORTLIST_HANDS:
            return None
        if record.get("shrunk_score") is not None:
            score = float(record["shrunk_score"])
            source = "shrunk_score"
        elif record.get("bb_per_100") is not None:
            score = float(record["bb_per_100"])
            source = "bb_per_100"
        else:
            return None
    except (TypeError, ValueError, OverflowError):
        return None
    return (score, source) if math.isfinite(score) else None


def _record_generation(record: dict[str, Any], fallback: int) -> int:
    try:
        value = float(record.get("generation", fallback))
    except (TypeError, ValueError, OverflowError):
        value = float(fallback)
    if not math.isfinite(value):
        value = float(fallback)
    return max(0, int(value))


def _code_upgrade_events(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "events.jsonl"
    if not path.is_file():
        return []
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict) or event.get("event") != "code_upgrade":
            continue
        try:
            generation = int(event["generation"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        events.append({**event, "generation": generation})
    return sorted(events, key=lambda event: event["generation"])


def _fossil_era(record: dict[str, Any], generation: int,
                upgrades: list[dict[str, Any]]) -> str:
    explicit = record.get("code_version")
    if explicit is not None and str(explicit).strip():
        return f"code:{str(explicit).strip()}"
    applicable = [event for event in upgrades if event["generation"] <= generation]
    if applicable:
        return f"code:{applicable[-1].get('to_version', 'unknown')}"
    if upgrades:
        return f"code:{upgrades[0].get('from_version', 'unknown')}"
    return "code:unknown"


def _phenotype_hash(phenotype: dict[str, Any], load_noise: float = 0.0) -> str:
    strategy = _strategy_phenotype(phenotype)
    canonical = json.dumps({"phenotype": strategy, "load_noise": float(load_noise)},
                           sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _champion_candidate_pool(records: list[dict[str, Any]], run_dir: Path,
                             limit: int = DEFAULT_CHAMPION_POOL_SIZE,
                             generation_bin_size: int = CHAMPION_GENERATION_BIN_SIZE
                             ) -> list[dict[str, Any]]:
    """Build a bounded phenotype-unique pool without comparing scores across eras."""
    if limit < 1 or limit > 40:
        raise ValueError("champion pool size must be between 1 and 40")
    if generation_bin_size < 1:
        raise ValueError("generation bin size must be positive")
    upgrades = _code_upgrade_events(run_dir)

    # Fossils repeat while individuals remain champions. For a repeated policy,
    # the latest scored row best represents the code and panel used now.
    unique: dict[str, dict[str, Any]] = {}
    for index, record in enumerate(records):
        phenotype = _phenotype_from_record(record)
        score = _shortlist_score(record)
        if phenotype is None or score is None:
            continue
        try:
            load_noise = float(record.get("load_noise", 0.0))
            if not math.isfinite(load_noise) or not 0.0 <= load_noise <= 1.0:
                continue
            phenotype_hash = _phenotype_hash(phenotype, load_noise)
            strategy = _strategy_phenotype(phenotype)
            if set(strategy) != set(STRATEGY_GENES):
                continue
            if any(not math.isfinite(value) or not 0.0 <= value <= 1.0
                   for value in strategy.values()):
                continue
        except (TypeError, ValueError, OverflowError):
            continue
        generation = _record_generation(record, index)
        raw_id = record.get("id")
        fossil_id = str(raw_id).strip() if raw_id is not None else ""
        if not fossil_id:
            fossil_id = f"fossil-{index}"
        entry = {
            "index": index, "id": fossil_id,
            "record": record, "phenotype": strategy,
            "phenotype_hash": phenotype_hash, "load_noise": load_noise,
            "generation": generation,
            "generation_bin": generation // generation_bin_size,
            "era": _fossil_era(record, generation, upgrades),
            "fitness_score": score[0], "fitness_score_source": score[1],
            "hands": int(record.get("hands", 0)),
        }
        previous = unique.get(phenotype_hash)
        if previous is None or (generation, index) > (previous["generation"], previous["index"]):
            unique[phenotype_hash] = entry
    if not unique:
        return []

    by_era: dict[str, list[dict[str, Any]]] = {}
    by_era_bin: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for entry in unique.values():
        by_era.setdefault(entry["era"], []).append(entry)
        by_era_bin.setdefault((entry["era"], entry["generation_bin"]), []).append(entry)

    def rank(entry: dict[str, Any]) -> tuple[float, int, int]:
        return (entry["fitness_score"], entry["generation"], entry["index"])

    latest_era_generation = {
        era: max(entry["generation"] for entry in rows)
        for era, rows in by_era.items()
    }
    per_era = max(1, limit // (2 * len(by_era)))
    selected: dict[str, dict[str, Any]] = {}
    reasons: dict[str, str] = {}
    for era in sorted(by_era, key=lambda value: (latest_era_generation[value], value), reverse=True):
        ranked = sorted(by_era[era], key=rank, reverse=True)
        for entry in ranked[:per_era]:
            selected[entry["phenotype_hash"]] = entry
            reasons[entry["phenotype_hash"]] = "top within code era"
            if len(selected) >= limit:
                break
        if len(selected) >= limit:
            break

    # Fill the remaining slots from the newest 25-generation strata first.
    # Scores are compared only within the same code-era and generation bin.
    strata = sorted(
        by_era_bin.items(),
        key=lambda item: (max(entry["generation"] for entry in item[1]), item[0][0]),
        reverse=True,
    )
    max_rank = max((len(rows) for _key, rows in strata), default=0)
    for rank_index in range(max_rank):
        if len(selected) >= limit:
            break
        for _stratum, rows in strata:
            ranked = sorted(rows, key=rank, reverse=True)
            if rank_index >= len(ranked):
                continue
            entry = ranked[rank_index]
            phenotype_hash = entry["phenotype_hash"]
            if phenotype_hash in selected:
                continue
            selected[phenotype_hash] = entry
            reasons[phenotype_hash] = "recent generation bin"
            if len(selected) >= limit:
                break
        if len(selected) >= limit:
            break

    result = list(selected.values())
    for entry in result:
        entry["pool_reason"] = reasons[entry["phenotype_hash"]]
        entry["generation_bin_start"] = entry["generation_bin"] * generation_bin_size
    return sorted(result, key=lambda entry: (entry["generation"], entry["era"], entry["index"]))


def _fossil_spec(record: dict[str, Any], index: int, provenance: str) -> dict[str, Any] | None:
    phenotype = _phenotype_from_record(record)
    if phenotype is None:
        return None
    individual_id = str(record.get("id", f"fossil-{index}"))
    name = str(record.get("name", individual_id))
    return {"kind": "genome", "id": f"fossil:{individual_id}", "name": name,
            "phenotype": _strategy_phenotype(phenotype),
            "load_noise": float(record.get("load_noise", 0.0)),
            "benchmark_group": f"{provenance} / fossil / {name} ({individual_id})"}


def _stratified_fossil_panel(records: list[dict[str, Any]],
                             limit: int = MAX_HELD_OUT_FOSSILS) -> list[dict[str, Any]]:
    """Select a deterministic, generation-stratified panel of usable fossils."""
    if limit < 1:
        raise ValueError("fossil panel limit must be positive")
    usable = [(index, record) for index, record in enumerate(records)
              if _phenotype_from_record(record) is not None]

    def generation_key(item: tuple[int, dict[str, Any]]) -> tuple[float, int]:
        index, record = item
        try:
            generation = float(record.get("generation", index))
        except (TypeError, ValueError, OverflowError):
            generation = float(index)
        if not math.isfinite(generation):
            generation = float(index)
        return generation, index

    # Fossils recur while an individual stays champion. Keep its latest row so
    # repeated IDs do not consume early quantile slots and hide later eras.
    latest_by_id: dict[str, tuple[int, dict[str, Any]]] = {}
    for item in usable:
        index, record = item
        individual_id = str(record.get("id", f"row-{index}"))
        previous = latest_by_id.get(individual_id)
        if previous is None or generation_key(item) > generation_key(previous):
            latest_by_id[individual_id] = item
    ordered = sorted(latest_by_id.values(), key=generation_key)
    if len(ordered) <= limit:
        return [record for _index, record in ordered]

    panel: list[dict[str, Any]] = []
    for stratum in range(limit):
        start = stratum * len(ordered) // limit
        stop = (stratum + 1) * len(ordered) // limit
        middle = start + (stop - start - 1) // 2
        panel.append(ordered[middle][1])
    return panel


def _candidate_spec(value: str, label: str = "candidate") -> dict[str, Any]:
    if value in BASELINE_NAMES:
        return {"kind": "baseline", "id": label, "name": value}
    data = _load_json(value)
    phenotype = _phenotype_from_record(data) if isinstance(data, dict) else None
    if phenotype is None:
        raise ValueError(f"{label} JSON must contain a phenotype or genes object")
    return {"kind": "genome", "id": label,
            "name": str(data.get("name", label)), "phenotype": _strategy_phenotype(phenotype),
            "load_noise": float(data.get("load_noise", 0.0))}


def _load_founders(directory: str | Path | None) -> list[dict[str, Any]]:
    if directory is None:
        return []
    root = Path(directory)
    if not root.exists():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(root.glob("*.json")):
        try:
            data = _load_json(path)
        except (OSError, json.JSONDecodeError):
            continue
        for index, record in enumerate(data.get("founders", []) if isinstance(data, dict) else []):
            if not isinstance(record, dict):
                continue
            phenotype = _phenotype_from_record(record)
            if phenotype is None:
                continue
            name = str(record.get("name", f"{path.stem}-{index}"))
            out.append({"kind": "genome", "id": f"founder:{name}", "name": name,
                        "phenotype": _strategy_phenotype(phenotype),
                        "load_noise": float(record.get("load_noise", 0.0)),
                        "benchmark_group": f"in-sample / LLM founder / {name}"})
    return out


def _load_fossils(path: str | Path | None, provenance: str | None = None,
                  limit: int | None = None) -> list[dict[str, Any]]:
    if path is None:
        return []
    source = Path(path)
    if not source.exists():
        return []
    records = _fossil_records(source)
    if limit is not None:
        records = _stratified_fossil_panel(records, limit)
    out = []
    if provenance is None:
        provenance = "held-out / other-run" if source.is_dir() or source.name == "fossils.jsonl" else "fossils supplied"
    for index, record in enumerate(records):
        fossil = _fossil_spec(record, index, provenance)
        if fossil is not None:
            out.append(fossil)
    return out


def _candidate_from_run(directory: str | Path, individual_id: str | None = None,
                        fossil_row: int | None = None) -> dict[str, Any]:
    records = _fossil_records(directory)
    if not records:
        raise ValueError(f"no usable fossil records in {directory}")
    if individual_id is not None and fossil_row is not None:
        raise ValueError("choose only one of --id and --fossil-row")
    if individual_id is not None:
        matches = [record for record in records if str(record.get("id")) == individual_id]
        if not matches:
            raise ValueError(f"no fossil with individual id {individual_id!r} in {directory}")
        record = max(matches, key=lambda row: float(row.get("multi_season_energy", 0.0)))
        index = records.index(record)
    elif fossil_row is not None:
        if not 0 <= fossil_row < len(records):
            raise ValueError(f"--fossil-row must be in [0, {len(records) - 1}]")
        index, record = fossil_row, records[fossil_row]
    else:
        index, record = max(enumerate(records),
                            key=lambda item: float(item[1].get("multi_season_energy", 0.0)))
    spec = _fossil_spec(record, index, "candidate run")
    if spec is None:
        raise ValueError(f"fossil record {index} has no phenotype")
    spec["benchmark_group"] = None
    return spec


def bench_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evopoker bench", description="Held-out duplicate poker benchmark")
    parser.add_argument("candidate", nargs="?", help="baseline name or JSON phenotype file")
    parser.add_argument("--run", default=None, help="select a candidate from this run's fossils.jsonl")
    parser.add_argument("--id", default=None, help="individual id in --run")
    parser.add_argument("--fossil-row", type=int, default=None, help="zero-based fossil row in --run")
    parser.add_argument("--opponents", choices=("all", "zoo", "none"), default="all")
    parser.add_argument("--founders-dir", default=None, help="optional directory of founder JSON files")
    parser.add_argument("--fossils", default=None, help="fossils from another run (JSON or JSONL)")
    parser.add_argument("--other-run", default=None, help="use another run's fossils as held-out opponents")
    parser.add_argument("--allow-unverified-heldout", action="store_true",
                        help="allow fossils with unknown provenance and label the benchmark unverified")
    parser.add_argument("--deal-sets", type=int, default=DEFAULT_DEAL_SETS)
    parser.add_argument("--seed-domain", default="held-out-v1")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    try:
        if args.other_run and args.fossils:
            raise ValueError("--other-run and --fossils cannot be used together")
        held_out_verified: bool | None = None
        if args.run and (args.other_run or args.fossils):
            held_out_source = args.other_run or args.fossils
            held_out_label = "--other-run" if args.other_run else "--fossils"
            held_out_verified = _require_different_runs(
                args.run, held_out_source, held_out_label,
                allow_unverified=args.allow_unverified_heldout)
        elif args.candidate and (args.other_run or args.fossils):
            held_out_source = args.other_run or args.fossils
            held_out_label = "--other-run" if args.other_run else "--fossils"
            if args.candidate in BASELINE_NAMES:
                held_out_verified = _require_known_provenance(
                    held_out_source, held_out_label,
                    allow_unverified=args.allow_unverified_heldout)
            else:
                held_out_verified = _require_different_runs(
                    args.candidate, held_out_source, held_out_label,
                    candidate_label="candidate",
                    allow_unverified=args.allow_unverified_heldout)
        if args.run:
            if args.candidate:
                raise ValueError("provide either a positional candidate or --run")
            candidate = _candidate_from_run(args.run, args.id, args.fossil_row)
        else:
            if args.id is not None or args.fossil_row is not None:
                raise ValueError("--id and --fossil-row require --run")
            if not args.candidate:
                raise ValueError("provide a candidate or select one with --run")
            candidate = _candidate_spec(args.candidate)
        opponents: list[dict[str, Any]] = []
        if args.opponents in {"all", "zoo"}:
            opponents.extend({"kind": "baseline", "id": name, "name": name,
                              "benchmark_group": f"in-sample / baseline zoo / {name}"}
                             for name in BASELINE_NAMES)
        founders_dir = args.founders_dir
        if founders_dir is None and args.opponents == "all":
            founders_dir = str(Path(__file__).with_name("founders"))
        opponents.extend(_load_founders(founders_dir))
        fossil_source = args.other_run or args.fossils
        if fossil_source:
            provenance = ("held-out / other-run" if held_out_verified is not False
                          else "unverified held-out")
            fossil_opponents = _load_fossils(
                fossil_source, provenance, limit=MAX_HELD_OUT_FOSSILS)
            if not fossil_opponents:
                raise ValueError(f"no usable fossils found in {fossil_source}")
            opponents.extend(fossil_opponents)
        if not opponents:
            raise ValueError("no opponents found; include the zoo or provide founders/fossils")
        result = run_benchmark(candidate, opponents, args.deal_sets, args.seed_domain, args.workers)
        if held_out_verified is not None:
            result["held_out_provenance"] = "verified" if held_out_verified else "unverified"
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _playoff_candidate(entry: dict[str, Any], run_label: str,
                       run_path: Path) -> dict[str, Any]:
    record = entry["record"]
    fossil_name = str(record.get("name") or entry["id"])
    identifier = f"{run_label}/{entry['id']}"
    return {
        "kind": "genome", "id": identifier,
        "name": f"{fossil_name} [{run_label}]",
        "phenotype": entry["phenotype"], "load_noise": entry["load_noise"],
        "source_run": str(run_path), "source_run_label": run_label,
        "source_fossil_id": entry["id"],
        "generation": entry["generation"],
        "generation_bin_start": entry["generation_bin_start"],
        "era": entry["era"], "pool_reason": entry["pool_reason"],
        "phenotype_hash": entry["phenotype_hash"],
        "fitness_score": entry["fitness_score"],
        "fitness_score_source": entry["fitness_score_source"],
        "hands": entry["hands"],
        "multi_season_energy": float(record.get("multi_season_energy", 0.0)),
    }


def _playoff_metric_table(rows: list[dict[str, Any]],
                          stage: str) -> list[str]:
    table = ["| Rank | Candidate | Run | Generation | bb/100 | 95% CI |",
             "|---:|---|---|---:|---:|---:|"]
    for rank, row in enumerate(rows, 1):
        metric = row[stage]
        ci = "unavailable" if metric.get("ci95") is None else f"±{metric['ci95']:.2f}"
        table.append(f"| {rank} | {row['name']} (`{row['id']}`) | {row['source_run_label']} "
                     f"| {row['generation']} | {metric['bb_per_100']:.2f} | {ci} |")
    return table


def _panel_members(panel: list[dict[str, Any]]) -> list[dict[str, Any]]:
    members = []
    for spec in panel:
        if spec.get("kind") == "lineup":
            members.extend(spec.get("opponents", ()))
        else:
            members.append(spec)
    return members


def _policy_identity_hash(spec: dict[str, Any]) -> str:
    kind = spec.get("kind")
    if kind == "genome":
        identity = {"kind": "genome", "genome_hash": _phenotype_hash(
            spec["phenotype"], float(spec.get("load_noise", 0.0)))}
    elif kind == "baseline":
        identity = {"kind": "baseline", "name": str(spec.get("name", ""))}
    elif kind == "unseen":
        identity = {"kind": "unseen", "family": str(spec.get("family", "")),
                    "version": str(spec.get("policy_version", "")),
                    "seed": int(spec.get("policy_seed", 0))}
    elif kind == "saved_bot":
        identity = {"kind": "saved_bot", "version": str(spec.get("policy_version", ""))}
    else:
        raise ValueError(f"unsupported panel member kind for identity: {kind!r}")
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _assert_unseen_panel_disjoint(unseen: list[dict[str, Any]],
                                  training: list[dict[str, Any]]) -> None:
    """Reject any unseen policy identity or genome already present in training."""
    unseen_members = _panel_members(unseen)
    training_members = _panel_members(training)
    training_identities = {_policy_identity_hash(spec) for spec in training_members}
    unseen_identities = {_policy_identity_hash(spec) for spec in unseen_members}
    training_genomes = {
        _phenotype_hash(spec["phenotype"], float(spec.get("load_noise", 0.0)))
        for spec in training_members if spec.get("kind") == "genome"
    }
    unseen_genomes = {
        _phenotype_hash(spec["phenotype"], float(spec.get("load_noise", 0.0)))
        for spec in unseen_members if spec.get("kind") == "genome"
    }
    training_labels = {
        str(spec.get(key, "")).strip().casefold()
        for spec in training_members
        for key in ("name", "family", "id", "benchmark_group")
        if str(spec.get(key, "")).strip()
    }
    unseen_labels = {
        str(spec.get(key, "")).strip().casefold()
        for spec in unseen_members
        for key in ("name", "family", "id", "benchmark_group")
        if str(spec.get(key, "")).strip()
    }
    registered_baselines = {name.casefold() for name in BASELINE_NAMES}
    unseen_families = {str(spec.get("family", "")).casefold()
                       for spec in unseen_members if spec.get("kind") == "unseen"}
    if unseen_families & registered_baselines:
        raise ValueError("unseen policy family is registered in the training baseline zoo")
    if unseen_identities & training_identities:
        raise ValueError("unseen panel identity collides with a training-panel member")
    if unseen_genomes & training_genomes:
        raise ValueError("unseen panel genome hash collides with a training-panel genome")
    if unseen_labels & training_labels:
        raise ValueError("unseen panel policy name collides with a training-panel member")


def _read_training_founders(directory: Path, label: str,
                            reasons: list[str]) -> list[dict[str, Any]]:
    """Read a founder pool while retaining failures for the provenance report."""
    if not directory.is_dir():
        reasons.append(f"run {label} founder pool is missing or unreadable: {directory}")
        return []
    try:
        paths = sorted(directory.glob("*.json"))
    except OSError as exc:
        reasons.append(f"run {label} founder pool cannot be listed ({directory}): {exc}")
        return []
    if not paths:
        reasons.append(f"run {label} founder pool has no readable JSON files: {directory}")
        return []
    records = []
    for path in paths:
        try:
            data = _load_json(path)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            reasons.append(f"run {label} founder file cannot be read ({path}): {exc}")
            continue
        if not isinstance(data, dict) or not isinstance(data.get("founders"), list):
            reasons.append(f"run {label} founder file has no founders list: {path}")
            continue
        for index, founder in enumerate(data["founders"]):
            if not isinstance(founder, dict) or _phenotype_from_record(founder) is None:
                reasons.append(f"run {label} founder record is incomplete: {path} founders[{index}]")
                continue
            records.append(founder)
    if not records:
        reasons.append(f"run {label} founder pool contains no readable founder phenotypes: {directory}")
    return records


def _training_panel_members(run_paths: list[Path], common: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str], bool, list[str]]:
    """Collect known members that may enter either run's training panel.

    Training ecology draws baselines from its configured zoo, founders from
    the run's configured founder directory, and eligible fossils from the
    complete fossil archive. Checking all persisted fossils is conservative:
    it covers each age-filtered sample the ecology can select.
    """
    members = [dict(spec) for spec in common]
    sources = ["playoff common baseline/founder panel"]
    provenance_reasons: list[str] = []
    for label, run_path in zip(("A", "B"), run_paths):
        metadata_path = run_path / "run.json"
        metadata: dict[str, Any] | None = None
        if not metadata_path.is_file():
            provenance_reasons.append(f"run {label} run.json is missing: {metadata_path}")
        else:
            try:
                value = _load_json(metadata_path)
                if isinstance(value, dict):
                    metadata = value
                else:
                    provenance_reasons.append(f"run {label} run.json is not an object: {metadata_path}")
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                provenance_reasons.append(f"run {label} run.json cannot be read ({metadata_path}): {exc}")
        config = metadata.get("config") if metadata is not None else None
        if not isinstance(config, dict):
            provenance_reasons.append(f"run {label} run.json has no persisted training config")
            config = {}
        ecology = config.get("ecology")
        if not isinstance(ecology, dict) or "baseline_zoo" not in ecology:
            provenance_reasons.append(f"run {label} persisted training config has no ecology.baseline_zoo")
            baseline_names = []
        else:
            baseline_names = ecology.get("baseline_zoo")
            if not isinstance(baseline_names, list):
                provenance_reasons.append(f"run {label} ecology.baseline_zoo is not a list")
                baseline_names = []
        for name in baseline_names:
            if isinstance(name, str):
                members.append({"kind": "baseline", "id": f"run-{label}-baseline:{name}",
                                "name": name})
            else:
                provenance_reasons.append(f"run {label} ecology.baseline_zoo contains a non-string entry")
        founder_cfg = config.get("founders", {})
        if not isinstance(founder_cfg, dict):
            provenance_reasons.append(f"run {label} persisted founders config is not an object")
            founder_cfg = {}
        directory_value = founder_cfg.get("directory")
        if directory_value is not None and not isinstance(directory_value, str):
            provenance_reasons.append(f"run {label} founders.directory is not a path string")
        if isinstance(directory_value, str) and directory_value.strip():
            founder_dir = Path(directory_value).expanduser()
            if not founder_dir.is_absolute():
                nearby = run_path / founder_dir
                founder_dir = nearby if nearby.exists() else founder_dir.resolve()
        else:
            founder_dir = Path(__file__).with_name("founders")
        for index, founder in enumerate(_read_training_founders(founder_dir, label,
                                                                 provenance_reasons)):
            phenotype = _phenotype_from_record(founder)
            if phenotype is None:
                continue
            members.append({
                "kind": "genome", "id": f"run-{label}-founder:{index}",
                "name": str(founder.get("name", f"founder-{index}")),
                "phenotype": _strategy_phenotype(phenotype),
                "load_noise": float(founder.get("load_noise", 0.0)),
            })
        sources.append(f"run {label} founder directory {founder_dir}")
        fossil_path = run_path / "fossils.jsonl"
        if fossil_path.is_file():
            try:
                fossil_records = _fossil_records(run_path)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                fossil_records = []
                provenance_reasons.append(f"run {label} fossil archive cannot be read ({fossil_path}): {exc}")
            for index, record in enumerate(fossil_records):
                phenotype = _phenotype_from_record(record)
                if phenotype is None:
                    continue
                members.append({
                    "kind": "genome", "id": f"run-{label}-fossil:{record.get('id', index)}",
                    "name": str(record.get("name", record.get("id", f"fossil-{index}"))),
                    "phenotype": _strategy_phenotype(phenotype),
                    "load_noise": float(record.get("load_noise", 0.0)),
                })
            sources.append(f"run {label} complete fossil archive")
    return members, sources, not provenance_reasons, provenance_reasons


def _behaviour_probe_holes() -> tuple[tuple[int, int], ...]:
    """One canonical suited and offsuit representative for every hand class."""
    holes = []
    for high in range(12, -1, -1):
        holes.append((high, 13 + high))
        for low in range(high):
            holes.append((high, low))
            holes.append((high, 13 + low))
    return tuple(holes)


def _behaviour_probe_observation(hole: tuple[int, int], position: str,
                                 facing_raise: bool, stack_bb: float,
                                 probe_index: int) -> dict[str, Any]:
    table_positions = ("UTG", "MP", "CO", "BTN", "SB", "BB")
    hero_seat = table_positions.index(position)
    hero_id = "probe-hero"
    contributions = [0.0] * len(table_positions)
    contributions[table_positions.index("SB")] = 0.5
    contributions[table_positions.index("BB")] = 1.0
    raiser_seat = (hero_seat + 1) % len(table_positions)
    if facing_raise:
        contributions[raiser_seat] = 3.0
        current_bet = 3.0
        last_bet_size = 2.0
        action_history = [{
            "street": "preflop", "seat_id": f"probe-seat-{raiser_seat}",
            "position": table_positions[raiser_seat], "action": "raise",
            "current_bet": 3.0, "paid": 3.0,
        }]
    else:
        current_bet = 1.0
        last_bet_size = 1.0
        action_history = []
    hero_contribution = contributions[hero_seat]
    players = [{
        "id": hero_id if seat == hero_seat else f"probe-seat-{seat}",
        "position": table_positions[seat], "stack": max(0.0, stack_bb - amount),
        "stack_start": stack_bb, "in_hand": True, "all_in": False,
        "contribution": amount, "round_contribution": amount,
    } for seat, amount in enumerate(contributions)]
    if not facing_raise:
        action_history = []
    return {
        "seat": hero_seat, "seat_id": hero_id, "table_size": 6,
        "position": position, "street": "preflop", "hole": hole, "board": (),
        "pot": sum(contributions), "call_amount": max(0.0, current_bet - hero_contribution),
        "stack": max(0.0, stack_bb - hero_contribution), "stack_start": stack_bb,
        "round_contribution": hero_contribution,
        "total_contribution": hero_contribution, "current_bet": current_bet,
        "min_raise_to": current_bet + last_bet_size,
        "max_raise_to": hero_contribution + max(0.0, stack_bb - hero_contribution),
        "min_raise_size": last_bet_size, "last_bet_size": last_bet_size,
        "can_raise": stack_bb - hero_contribution > current_bet - hero_contribution,
        "players": players, "active_opponents": 5, "players_to_act": 5,
        "action_history": action_history,
        "preflop_aggressor_id": (f"probe-seat-{raiser_seat}" if facing_raise else None),
        "opponent_stats": {}, "rng": random.Random(f"evopoker-behavior-probe-v1:{probe_index}"),
    }


def _behaviour_fingerprint(policy_spec: dict[str, Any], stack_bb: float) -> dict[str, float]:
    policy = _build_policy(policy_spec)
    holes = _behaviour_probe_holes()
    positions = ("UTG", "MP", "CO", "BTN", "SB", "BB")
    opportunities = vpip = pfr = open_limp = open_limp_opportunities = 0
    probe_index = 0
    aggressive = {"raise", "bet", "all_in", "jam"}
    for hole in holes:
        for position in positions:
            for facing_raise in (False, True):
                observation = _behaviour_probe_observation(
                    hole, position, facing_raise, stack_bb, probe_index)
                decision = policy.decide(observation)
                action = str(decision.get("action", "fold"))
                opportunities += 1
                entered = action in aggressive or action == "call"
                vpip += int(entered)
                pfr += int(action in aggressive)
                if not facing_raise and observation["call_amount"] > 0.0:
                    open_limp_opportunities += 1
                    open_limp += int(action == "call")
                probe_index += 1
    return {
        "vpip": vpip / opportunities if opportunities else 0.0,
        "pfr": pfr / opportunities if opportunities else 0.0,
        "open_limp_rate": (open_limp / open_limp_opportunities
                            if open_limp_opportunities else 0.0),
    }


def _behavioural_fingerprints(unseen: list[dict[str, Any]],
                              training_members: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare unseen group action rates with the training baseline zoo."""
    baseline_specs = {}
    for spec in training_members:
        name = str(spec.get("name", ""))
        if spec.get("kind") == "baseline" and name in BASELINE_NAMES:
            baseline_specs.setdefault(name, {"kind": "baseline", "name": name, "id": f"probe:{name}"})
    baseline_rows = [{
        "name": name, "stack_bb": stack_bb,
        "fingerprint": _behaviour_fingerprint(spec, stack_bb),
    } for name, spec in sorted(baseline_specs.items()) for stack_bb in (100.0, 40.0)]
    cache: dict[tuple[str, str, float], dict[str, float]] = {}

    def fingerprint(spec: dict[str, Any], stack_bb: float) -> dict[str, float]:
        cache_key = (str(spec.get("kind")), str(spec.get("id", spec.get("name", ""))), stack_bb)
        if cache_key not in cache:
            cache[cache_key] = _behaviour_fingerprint(spec, stack_bb)
        return cache[cache_key]

    unseen_rows = []
    for group_spec in unseen:
        group_name = str(group_spec.get("benchmark_group", group_spec.get("name", "unseen")))
        stack_bb = float(group_spec.get("stack_bb", 100.0))
        member_specs = (group_spec.get("opponents", ())
                        if group_spec.get("kind") == "lineup" else (group_spec,))
        member_values = [fingerprint(member, stack_bb) for member in member_specs]
        if not member_values:
            continue
        profile = {
            key: sum(row[key] for row in member_values) / len(member_values)
            for key in ("vpip", "pfr", "open_limp_rate")
        }
        distances = []
        for baseline_row in baseline_rows:
            if float(baseline_row["stack_bb"]) != stack_bb:
                continue
            name = baseline_row["name"]
            baseline = baseline_row["fingerprint"]
            distance = math.sqrt(sum((profile[key] - baseline[key]) ** 2
                                     for key in profile))
            distances.append((distance, name))
        nearest_distance, nearest_name = min(distances) if distances else (None, None)
        unseen_rows.append({
            "group": group_name,
            "fingerprint": profile,
            "member_fingerprints": [
                {"name": str(member.get("name", member.get("id", "member"))),
                 "fingerprint": value}
                for member, value in zip(member_specs, member_values)
            ] if group_spec.get("kind") == "lineup" else [],
            "nearest_training_baseline": nearest_name,
            "nearest_baseline_stack_bb": stack_bb if nearest_name is not None else None,
            "nearest_baseline_euclidean_distance": nearest_distance,
        })
    return {
        "probe_set": {
            "version": "evopoker-preflop-behaviour-probe-v1",
            "starting_hand_classes": len(_behaviour_probe_holes()),
            "positions": ["UTG", "MP", "CO", "BTN", "SB", "BB"],
            "contexts": ["unopened", "facing_raise"],
            "decisions_per_policy": len(_behaviour_probe_holes()) * 6 * 2,
            "fingerprints": "VPIP, PFR, and open-limp rate (call frequency when unopened with a price)",
            "distance": "Euclidean distance across VPIP, PFR, and open_limp_rate",
        },
        "training_baselines": baseline_rows,
        "unseen_groups": unseen_rows,
    }


def _rank_panel_session_results(benchmark: dict[str, Any], panel: str) -> list[dict[str, Any]]:
    if panel not in {"unseen", "common", "both"}:
        raise ValueError("rank panel must be unseen, common, or both")
    results = []
    for session in benchmark.get("session_results", []):
        group_values = session.get("by_opponent_group", {})
        common = [float(value) for group, value in group_values.items()
                  if group.startswith("common /")]
        unseen = [float(value) for group, value in group_values.items()
                  if group.startswith("unseen /")]
        if panel in {"common", "both"} and not common:
            raise ValueError("ranking requires common-panel session results")
        if panel in {"unseen", "both"} and not unseen:
            raise ValueError("ranking requires unseen-panel session results")
        common_mean = sum(common) / len(common) if common else None
        unseen_mean = sum(unseen) / len(unseen) if unseen else None
        unseen_ranking_mean = (sum(max(-UNSEEN_RANKING_GROUP_CAP_BB_PER_100,
                                        min(UNSEEN_RANKING_GROUP_CAP_BB_PER_100, value))
                                    for value in unseen) / len(unseen)
                                if unseen else None)
        if panel == "common":
            score = common_mean
        elif panel == "unseen":
            score = unseen_ranking_mean
        else:
            score = (float(common_mean) + float(unseen_ranking_mean)) / 2.0
        results.append({
            "start_deal": int(session["start_deal"]),
            "deal_count": int(session["deal_count"]),
            "bb_per_100": float(score),
            "common_bb_per_100": common_mean,
            "unseen_bb_per_100": unseen_mean,
            "unseen_ranking_bb_per_100": unseen_ranking_mean,
        })
    if not results:
        raise ValueError("ranking requires benchmark session-level results")
    return results


def _summarize_session_scores(values: list[tuple[float, int]]) -> dict[str, Any]:
    deal_count = sum(max(1, int(weight)) for _value, weight in values)
    return _benchmark_summary([
        (float(value) / 100.0, max(1, int(weight))) for value, weight in values
    ], deal_count)


def _rank_panel_summary(benchmark: dict[str, Any], panel: str) -> dict[str, Any]:
    sessions = _rank_panel_session_results(benchmark, panel)
    summary = _summarize_session_scores([
        (session["bb_per_100"], session["deal_count"]) for session in sessions
    ])
    result = {**summary, "rank_panel": panel, "session_results": sessions}
    if panel in {"unseen", "both"}:
        result["group_standard_errors_bb_per_100"] = _rank_panel_group_standard_errors(benchmark)
    return result


def _rank_panel_group_standard_errors(benchmark: dict[str, Any]) -> dict[str, float | None]:
    """Return weighted session-level standard errors for raw unseen group values."""
    grouped: dict[str, list[tuple[float, int]]] = {}
    for session in benchmark.get("session_results", []):
        deals = max(1, int(session.get("deal_count", 1)))
        for group, value in session.get("by_opponent_group", {}).items():
            if group.startswith("unseen /"):
                grouped.setdefault(group, []).append((float(value), deals))
    standard_errors: dict[str, float | None] = {}
    for group, samples in sorted(grouped.items()):
        count = len(samples)
        if count < 2:
            standard_errors[group] = None
            continue
        total_weight = sum(weight for _value, weight in samples)
        mean = sum(value * weight for value, weight in samples) / total_weight
        residuals = sum((weight * (value - mean)) ** 2 for value, weight in samples)
        standard_errors[group] = math.sqrt(
            count / (count - 1) * residuals / total_weight**2)
    return standard_errors


_T_CRITICAL_95_DF_1_TO_30 = {
    1: math.inf, 2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582,
    6: 2.446912, 7: 2.364624, 8: 2.306004, 9: 2.262157, 10: 2.228139,
    11: 2.200985, 12: 2.178813, 13: 2.160369, 14: 2.144787, 15: 2.131450,
    16: 2.119905, 17: 2.109816, 18: 2.100922, 19: 2.093024, 20: 2.085963,
    21: 2.079614, 22: 2.073873, 23: 2.068658, 24: 2.063899, 25: 2.059539,
    26: 2.055529, 27: 2.051831, 28: 2.048407, 29: 2.045230, 30: 2.042272,
}


def _student_t_critical_95(degrees_of_freedom: int) -> float:
    """Two-sided 95% Student-t quantile, table values plus Cornish-Fisher tail."""
    df = min(200, max(1, int(degrees_of_freedom)))
    if df <= 30:
        return _T_CRITICAL_95_DF_1_TO_30[df]
    z = 1.959963984540054
    inverse = 1.0 / df
    z2 = z * z
    return (z
            + (z * z2 + z) * inverse / 4.0
            + (5.0 * z * z2 * z2 + 16.0 * z * z2 + 3.0 * z) * inverse**2 / 96.0
            + (3.0 * z * z2**3 + 19.0 * z * z2**2
               + 17.0 * z * z2 - 15.0 * z) * inverse**3 / 384.0)


def _paired_difference_ci(differences: list[float],
                          weights: list[int] | None = None) -> dict[str, Any]:
    """Student-t 95% interval over independent session-level paired gaps."""
    if not differences:
        raise ValueError("paired difference CI requires at least one session")
    values = [float(value) for value in differences]
    count = len(values)
    session_weights = ([1] * count if weights is None
                       else [max(1, int(weight)) for weight in weights])
    if len(session_weights) != count:
        raise ValueError("paired difference weights must match the session count")
    total_weight = sum(session_weights)
    mean = sum(value * weight for value, weight in zip(values, session_weights)) / total_weight
    if count >= MIN_CI_SESSIONS:
        weighted_residuals = sum((weight * (value - mean)) ** 2
                                 for value, weight in zip(values, session_weights))
        standard_error = (count / (count - 1) * weighted_residuals / total_weight**2) ** 0.5
        critical_value = _student_t_critical_95(count - 1)
        ci95 = critical_value * standard_error
        lower = mean - ci95
        upper = mean + ci95
        includes_zero = lower <= 0.0 <= upper
        status = "estimated"
    else:
        standard_error = critical_value = ci95 = lower = upper = None
        includes_zero = None
        status = f"unavailable_fewer_than_{MIN_CI_SESSIONS}_sessions"
    return {
        "mean_bb_per_100": mean, "ci95": ci95,
        "ci95_lower": lower, "ci95_upper": upper,
        "standard_error_bb_per_100": standard_error,
        "t_critical_95": critical_value,
        "sessions": count, "ci95_status": status,
        "ci_includes_zero": includes_zero,
        "leader_ahead_on_these_deals": mean > 0.0,
    }


def _paired_rank_gap(leader: dict[str, Any], challenger: dict[str, Any],
                     panel: str) -> dict[str, Any]:
    leader_sessions = _rank_panel_session_results(leader["benchmark"], panel)
    challenger_sessions = _rank_panel_session_results(challenger["benchmark"], panel)
    if leader["benchmark"].get("seed_domain") != challenger["benchmark"].get("seed_domain"):
        raise ValueError("paired stage-two finalists must use the same deal seed domain")
    leader_keys = [(row["start_deal"], row["deal_count"]) for row in leader_sessions]
    challenger_keys = [(row["start_deal"], row["deal_count"]) for row in challenger_sessions]
    if leader_keys != challenger_keys:
        raise ValueError("paired stage-two finalists do not share identical deal sessions")
    differences = [left["bb_per_100"] - right["bb_per_100"]
                   for left, right in zip(leader_sessions, challenger_sessions)]
    weights = [left["deal_count"] for left in leader_sessions]
    summary = _paired_difference_ci(differences, weights)
    return {
        "leader_id": leader["id"], "leader_name": leader["name"],
        "challenger_id": challenger["id"], "challenger_name": challenger["name"],
        "rank_panel": panel, **summary,
        "interpretation": "leader ahead on these deals" if summary["leader_ahead_on_these_deals"]
        else "leader behind on these deals",
        "status": STAGE2_GAP_CAVEAT,
        "session_results": [{
            "start_deal": left["start_deal"], "deal_count": left["deal_count"],
            "leader_bb_per_100": left["bb_per_100"],
            "challenger_bb_per_100": right["bb_per_100"],
            "difference_bb_per_100": difference,
        } for left, right, difference in zip(leader_sessions, challenger_sessions, differences)],
    }


def _filtered_panel_benchmark(benchmark: dict[str, Any], prefix: str,
                              panel_metric: dict[str, Any]) -> dict[str, Any]:
    """Keep the standard benchmark result shape for a reported panel diagnostic."""
    groups = {name: metric for name, metric in benchmark.get("by_opponent_group", {}).items()
              if name.startswith(prefix)}
    sessions = [{
        "start_deal": row["start_deal"], "deal_count": row["deal_count"],
        "by_opponent_group": {
            name: value for name, value in row.get("by_opponent_group", {}).items()
            if name.startswith(prefix)
        },
    } for row in benchmark.get("session_results", [])]
    return {
        **benchmark,
        "bb_per_100": panel_metric["bb_per_100"],
        "ci95": panel_metric["ci95"],
        "deals": panel_metric["deals"],
        "sessions": panel_metric["sessions"],
        "win_rate": panel_metric["win_rate"],
        "ci95_status": panel_metric["ci95_status"],
        "by_opponent_group": groups,
        "session_results": sessions,
        "rank_panel": panel_metric["rank_panel"],
    }


def _run_champion_playoff(args: argparse.Namespace) -> int:
    run_paths = [Path(value).expanduser().resolve() for value in args.runs]
    if not all(path.is_dir() for path in run_paths):
        raise ValueError("each --runs path must identify an existing run directory")
    held_out_verified = _require_different_runs(
        run_paths[0], run_paths[1], other_label="RUN_B", candidate_label="RUN_A",
        allow_unverified=args.allow_unverified_heldout)
    labels = ("A", "B")
    pools = []
    candidates: list[dict[str, Any]] = []
    for label, run_path in zip(labels, run_paths):
        pool = _champion_candidate_pool(
            _fossil_records(run_path), run_path,
            limit=args.pool_size, generation_bin_size=args.generation_bin_size)
        if not pool:
            raise ValueError(f"no eligible stratified fossils found in run {run_path}")
        pools.append(pool)
        candidates.extend(_playoff_candidate(entry, label, run_path) for entry in pool)

    if args.stage2_finalists < 1:
        raise ValueError("--stage2-finalists must be positive")
    if min(args.stage1_deal_sets, args.stage2_deal_sets, args.stage3_deal_sets) < 1:
        raise ValueError("playoff stage deal-set budgets must be positive")
    if min(args.stage1_session_hands, args.stage2_session_hands,
           args.stage3_session_hands) < 1:
        raise ValueError("playoff session hand counts must be positive")

    baseline_opponents = [
        {"kind": "baseline", "id": f"common-baseline:{name}", "name": name,
         "benchmark_group": f"common / baseline zoo / {name}"}
        for name in BASELINE_NAMES
    ]
    playoff_founder_dir = Path(args.founders_dir).expanduser().resolve()
    common_founder_provenance_reasons: list[str] = []
    founder_records = _read_training_founders(
        playoff_founder_dir, "playoff common", common_founder_provenance_reasons)
    founders = []
    for founder_index, founder in enumerate(founder_records, 1):
        phenotype = _phenotype_from_record(founder)
        if phenotype is None:
            continue
        name = str(founder.get("name", f"founder-{founder_index}"))
        founders.append({
            "kind": "genome", "id": f"founder:{name}", "name": name,
            "phenotype": _strategy_phenotype(phenotype),
            "load_noise": float(founder.get("load_noise", 0.0)),
        })
    for founder_index, founder in enumerate(founders, 1):
        founder["benchmark_group"] = (
            f"common / LLM founder / {founder['name']} [{founder_index}]")
    common_opponents = baseline_opponents + founders
    if not common_opponents:
        raise ValueError("no common baseline or founder opponents found")
    if args.rank_panel not in {"unseen", "common", "both"}:
        raise ValueError("--rank-panel must be unseen, common, or both")
    unseen_opponents, unseen_provenance = unseen_panel()
    training_members, training_sources, provenance_complete, provenance_reasons = (
        _training_panel_members(run_paths, common_opponents))
    if common_founder_provenance_reasons:
        provenance_complete = False
        provenance_reasons = common_founder_provenance_reasons + provenance_reasons
    training_sources.append(f"playoff common founder directory {playoff_founder_dir}")
    _assert_unseen_panel_disjoint(unseen_opponents, training_members)
    unseen_provenance["identity_disjoint_from_training_panel"] = True
    unseen_provenance["provenance_complete"] = provenance_complete
    unseen_provenance["provenance_incomplete_reasons"] = provenance_reasons
    unseen_provenance["disjoint_check"] = (
        "policy identity hashes, genome hashes, registered baseline names, and policy labels")
    unseen_provenance["training_panel_sources"] = training_sources
    unseen_provenance["training_panel_member_count_checked"] = len(training_members)
    unseen_provenance["behavioural_fingerprints"] = _behavioural_fingerprints(
        unseen_opponents, training_members)
    ranking_opponents = common_opponents + unseen_opponents
    stage1_opponents = {
        "common": common_opponents,
        "unseen": unseen_opponents,
        "both": ranking_opponents,
    }[args.rank_panel]

    stage1_rows = []
    for candidate in candidates:
        result = run_benchmark(
            candidate, stage1_opponents, args.stage1_deal_sets,
            "playoff-stage1-v1", args.workers,
            session_hands=args.stage1_session_hands)
        rank_metric = _rank_panel_summary(result, args.rank_panel)
        stage1_rows.append({**candidate, "benchmark": result,
                            "panel_metrics": {args.rank_panel: rank_metric},
                            "rank_metric": rank_metric})
    stage1_rows.sort(key=lambda row: (-float(row["rank_metric"]["bb_per_100"]), row["id"]))
    for rank, row in enumerate(stage1_rows, 1):
        row["stage1_rank"] = rank

    finalist_count = min(args.stage2_finalists, len(stage1_rows))
    stage2_rows = []
    for row in stage1_rows[:finalist_count]:
        candidate = {key: row[key] for key in (
            "kind", "id", "name", "phenotype", "load_noise")}
        result = run_benchmark(
            candidate, ranking_opponents, args.stage2_deal_sets,
            "playoff-stage2-v1", args.workers,
            session_hands=args.stage2_session_hands)
        panels = {name: _rank_panel_summary(result, name)
                  for name in ("common", "unseen", "both")}
        stage2_rows.append({key: value for key, value in row.items()
                            if key != "benchmark"} | {
                                "benchmark": result,
                                "panel_metrics": panels,
                                "rank_metric": panels[args.rank_panel],
                            })
    stage2_rows.sort(key=lambda row: (-float(row["rank_metric"]["bb_per_100"]), row["id"]))
    for rank, row in enumerate(stage2_rows, 1):
        row["stage2_rank"] = rank
    winner = stage2_rows[0]
    stage2_paired_gaps = [
        _paired_rank_gap(winner, challenger, args.rank_panel)
        for challenger in stage2_rows[1:4]
    ]
    winner_candidate = {key: winner[key] for key in (
        "kind", "id", "name", "phenotype", "load_noise")}

    opposite_run = (run_paths[1] if winner["source_run_label"] == "A" else run_paths[0])
    heldout_provenance = "held-out / opposite-run" if held_out_verified else "unverified held-out / opposite-run"
    opposite_fossils = _load_fossils(opposite_run, provenance=heldout_provenance,
                                     limit=MAX_HELD_OUT_FOSSILS)
    if not opposite_fossils:
        raise ValueError(f"no usable opposite-run fossils found in {opposite_run}")
    aggressive_opponents = [
        {"kind": "baseline", "id": f"aggressive:{name}", "name": name}
        for name in ("tag", "lag", "maniac", "limp-punisher")
    ]
    if any(name not in BASELINE_NAMES for name in ("tag", "lag", "maniac", "limp-punisher")):
        raise ValueError("aggressive mixed table baseline is not registered")

    stage3_evaluation = run_benchmark(
        winner_candidate, ranking_opponents, args.stage3_deal_sets,
        "playoff-stage3-v1", args.workers,
        session_hands=args.stage3_session_hands)
    stage3_panels = {name: _rank_panel_summary(stage3_evaluation, name)
                     for name in ("common", "unseen", "both")}
    stage3_rank_metric = stage3_panels[args.rank_panel]
    stage3_common_diagnostic = _filtered_panel_benchmark(
        stage3_evaluation, "common /", stage3_panels["common"])
    stage3_unseen_diagnostic = _filtered_panel_benchmark(
        stage3_evaluation, "unseen /", stage3_panels["unseen"])
    stage3_heldout = run_benchmark(
        winner_candidate, opposite_fossils, args.stage3_deal_sets,
        "playoff-stage3-v1", args.workers,
        session_hands=args.stage3_session_hands)
    stage3_aggressive = run_mixed_table_benchmark(
        winner_candidate, aggressive_opponents, args.stage3_deal_sets,
        "playoff-stage3-v1", args.workers,
        session_hands=args.stage3_session_hands)

    stage3_group_names = stage3_evaluation.get("by_opponent_group", {})
    common_group_count = sum(group.startswith("common /") for group in stage3_group_names)
    unseen_group_count = sum(group.startswith("unseen /") for group in stage3_group_names)
    heldout_group_count = len(stage3_heldout.get("by_opponent_group", {}))
    baseline_group_count = sum(group.startswith("common / baseline zoo /")
                               for group in stage3_group_names)
    founder_group_count = sum(group.startswith("common / LLM founder /")
                              for group in stage3_group_names)
    table_hands = {
        "stage1_common_panel": (len(candidates) * args.stage1_deal_sets
                                * BENCHMARK_TABLE_SIZE * common_group_count
                                if args.rank_panel in {"common", "both"} else 0),
        "stage1_unseen_panel": (len(candidates) * args.stage1_deal_sets
                                * BENCHMARK_TABLE_SIZE * unseen_group_count
                                if args.rank_panel in {"unseen", "both"} else 0),
        "stage2_common_panel": len(stage2_rows) * args.stage2_deal_sets
                              * BENCHMARK_TABLE_SIZE * common_group_count,
        "stage2_unseen_panel": len(stage2_rows) * args.stage2_deal_sets
                              * BENCHMARK_TABLE_SIZE * unseen_group_count,
        "stage3_common_panel": args.stage3_deal_sets * BENCHMARK_TABLE_SIZE * common_group_count,
        "stage3_unseen_panel": args.stage3_deal_sets * BENCHMARK_TABLE_SIZE * unseen_group_count,
        "stage3_opposite_run_fossils": args.stage3_deal_sets * BENCHMARK_TABLE_SIZE * heldout_group_count,
        "stage3_aggressive_mixed_table": args.stage3_deal_sets
                                         * (len(aggressive_opponents) + 1),
    }
    table_hands["total"] = sum(table_hands.values())
    estimated_minutes = table_hands["total"] / 250.0 / 60.0

    if not args.out:
        raise ValueError("--out is required with --runs so the report does not overwrite either run")
    output_dir = Path(args.out).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    pool_metadata = [{key: candidate[key] for key in (
        "id", "name", "source_run_label", "source_run", "source_fossil_id",
        "generation", "generation_bin_start", "era", "phenotype_hash",
        "fitness_score", "fitness_score_source", "hands", "load_noise", "pool_reason")}
        for candidate in candidates]
    rank_explanation = {
        "both": ("equal-weight mean of the common-panel group mean and unseen-panel group mean; "
                 "unseen groups are clipped to ±500 bb/100 for ranking"),
        "common": "equal-weight mean across common baseline and founder groups",
        "unseen": ("equal-weight mean across unseen policy-family and mixed-lineup groups; "
                   "each unseen group is clipped to ±500 bb/100 for ranking"),
    }[args.rank_panel]
    payload = {
        "mode": "two_run_staged_playoff",
        "runs": [{"label": label, "path": str(path), "pool_size": len(pool)}
                 for label, path, pool in zip(labels, run_paths, pools)],
        "held_out_provenance": "verified" if held_out_verified else "unverified",
        "rank_panel": args.rank_panel,
        "rank_panel_aggregation": rank_explanation,
        "group_weighting": {
            "default": "equal weight per opponent group within each panel",
            "unseen_ranking_group_cap_bb_per_100": UNSEEN_RANKING_GROUP_CAP_BB_PER_100,
            "raw_group_values_reported": True,
        },
        "common_opponent_count": common_group_count,
        "common_baseline_count": baseline_group_count,
        "common_founder_count": founder_group_count,
        "unseen_opponent_count": unseen_group_count,
        "opposite_run_fossil_count": heldout_group_count,
        "opposite_run_fossil_limit": MAX_HELD_OUT_FOSSILS,
        "unseen_panel": unseen_provenance,
        "pool_size_per_run": args.pool_size,
        "candidate_count": len(candidates),
        "stage2_finalist_count": len(stage2_rows),
        "stage_budgets": {
            "stage1_deal_sets": args.stage1_deal_sets,
            "stage2_deal_sets": args.stage2_deal_sets,
            "stage3_deal_sets": args.stage3_deal_sets,
            "stage1_session_hands": args.stage1_session_hands,
            "stage2_session_hands": args.stage2_session_hands,
            "stage3_session_hands": args.stage3_session_hands,
        },
        "seed_domains": {
            "stage1": "playoff-stage1-v1",
            "stage2": "playoff-stage2-v1",
            "stage3": "playoff-stage3-v1",
        },
        "selection_method": (
            f"stage 1 screens under --rank-panel {args.rank_panel} using {rank_explanation}; "
            f"stage 2 selects the highest bb/100 under --rank-panel {args.rank_panel}; "
            "stage two uses shared deal sessions for every finalist"),
        "selected_id": winner["id"],
        "selected_name": winner["name"],
        "selected_run_label": winner["source_run_label"],
        "selected_run": winner["source_run"],
        "selected_source_fossil_id": winner["source_fossil_id"],
        "stage1_pool": pool_metadata,
        "stage1_table": stage1_rows,
        "stage2_table": stage2_rows,
        "stage2_paired_gaps": stage2_paired_gaps,
        "stage3": {
            "candidate_id": winner["id"],
            "rank_panel": args.rank_panel,
            "rank_metric": stage3_rank_metric,
            "panel_metrics": stage3_panels,
            "benchmark": stage3_evaluation,
            "common_baseline_founder": stage3_common_diagnostic,
            "unseen_policy_panel": stage3_unseen_diagnostic,
            "opposite_run_fossils": stage3_heldout,
            "aggressive_mixed_table": stage3_aggressive,
        },
        "estimated_table_hands": table_hands,
        "estimated_minutes_at_250_hands_per_second": estimated_minutes,
    }
    json_path = output_dir / "champion.json"
    markdown_path = output_dir / "champion.md"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")

    stage1_table = _playoff_metric_table(stage1_rows, "rank_metric")
    stage2_table = _playoff_metric_table(stage2_rows, "rank_metric")

    def matchup_table(rows: list[dict[str, Any]], prefix: str, title: str) -> list[str]:
        show_standard_error = prefix.startswith("unseen /")
        if show_standard_error:
            table = [f"| Stage-two finalist | {title} opponent group | bb/100 | SE | 95% CI | Win rate |",
                     "|---|---|---:|---:|---:|---:|"]
        else:
            table = [f"| Stage-two finalist | {title} opponent group | bb/100 | 95% CI | Win rate |",
                     "|---|---|---:|---:|---:|"]
        for row in rows:
            for group, metric in row["benchmark"].get("by_opponent_group", {}).items():
                if not group.startswith(prefix):
                    continue
                ci = "unavailable" if metric.get("ci95") is None else f"±{metric['ci95']:.2f}"
                if show_standard_error:
                    standard_error = row["panel_metrics"]["unseen"][
                        "group_standard_errors_bb_per_100"].get(group)
                    se_text = "unavailable" if standard_error is None else f"{standard_error:.2f}"
                    table.append(f"| {row['name']} (`{row['id']}`) | {group} "
                                 f"| {metric['bb_per_100']:.2f} | {se_text} | {ci} "
                                 f"| {metric['win_rate']:.1%} |")
                else:
                    table.append(f"| {row['name']} (`{row['id']}`) | {group} "
                                 f"| {metric['bb_per_100']:.2f} | {ci} | {metric['win_rate']:.1%} |")
        return table

    common_matchups = matchup_table(stage2_rows, "common /", "common panel")
    unseen_matchups = matchup_table(stage2_rows, "unseen /", "unseen panel")
    gap_table = ["| Leader minus finalist | Paired gap (bb/100) | 95% CI | Interpretation |",
                 "|---|---:|---:|---|"]
    for gap in stage2_paired_gaps:
        if gap["ci95"] is None:
            ci_text = "unavailable"
            interpretation = ("leader ahead on these deals" if gap["leader_ahead_on_these_deals"]
                              else "leader behind on these deals")
        else:
            ci_text = f"[{gap['ci95_lower']:.2f}, {gap['ci95_upper']:.2f}]"
            lead = ("leader ahead on these deals" if gap["leader_ahead_on_these_deals"]
                    else "leader behind on these deals")
            interpretation = f"{lead}; 95% interval includes zero: {gap['ci_includes_zero']}"
        gap_table.append(
            f"| {gap['challenger_name']} (`{gap['challenger_id']}`) | "
            f"{gap['mean_bb_per_100']:.2f} | {ci_text} | {interpretation} |")

    def metric_line(label: str, metric: dict[str, Any]) -> str:
        ci = "unavailable" if metric.get("ci95") is None else f"±{metric['ci95']:.2f}"
        return (f"{label}: {metric['bb_per_100']:.2f} bb/100, 95% CI {ci}, "
                f"win rate {metric['win_rate']:.1%}, {metric['sessions']} sessions.")

    final_common = ["| Common baseline/founder group | bb/100 | 95% CI | Win rate |",
                    "|---|---:|---:|---:|"]
    for group, metric in stage3_evaluation.get("by_opponent_group", {}).items():
        if not group.startswith("common /"):
            continue
        ci = "unavailable" if metric.get("ci95") is None else f"±{metric['ci95']:.2f}"
        final_common.append(f"| {group} | {metric['bb_per_100']:.2f} | {ci} "
                            f"| {metric['win_rate']:.1%} |")
    final_unseen = ["| Unseen family/lineup group | bb/100 | SE | 95% CI | Win rate |",
                    "|---|---:|---:|---:|---:|"]
    for group, metric in stage3_evaluation.get("by_opponent_group", {}).items():
        if not group.startswith("unseen /"):
            continue
        ci = "unavailable" if metric.get("ci95") is None else f"±{metric['ci95']:.2f}"
        standard_error = stage3_panels["unseen"]["group_standard_errors_bb_per_100"].get(group)
        se_text = "unavailable" if standard_error is None else f"{standard_error:.2f}"
        final_unseen.append(f"| {group} | {metric['bb_per_100']:.2f} | {se_text} | {ci} "
                            f"| {metric['win_rate']:.1%} |")
    heldout_table = ["| Opposite-run fossil | bb/100 | 95% CI | Win rate |",
                     "|---|---:|---:|---:|"]
    for group, metric in stage3_heldout.get("by_opponent_group", {}).items():
        ci = "unavailable" if metric.get("ci95") is None else f"±{metric['ci95']:.2f}"
        heldout_table.append(f"| {group} | {metric['bb_per_100']:.2f} | {ci} "
                             f"| {metric['win_rate']:.1%} |")
    heldout_ci = ("unavailable" if stage3_heldout.get("ci95") is None
                  else f"±{stage3_heldout['ci95']:.2f}")
    mixed_ci = ("unavailable" if stage3_aggressive.get("ci95") is None
                else f"±{stage3_aggressive['ci95']:.2f}")
    provenance_rows = [
        f"| {member['name']} | {member.get('seed') if member.get('seed') is not None else 'checkpoint-fixed'} | {member['policy_version']} |"
        for member in unseen_provenance["families"]
    ]
    lineup_rows = [
        f"| {lineup['name']} ({lineup['stack_bb']:g}bb) | "
        f"{', '.join(lineup['members'])} | {', '.join(str(seed) if seed is not None else 'checkpoint-fixed' for seed in lineup['seeds'])} |"
        for lineup in unseen_provenance["lineups"]
    ]
    fingerprint_rows = unseen_provenance["behavioural_fingerprints"]
    training_fingerprint_table = [
        "| Training baseline | Stack | VPIP | PFR | Open-limp rate |",
        "|---|---:|---:|---:|---:|",
    ] + [
        f"| {row['name']} | {row['stack_bb']:g}bb | {row['fingerprint']['vpip']:.3f} | "
        f"{row['fingerprint']['pfr']:.3f} | {row['fingerprint']['open_limp_rate']:.3f} |"
        for row in fingerprint_rows["training_baselines"]
    ]
    unseen_fingerprint_table = [
        "| Unseen group | VPIP | PFR | Open-limp rate | Nearest training baseline | Euclidean distance |",
        "|---|---:|---:|---:|---|---:|",
    ] + [
        f"| {row['group']} | {row['fingerprint']['vpip']:.3f} | "
        f"{row['fingerprint']['pfr']:.3f} | {row['fingerprint']['open_limp_rate']:.3f} | "
        f"{row['nearest_training_baseline']} ({row['nearest_baseline_stack_bb']:g}bb) | "
        f"{row['nearest_baseline_euclidean_distance']:.3f} |"
        for row in fingerprint_rows["unseen_groups"]
    ]
    markdown = (
        "# Two-run poker champion playoff\n\n"
        f"Winner: **{winner['name']}** (`{winner['id']}`) from run **{winner['source_run_label']}**. "
        f"Stage 2 score: {winner['rank_metric']['bb_per_100']:.2f} bb/100 against the selected ranking panel.\n\n"
        f"Held-out provenance: **{'verified' if held_out_verified else 'UNVERIFIED'}**.\n\n"
        f"Ranking panel: **{args.rank_panel}** — {rank_explanation}. Stage 1 screens using that same panel. "
        "Panel groups receive equal weight by default; unseen group values are clipped to ±500 bb/100 "
        "for ranking, and their raw values remain in the report. The common baseline/founder panel remains "
        "a diagnostic when ranking on unseen.\n\n"
        f"Stage 1 screened {len(candidates)} candidates on {args.stage1_deal_sets} shared deal sets. "
        f"Stage 2 advanced {len(stage2_rows)} candidates to {args.stage2_deal_sets} new shared deal sets. "
        f"Stage 3 independently estimated the winner on {args.stage3_deal_sets} fresh sets in `playoff-stage3-v1`.\n\n"
        f"Estimated cost at 250 table hands/second: {table_hands['total']:,} hands, "
        f"about {estimated_minutes:.1f} minutes for this pool and panel.\n\n"
        "## Unseen panel provenance\n\n"
        f"Version `{unseen_provenance['version']}`; seed domain `{unseen_provenance['seed_domain']}`; "
        "fixed stack depths 100bb and 40bb. Hand-coded policy families are not registered in `BASELINE_NAMES`, "
        "so training cannot sample them. The saved bot is the repository's independent checksummed Ivey transfer "
        "checkpoint adapted in process. Policy identity, genome-hash, baseline-name, and label checks were "
        f"{'disjoint' if unseen_provenance['identity_disjoint_from_training_panel'] else 'not disjoint'} "
        f"against {unseen_provenance['training_panel_member_count_checked']} readable training-panel members "
        f"(sources: {', '.join(unseen_provenance['training_panel_sources'])}). "
        f"Training provenance complete: **{str(provenance_complete).lower()}**.\n\n"
        + ("Provenance gaps: " + "; ".join(provenance_reasons) + ".\n\n"
           if provenance_reasons else "")
        + "| Policy family | Seed | Version |\n|---|---:|---|\n"
        + "\n".join(provenance_rows) + "\n\n"
        "| Mixed lineup (stack) | Members | Seeds |\n|---|---|---|\n"
        + "\n".join(lineup_rows) + "\n\n"
        "## Behavioural fingerprints\n\n"
        f"Fixed probe `{fingerprint_rows['probe_set']['version']}`: "
        f"{fingerprint_rows['probe_set']['starting_hand_classes']} starting-hand classes, "
        f"{len(fingerprint_rows['probe_set']['positions'])} positions, and two preflop contexts. "
        "Open-limp rate is the call rate when the pot is unopened and a price is present. "
        "Nearest-baseline distance is Euclidean across VPIP, PFR, and open-limp rate.\n\n"
        + "\n".join(training_fingerprint_table) + "\n\n"
        + "\n".join(unseen_fingerprint_table) + "\n\n"
        "## Candidate pools\n\n"
        + "\n".join(stage1_table) + "\n\n"
        "## Stage 2 finalists\n\n"
        + "\n".join(stage2_table) + "\n\n"
        "## Stage 2 paired gaps\n\n"
        f"These are {STAGE2_GAP_CAVEAT}. Positive values favor the stage-two leader. "
        "The Student-t intervals use session-level candidate differences.\n\n"
        + "\n".join(gap_table) + "\n\n"
        "## Stage 2 common-panel diagnostic\n\n"
        + "\n".join(common_matchups) + "\n\n"
        "## Stage 2 unseen-panel ranking inputs\n\n"
        + "\n".join(unseen_matchups) + "\n\n"
        "## Winner: stage 3 selected ranking panel\n\n"
        + metric_line("Aggregate", stage3_rank_metric) + "\n\n"
        "## Winner: stage 3 common-panel diagnostic\n\n"
        + metric_line("Aggregate", stage3_panels["common"]) + "\n\n"
        + "\n".join(final_common) + "\n\n"
        "## Winner: stage 3 unseen-panel diagnostic\n\n"
        + metric_line("Aggregate", stage3_panels["unseen"]) + "\n\n"
        + "\n".join(final_unseen) + "\n\n"
        "## Winner: opposite-run held-out fossils\n\n"
        f"Aggregate: {stage3_heldout['bb_per_100']:.2f} bb/100, 95% CI {heldout_ci}, "
        f"win rate {stage3_heldout['win_rate']:.1%}, {stage3_heldout['sessions']} sessions.\n\n"
        + "\n".join(heldout_table) + "\n\n"
        "## Winner: aggressive mixed table\n\n"
        f"Opponents: TAG, LAG, maniac, and limp-punisher. Result: "
        f"{stage3_aggressive['bb_per_100']:.2f} bb/100, 95% CI {mixed_ci}, "
        f"win rate {stage3_aggressive['win_rate']:.1%}.\n\n"
        "## Estimated table-hand budget\n\n"
        "| Stage | Table hands |\n|---|---:|\n"
        + "\n".join(f"| {name.replace('_', ' ')} | {count:,} |"
                    for name, count in table_hands.items()) + "\n"
    )
    markdown_path.write_text(markdown, encoding="utf-8")
    print(f"Selected {winner['name']} ({winner['id']}) from run {winner['source_run_label']}")
    print(f"Wrote {json_path} and {markdown_path}")
    return 0


def champion_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evopoker champion",
                                     description="Benchmark one run or run a staged two-run champion playoff")
    parser.add_argument("--runs", nargs=2, metavar=("RUN_A", "RUN_B"),
                        help="screen both fossil pools and select the winner in a staged playoff")
    parser.add_argument("--run", default=None,
                        help="single-run mode: candidate directory containing fossils.jsonl")
    parser.add_argument("--shortlist", type=int, default=None,
                        help=f"number of validation leaders to re-estimate (default: {DEFAULT_CHAMPION_SHORTLIST})")
    parser.add_argument("--pool-size", type=int, default=CHAMPION_PLAYOFF_POOL_SIZE,
                        help=f"maximum era-stratified validation pool (default: {DEFAULT_CHAMPION_POOL_SIZE}, max 40)")
    parser.add_argument("--generation-bin-size", type=int, default=CHAMPION_GENERATION_BIN_SIZE,
                        help=f"generations per fitness stratum (default: {CHAMPION_GENERATION_BIN_SIZE})")
    parser.add_argument("--other-run", default=None,
                        help="single-run mode: different run used for held-out fossil opponents")
    parser.add_argument("--out", default=None,
                        help="output directory for champion.json and champion.md; required with --runs")
    parser.add_argument("--allow-unverified-heldout", action="store_true",
                        help="allow unknown held-out provenance and label the report unverified")
    parser.add_argument("--validation-deal-sets", "--shortlist-deal-sets",
                        dest="validation_deal_sets", type=int, default=None,
                        help=f"shared validation deals per candidate (default: {CHAMPION_DEFAULT_DEAL_SETS}; "
                             "six candidate hands per opponent group per deal set)")
    parser.add_argument("--final-deal-sets", type=int, default=None,
                        help=f"shared deals for each finalist's fresh estimate (default: {CHAMPION_FINAL_DEFAULT_DEAL_SETS})")
    parser.add_argument("--validation-session-hands", type=int,
                        default=None,
                        help="deal sets per independent validation session (default: 10)")
    parser.add_argument("--final-session-hands", type=int,
                        default=None,
                        help="deal sets per independent final session (default: 15)")
    parser.add_argument("--deal-sets", type=int, default=None,
                        help="use the same deal budget for validation and final estimates")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--founders-dir", default=str(Path(__file__).with_name("founders")))
    parser.add_argument("--stage2-finalists", type=int, default=None,
                        help=f"two-run playoff candidates advancing to stage 2 (default: {CHAMPION_PLAYOFF_FINALISTS})")
    parser.add_argument("--rank-panel", choices=("unseen", "common", "both"), default=None,
                        help=("ranking panel for stages 1, 2, and 3; both equally weights common and "
                              "unseen means after clipping unseen groups (default: both)"))
    parser.add_argument("--stage1-deal-sets", type=int, default=None,
                        help=f"paired stage 1 deal sets per candidate (default: {CHAMPION_PLAYOFF_STAGE1_DEAL_SETS})")
    parser.add_argument("--stage2-deal-sets", type=int, default=None,
                        help=f"fresh paired stage 2 deal sets per candidate (default: {CHAMPION_PLAYOFF_STAGE2_DEAL_SETS})")
    parser.add_argument("--stage3-deal-sets", type=int, default=None,
                        help=f"winner-only stage 3 deal sets (default: {CHAMPION_PLAYOFF_STAGE3_DEAL_SETS})")
    parser.add_argument("--stage1-session-hands", type=int, default=None)
    parser.add_argument("--stage2-session-hands", type=int, default=None)
    parser.add_argument("--stage3-session-hands", type=int, default=None)
    args = parser.parse_args(argv)
    if args.runs is not None:
        if args.run is not None or args.other_run is not None:
            parser.error("--runs cannot be combined with --run or --other-run")
        if args.out is None:
            parser.error("--out is required with --runs so reports do not overwrite either run")
        if args.deal_sets is not None or args.validation_deal_sets is not None or args.final_deal_sets is not None:
            parser.error("legacy single-run deal budgets cannot be combined with --runs")
        if (args.shortlist is not None or args.validation_session_hands is not None
                or args.final_session_hands is not None):
            parser.error("single-run shortlist and session options cannot be combined with --runs")
        try:
            args.rank_panel = "both" if args.rank_panel is None else args.rank_panel
            args.stage2_finalists = (CHAMPION_PLAYOFF_FINALISTS if args.stage2_finalists is None
                                     else args.stage2_finalists)
            args.stage1_deal_sets = (CHAMPION_PLAYOFF_STAGE1_DEAL_SETS
                                     if args.stage1_deal_sets is None else args.stage1_deal_sets)
            args.stage2_deal_sets = (CHAMPION_PLAYOFF_STAGE2_DEAL_SETS
                                     if args.stage2_deal_sets is None else args.stage2_deal_sets)
            args.stage3_deal_sets = (CHAMPION_PLAYOFF_STAGE3_DEAL_SETS
                                     if args.stage3_deal_sets is None else args.stage3_deal_sets)
            args.stage1_session_hands = (CHAMPION_PLAYOFF_STAGE1_SESSION_HANDS
                                         if args.stage1_session_hands is None
                                         else args.stage1_session_hands)
            args.stage2_session_hands = (CHAMPION_PLAYOFF_STAGE2_SESSION_HANDS
                                         if args.stage2_session_hands is None
                                         else args.stage2_session_hands)
            args.stage3_session_hands = (CHAMPION_PLAYOFF_STAGE3_SESSION_HANDS
                                         if args.stage3_session_hands is None
                                         else args.stage3_session_hands)
            if args.pool_size < 1 or args.pool_size > 40:
                raise ValueError("--pool-size must be between 1 and 40")
            if args.generation_bin_size < 1:
                raise ValueError("--generation-bin-size must be positive")
            return _run_champion_playoff(args)
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
    playoff_options = (args.stage2_finalists, args.rank_panel, args.stage1_deal_sets,
                       args.stage2_deal_sets, args.stage3_deal_sets,
                       args.stage1_session_hands, args.stage2_session_hands,
                       args.stage3_session_hands)
    if any(value is not None for value in playoff_options):
        parser.error("playoff stage options require --runs RUN_A RUN_B")
    if args.run is None or args.other_run is None:
        parser.error("single-run mode requires both --run and --other-run; use --runs RUN_A RUN_B for a playoff")
    args.shortlist = (DEFAULT_CHAMPION_SHORTLIST if args.shortlist is None
                     else args.shortlist)
    args.validation_session_hands = (
        CHAMPION_VALIDATION_SESSION_HANDS if args.validation_session_hands is None
        else args.validation_session_hands)
    args.final_session_hands = (CHAMPION_FINAL_SESSION_HANDS if args.final_session_hands is None
                                else args.final_session_hands)
    try:
        if args.shortlist < 1:
            raise ValueError("--shortlist must be positive")
        if not 1 <= args.pool_size <= 40:
            raise ValueError("--pool-size must be between 1 and 40")
        if args.generation_bin_size < 1:
            raise ValueError("--generation-bin-size must be positive")
        if args.deal_sets is not None and (args.validation_deal_sets is not None
                                           or args.final_deal_sets is not None):
            raise ValueError("--deal-sets cannot be combined with stage-specific deal budgets")
        validation_deals = (args.deal_sets if args.deal_sets is not None else
                            CHAMPION_DEFAULT_DEAL_SETS if args.validation_deal_sets is None else
                            args.validation_deal_sets)
        final_deals = (args.deal_sets if args.deal_sets is not None else
                       CHAMPION_FINAL_DEFAULT_DEAL_SETS if args.final_deal_sets is None else
                       args.final_deal_sets)
        if validation_deals < 1 or final_deals < 1:
            raise ValueError("champion deal budgets must be positive")
        if args.validation_session_hands < 1 or args.final_session_hands < 1:
            raise ValueError("champion session hand counts must be positive")
        held_out_verified = _require_different_runs(
            args.run, args.other_run, allow_unverified=args.allow_unverified_heldout)
        source = Path(args.run).expanduser().resolve()
        if not source.is_dir():
            raise ValueError("--run must identify a run directory")
        records = _fossil_records(source)
        pool = _champion_candidate_pool(records, source, args.pool_size,
                                        args.generation_bin_size)
        if not pool:
            raise ValueError(f"no fossil records with at least {MIN_SHORTLIST_HANDS} hands and a usable fitness score in {source}")
        opponents = [{"kind": "baseline", "id": name, "name": name,
                      "benchmark_group": f"in-sample / baseline zoo / {name}"}
                     for name in BASELINE_NAMES]
        opponents.extend(_load_founders(args.founders_dir))
        other_fossils = _load_fossils(
            args.other_run,
            provenance=("held-out / other-run" if held_out_verified else "unverified held-out"),
            limit=MAX_HELD_OUT_FOSSILS)
        if not other_fossils:
            raise ValueError(f"no usable fossils found in {args.other_run}")
        opponents.extend(other_fossils)
        if not opponents:
            raise ValueError("no benchmark opponents found")
        validation_rows = []
        for entry in pool:
            record = entry["record"]
            candidate = {"kind": "genome", "id": f"fossil:{entry['id']}",
                         "name": str(record.get("name") or entry["id"]),
                         "phenotype": entry["phenotype"],
                         "load_noise": entry["load_noise"]}
            result = run_benchmark(candidate, opponents, validation_deals,
                                   "shortlist-v1", args.workers,
                                   session_hands=args.validation_session_hands)
            validation_rows.append({
                "id": entry["id"],
                "name": candidate["name"],
                "generation": entry["generation"], "generation_bin_start": entry["generation_bin_start"],
                "era": entry["era"], "pool_reason": entry["pool_reason"],
                "phenotype_hash": entry["phenotype_hash"],
                "fitness_score": entry["fitness_score"],
                "fitness_score_source": entry["fitness_score_source"],
                "hands": entry["hands"],
                "multi_season_energy": float(record.get("multi_season_energy", 0.0)),
                "benchmark": result,
                "phenotype": entry["phenotype"],
                "load_noise": entry["load_noise"],
            })
        validation_rows.sort(key=lambda row: float(row["benchmark"]["bb_per_100"]), reverse=True)
        for rank, row in enumerate(validation_rows, 1):
            row["validation_rank"] = rank
        chosen = validation_rows[0]
        finalists = validation_rows[:min(args.shortlist, len(validation_rows))]
        final_rows = []
        for row in finalists:
            selected_candidate = {"kind": "genome", "id": row["id"], "name": row["name"],
                                  "phenotype": row["phenotype"], "load_noise": row["load_noise"]}
            final_result = run_benchmark(selected_candidate, opponents, final_deals,
                                         "final-v1", args.workers,
                                         session_hands=args.final_session_hands)
            final_rows.append({"id": row["id"], "name": row["name"],
                               "validation_rank": row["validation_rank"],
                               "benchmark": final_result})
        final_champion = next(row for row in final_rows
                              if row["validation_rank"] == chosen["validation_rank"])
        output_dir = Path(args.out).expanduser().resolve() if args.out else source
        output_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "run": str(source), "other_run": str(args.other_run),
            "held_out_provenance": "verified" if held_out_verified else "unverified",
            "held_out_fossils_used": len(other_fossils),
            "held_out_fossil_limit": MAX_HELD_OUT_FOSSILS,
            "pool_size": len(pool), "pool_limit": args.pool_size,
            "validation_deal_sets": validation_deals, "validation_session_hands": args.validation_session_hands,
            "final_deal_sets": final_deals, "final_session_hands": args.final_session_hands,
            "shortlist_deal_sets": validation_deals,
            "shortlist_size": len(validation_rows), "shortlist_seed_domain": "shortlist-v1",
            "final_seed_domain": "final-v1", "selected_id": chosen["id"],
            "selected_name": chosen["name"],
            "selected_fitness_score": chosen["fitness_score"],
            "selected_fitness_score_source": chosen["fitness_score_source"],
            "selected_multi_season_energy": chosen["multi_season_energy"],
            "selection_method": "highest paired bb/100 on shared validation deal seeds",
            "pool": [{key: entry[key] for key in
                      ("phenotype_hash", "id", "generation", "generation_bin_start", "era",
                       "fitness_score", "fitness_score_source", "hands", "load_noise", "pool_reason")}
                     | {"name": str(entry["record"].get("name") or entry["id"])}
                     for entry in pool],
            "validation_table": validation_rows,
            "final_table": final_rows,
            # Retain the old key for readers of prior champion reports.
            "shortlist": validation_rows,
            "final_benchmark": final_champion["benchmark"],
        }
        json_path = output_dir / "champion.json"
        markdown_path = output_dir / "champion.md"
        json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        pool_table = ["| Fossil | Generation | Code era | Bin start | Stored score | Pool reason |",
                      "|---|---:|---|---:|---:|---|"]
        for entry in pool:
            record = entry["record"]
            pool_table.append(
                f"| {record.get('name') or entry['id']} (`{entry['id']}`) "
                f"| {entry['generation']} | {entry['era']} | {entry['generation_bin_start']} "
                f"| {entry['fitness_score']:.3f} ({entry['fitness_score_source']}) | {entry['pool_reason']} |"
            )
        validation_table = ["| Rank | Fossil | Era | Generation | Stored score | Validation bb/100 | 95% CI |",
                            "|---:|---|---|---:|---:|---:|---:|"]
        for row in validation_rows:
            metric = row["benchmark"]
            ci = "unavailable" if metric["ci95"] is None else f"±{metric['ci95']:.2f}"
            validation_table.append(
                f"| {row['validation_rank']} | {row['name']} (`{row['id']}`) | {row['era']} "
                f"| {row['generation']} | {row['fitness_score']:.3f} ({row['fitness_score_source']}) "
                f"| {metric['bb_per_100']:.2f} | {ci} |"
            )
        final_table = ["| Validation rank | Finalist | Final bb/100 | 95% CI |",
                       "|---:|---|---:|---:|"]
        for row in final_rows:
            metric = row["benchmark"]
            ci = "unavailable" if metric["ci95"] is None else f"±{metric['ci95']:.2f}"
            final_table.append(f"| {row['validation_rank']} | {row['name']} (`{row['id']}`) "
                               f"| {metric['bb_per_100']:.2f} | {ci} |")
        final_ci = "unavailable" if final_champion["benchmark"]["ci95"] is None else f"±{final_champion['benchmark']['ci95']:.2f}"
        markdown = ("# Poker champion benchmark\n\n"
                    f"Selected **{chosen['name']}** (`{chosen['id']}`) from validation, with stored multi-season "
                    f"energy {chosen['multi_season_energy']:.3f}; stored fitness score "
                    f"{chosen['fitness_score']:.3f} ({chosen['fitness_score_source']}).\n\n"
                    f"Held-out provenance: **{'verified' if held_out_verified else 'UNVERIFIED'}**.\n\n"
                    "Stored scores only stratify the bounded candidate pool. Validation compares every pool "
                    "member on shared duplicate deal seeds against the same baseline, founder, and held-out "
                    f"opponents. It uses {validation_deals} deal sets and {args.validation_session_hands} deals "
                    f"per independent session in `shortlist-v1`; the top {len(final_rows)} proceed to a fresh "
                    f"{final_deals}-deal estimate in `final-v1`. Final estimates do not change selection.\n\n"
                    f"The held-out panel used {len(other_fossils)} fossils (limit {MAX_HELD_OUT_FOSSILS}).\n\n"
                    "## Candidate pool\n\n" + "\n".join(pool_table) + "\n\n"
                    "## Validation table\n\n" + "\n".join(validation_table) + "\n\n"
                    "## Final estimate\n\n"
                    f"Validation-selected champion: **{final_champion['benchmark']['bb_per_100']:.2f} bb/100**, "
                    f"95% CI {final_ci}; {final_champion['benchmark']['deals']} deal sets across "
                    f"{final_champion['benchmark']['sessions']} sessions.\n\n"
                    "## Final table\n\n" + "\n".join(final_table) + "\n\n"
                    "## Final results by opponent\n\n"
                    "| Finalist | Opponent group | bb/100 | 95% CI | Win rate |\n"
                    "|---|---|---:|---:|---:|\n")
        for row in final_rows:
            for group, metric in row["benchmark"]["by_opponent_group"].items():
                ci = "unavailable" if metric["ci95"] is None else f"±{metric['ci95']:.2f}"
                markdown += (f"| {row['name']} (`{row['id']}`) | {group} | "
                             f"{metric['bb_per_100']:.2f} | {ci} | {metric['win_rate']:.1%} |\n")
        markdown_path.write_text(markdown, encoding="utf-8")
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(f"Selected {chosen['name']} ({chosen['id']})")
    print(f"Wrote {json_path} and {markdown_path}")
    return 0


def _play_seat(value: str, index: int) -> dict[str, Any]:
    if value in BASELINE_NAMES:
        return {"kind": "baseline", "id": f"seat-{index + 1}", "name": value}
    return _candidate_spec(value, f"seat-{index + 1}")


def play_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evopoker play", description="Print a short human-readable poker match")
    parser.add_argument("seats", nargs="*", help="baseline names or genome JSON files (2 to 9 seats)")
    parser.add_argument("--hands", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--stack-bb", type=float, default=100.0)
    parser.add_argument("--ante-bb", type=float, default=0.0)
    args = parser.parse_args(argv)
    seat_values = args.seats or ["tag", "calling-station"]
    if not 2 <= len(seat_values) <= 9:
        parser.error("play needs between 2 and 9 seats")
    if args.hands < 1:
        parser.error("--hands must be positive")
    try:
        seats = [_play_seat(value, index) for index, value in enumerate(seat_values)]
        policies = [_build_policy(seat) for seat in seats]
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    ids = [str(seat["id"]) for seat in seats]
    print(f"evopoker: {len(seats)} seats, {args.hands} hands, {args.stack_bb:g} bb stacks, seed {args.seed}")
    for hand_no in range(args.hands):
        net, _stats, details = play_hand(
            policies, ids, stack_bb=args.stack_bb, ante_bb=args.ante_bb,
            button=hand_no % len(seats), seed=args.seed + hand_no, details=True,
        )
        print(f"\nHand {hand_no + 1} (button {ids[details['button']]})")
        print("  Board:", cards_text(details["board"]) if details["board"] else "(no flop)")
        for action in details["actions"]:
            amount = f" {action['paid']:.2f} bb" if action["paid"] else ""
            print(f"  {action['seat_id']} [{action['position']}] {action['action']}{amount}")
        print("  Showdown cards:")
        for i, seat_id in enumerate(ids):
            print(f"    {seat_id}: {cards_text(details['holes'][i])}; net {net[i]:+.2f} bb")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "bench":
        raise SystemExit(bench_main(sys.argv[2:]))
    raise SystemExit(play_main(sys.argv[1:]))

