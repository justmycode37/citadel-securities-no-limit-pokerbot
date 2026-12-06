"""Command-line entry points for poker benchmarking and hand playback."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

from .arena import _build_policy
from .baselines import BASELINE_NAMES
from .cards import cards_text
from .engine import play_hand
from .benchmark import CHAMPION_DEFAULT_DEAL_SETS, DEFAULT_DEAL_SETS, run_benchmark
from .policy import STRATEGY_GENES

MIN_SHORTLIST_HANDS = 600
MAX_HELD_OUT_FOSSILS = 12
DEFAULT_CHAMPION_SHORTLIST = 2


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
    run_dir = source if source.is_dir() else source.parent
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
    run_dir = source if source.is_dir() else source.parent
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
    source = Path(path).expanduser()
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
        f"held-out provenance is unknown for {other_label}; provide a different run seed or run id, "
        "or use --allow-unverified-heldout to label the result unverified"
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
        f"held-out provenance is unknown for {label}; provide run_seed/run_id on every fossil row "
        "or a run.json, or use --allow-unverified-heldout to label the result unverified"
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


def champion_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evopoker champion",
                                     description="Select and independently re-estimate a run champion")
    parser.add_argument("--run", required=True, help="run directory containing fossils.jsonl")
    parser.add_argument("--shortlist", type=int, default=DEFAULT_CHAMPION_SHORTLIST,
                        help=f"number of top-fitness fossils to benchmark (default: {DEFAULT_CHAMPION_SHORTLIST})")
    parser.add_argument("--other-run", required=True, help="different run used for held-out fossil opponents")
    parser.add_argument("--allow-unverified-heldout", action="store_true",
                        help="allow unknown held-out provenance and label the report unverified")
    parser.add_argument("--shortlist-deal-sets", type=int, default=None,
                        help=f"shared deals per shortlist candidate (default: {CHAMPION_DEFAULT_DEAL_SETS}; "
                             "six candidate hands per opponent group per deal set)")
    parser.add_argument("--final-deal-sets", type=int, default=None,
                        help=f"shared deals for the final estimate (default: {CHAMPION_DEFAULT_DEAL_SETS})")
    parser.add_argument("--deal-sets", type=int, default=None,
                        help="legacy option: use the same deal budget for both stages")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--founders-dir", default=str(Path(__file__).with_name("founders")))
    args = parser.parse_args(argv)
    try:
        if args.shortlist < 1:
            raise ValueError("--shortlist must be positive")
        if args.deal_sets is not None and (args.shortlist_deal_sets is not None
                                           or args.final_deal_sets is not None):
            raise ValueError("--deal-sets cannot be combined with stage-specific deal budgets")
        shortlist_deals = (args.deal_sets if args.deal_sets is not None else
                           CHAMPION_DEFAULT_DEAL_SETS if args.shortlist_deal_sets is None else
                           args.shortlist_deal_sets)
        final_deals = (args.deal_sets if args.deal_sets is not None else
                       CHAMPION_DEFAULT_DEAL_SETS if args.final_deal_sets is None else
                       args.final_deal_sets)
        if shortlist_deals < 1 or final_deals < 1:
            raise ValueError("champion deal budgets must be positive")
        held_out_verified = _require_different_runs(
            args.run, args.other_run, allow_unverified=args.allow_unverified_heldout)
        source = Path(args.run)
        records = _fossil_records(source)
        # A person may be recorded across generations. Keep the best qualifying
        # stored fitness score per id before selecting the benchmark shortlist.
        unique: dict[str, tuple[int, dict[str, Any], float, str]] = {}
        for index, record in enumerate(records):
            score = _shortlist_score(record)
            if score is None:
                continue
            fitness, score_source = score
            individual_id = str(record.get("id", f"row-{index}"))
            previous = unique.get(individual_id)
            if previous is None or fitness > previous[2]:
                unique[individual_id] = (index, record, fitness, score_source)
        ranked = sorted(unique.values(), key=lambda item: item[2], reverse=True)[:args.shortlist]
        if not ranked:
            raise ValueError(f"no fossil records with at least {MIN_SHORTLIST_HANDS} hands and a usable fitness score in {source}")
        candidates = []
        for index, record, fitness, score_source in ranked:
            candidate = _fossil_spec(record, index, "candidate run")
            if candidate is None:
                continue
            candidate["benchmark_group"] = None
            candidates.append((fitness, score_source, record, candidate))
        if not candidates:
            raise ValueError("shortlisted fossils have no usable phenotypes")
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
        shortlist_rows = []
        for fitness, score_source, record, candidate in candidates:
            result = run_benchmark(candidate, opponents, shortlist_deals,
                                   "shortlist-v1", args.workers)
            shortlist_rows.append({"id": str(record.get("id", candidate["id"])),
                                   "name": candidate["name"],
                                   "fitness_score": fitness,
                                   "fitness_score_source": score_source,
                                   "hands": int(record.get("hands", 0)),
                                   "multi_season_energy": float(record.get("multi_season_energy", 0.0)),
                                   "benchmark": result,
                                   "phenotype": candidate["phenotype"],
                                   "load_noise": candidate["load_noise"]})
        chosen = max(shortlist_rows, key=lambda row: float(row["benchmark"]["bb_per_100"]))
        selected_candidate = {"kind": "genome", "id": chosen["id"], "name": chosen["name"],
                              "phenotype": chosen["phenotype"], "load_noise": chosen["load_noise"]}
        final_result = run_benchmark(selected_candidate, opponents, final_deals,
                                     "final-v1", args.workers)
        payload = {
            "run": str(source), "other_run": str(args.other_run),
            "held_out_provenance": "verified" if held_out_verified else "unverified",
            "held_out_fossils_used": len(other_fossils),
            "held_out_fossil_limit": MAX_HELD_OUT_FOSSILS,
            "shortlist_deal_sets": shortlist_deals, "final_deal_sets": final_deals,
            "shortlist_size": len(shortlist_rows), "shortlist_seed_domain": "shortlist-v1",
            "final_seed_domain": "final-v1", "selected_id": chosen["id"],
            "selected_name": chosen["name"],
            "selected_fitness_score": chosen["fitness_score"],
            "selected_fitness_score_source": chosen["fitness_score_source"],
            "selected_multi_season_energy": chosen["multi_season_energy"],
            "shortlist": shortlist_rows, "final_benchmark": final_result,
        }
        json_path = source / "champion.json"
        markdown_path = source / "champion.md"
        json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        table = ["| Fossil | Stored fitness score | Hands | Shortlist bb/100 | 95% CI |",
                 "|---|---:|---:|---:|---:|"]
        for row in shortlist_rows:
            metric = row["benchmark"]
            ci = "unavailable" if metric["ci95"] is None else f"±{metric['ci95']:.2f}"
            table.append(f"| {row['name']} (`{row['id']}`) | {row['fitness_score']:.3f} "
                         f"({row['fitness_score_source']}) | {row['hands']} | "
                         f"{metric['bb_per_100']:.2f} | {ci} |")
        final_ci = "unavailable" if final_result["ci95"] is None else f"±{final_result['ci95']:.2f}"
        markdown = ("# Poker champion benchmark\n\n"
                    f"Selected **{chosen['name']}** (`{chosen['id']}`), with stored multi-season "
                    f"energy {chosen['multi_season_energy']:.3f}; stored fitness score "
                    f"{chosen['fitness_score']:.3f} ({chosen['fitness_score_source']}).\n\n"
                    f"Held-out provenance: **{'verified' if held_out_verified else 'UNVERIFIED'}**.\n\n"
                    "Candidates with at least 600 hands were shortlisted by stored fitness and benchmarked on "
                    f"`shortlist-v1` with {shortlist_deals} deal sets. The selected candidate was re-estimated "
                    f"on {final_deals} deal sets from the separate "
                    "`final-v1` seed domain.\n\n"
                    f"The held-out panel used {len(other_fossils)} fossils selected across run generations "
                    f"(limit {MAX_HELD_OUT_FOSSILS}).\n\n"
                    "## Shortlist\n\n" + "\n".join(table) + "\n\n"
                    "## Final estimate\n\n"
                    f"**{final_result['bb_per_100']:.2f} bb/100**, 95% CI {final_ci}; "
                    f"{final_result['deals']} deal sets across {final_result['sessions']} sessions.\n\n"
                    "## Final result by opponent group\n\n"
                    "| Group | bb/100 | 95% CI | Win rate |\n|---|---:|---:|---:|\n")
        for group, metric in final_result["by_opponent_group"].items():
            ci = "unavailable" if metric["ci95"] is None else f"±{metric['ci95']:.2f}"
            markdown += (f"| {group} | {metric['bb_per_100']:.2f} | {ci} | "
                         f"{metric['win_rate']:.1%} |\n")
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

