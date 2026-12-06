"""Founder file discovery, strict validation, and loading."""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any

from .biology.genetics import LIFE_HISTORY_GENES, STRATEGY_GENES

FOUNDER_DIR = Path(__file__).resolve().parent / "founders"
EXPECTED_FILES = ("neon.json", "sol.json", "opus.json")


def validate_founder_file(path: str | Path) -> list[str]:
    """Return validation errors for one founder JSON document."""
    file_path = Path(path)
    errors: list[str] = []
    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"{file_path}: {exc}"]
    if not isinstance(payload, dict):
        return [f"{file_path}: top level must be an object"]
    if not isinstance(payload.get("author_model"), str) or not payload["author_model"].strip():
        errors.append(f"{file_path}: author_model must be a non-empty string")
    if payload.get("spec_version") != 1:
        errors.append(f"{file_path}: spec_version must be 1")
    founders = payload.get("founders")
    if not isinstance(founders, list) or not founders:
        errors.append(f"{file_path}: founders must be a non-empty array")
        return errors
    names: set[str] = set()
    for index, founder in enumerate(founders):
        prefix = f"{file_path}: founders[{index}]"
        if not isinstance(founder, dict):
            errors.append(f"{prefix} must be an object")
            continue
        name = founder.get("name")
        if not isinstance(name, str) or not name.strip():
            errors.append(f"{prefix}.name must be a non-empty string")
        elif name in names:
            errors.append(f"{prefix}.name {name!r} is duplicated")
        else:
            names.add(name)
        if not isinstance(founder.get("archetype"), str) or not founder["archetype"].strip():
            errors.append(f"{prefix}.archetype must be a non-empty string")
        if not isinstance(founder.get("rationale"), str) or not founder["rationale"].strip():
            errors.append(f"{prefix}.rationale must be a non-empty string")
        genes = founder.get("genes")
        if not isinstance(genes, dict):
            errors.append(f"{prefix}.genes must be an object")
            continue
        missing = sorted(set(STRATEGY_GENES) - set(genes))
        extra = sorted(set(genes) - set(STRATEGY_GENES))
        if missing:
            errors.append(f"{prefix}.genes missing strategy genes: {', '.join(missing)}")
        if extra:
            errors.append(f"{prefix}.genes has unknown/non-strategy genes: {', '.join(extra)}")
        for gene, value in genes.items():
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)) or not 0 <= float(value) <= 1:
                errors.append(f"{prefix}.genes.{gene} must be a finite number in [0,1]")
        life = founder.get("life_history", {})
        if not isinstance(life, dict):
            errors.append(f"{prefix}.life_history must be an object when supplied")
        else:
            for gene, value in life.items():
                if gene not in LIFE_HISTORY_GENES:
                    errors.append(f"{prefix}.life_history has unknown gene {gene!r}")
                if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)) or not 0 <= float(value) <= 1:
                    errors.append(f"{prefix}.life_history.{gene} must be a finite number in [0,1]")
    return errors


def load_founders(directory: str | Path | None = None) -> tuple[list[dict[str, Any]], list[str]]:
    """Load validated founder records; absent files are reported as warnings.

    Returns ``(records, warnings)``. Record fields include the author model and
    the original founder metadata, so populations can retain lineage attribution.
    """
    root = Path(directory) if directory is not None else FOUNDER_DIR
    records: list[dict[str, Any]] = []
    notices: list[str] = []
    if not root.exists():
        notices.append(f"Founder directory {root} is missing; random genomes will seed the population.")
        warnings.warn(notices[-1], RuntimeWarning, stacklevel=2)
        return records, notices
    found_any = False
    for filename in EXPECTED_FILES:
        path = root / filename
        if not path.exists():
            notices.append(f"Founder file {path} is missing; random genomes will fill its lineage.")
            warnings.warn(notices[-1], RuntimeWarning, stacklevel=2)
            continue
        found_any = True
        errors = validate_founder_file(path)
        if errors:
            raise ValueError("Invalid founder file:\n" + "\n".join(errors))
        payload = json.loads(path.read_text(encoding="utf-8"))
        for founder in payload["founders"]:
            records.append({**founder, "author_model": payload["author_model"], "source_file": filename})
    if not found_any:
        notices.append(f"No founder JSON files found in {root}; random genomes will seed the population.")
        warnings.warn(notices[-1], RuntimeWarning, stacklevel=2)
    return records, notices


def check_founders(directory: str | Path | None = None) -> tuple[bool, list[str]]:
    root = Path(directory) if directory is not None else FOUNDER_DIR
    messages: list[str] = []
    valid = True
    for filename in EXPECTED_FILES:
        path = root / filename
        if path.exists():
            errors = validate_founder_file(path)
            if errors:
                messages.extend(errors)
                valid = False
            else:
                messages.append(f"OK {path}")
        else:
            messages.append(f"MISSING {path} (random genomes are used as fallback)")
    return valid, messages
