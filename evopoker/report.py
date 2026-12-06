"""Build a dependency-free, self-contained HTML report for an evolution run."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _chart(
    title: str, labels: list[str], series: list[tuple[str, list[float | None], str]],
    width: int = 760, height: int = 250, markers: list[tuple[float, str]] | None = None,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 52, 18, 30, 32
    plot_w, plot_h = width - pad_l - pad_r, height - pad_t - pad_b
    values = [float(v) for _, ys, _ in series for v in ys if v is not None]
    lo, hi = (min(values), max(values)) if values else (0.0, 1.0)
    if hi - lo < 1e-9:
        hi = lo + 1.0
    n = max(1, len(labels))
    def x_at(idx: int) -> float:
        return pad_l + plot_w * idx / max(1, n - 1)
    def y_at(value: float) -> float:
        return pad_t + plot_h * (hi - value) / (hi - lo)
    elements = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">',
                f'<text x="{pad_l}" y="19" class="chart-title">{html.escape(title)}</text>']
    for tick in range(5):
        v = lo + (hi - lo) * tick / 4
        y = y_at(v)
        elements.append(f'<line x1="{pad_l}" x2="{width-pad_r}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>')
        elements.append(f'<text x="{pad_l-8}" y="{y+4:.1f}" text-anchor="end" class="axis">{v:.3g}</text>')
    if markers:
        for marker_x, label in markers:
            px = pad_l + plot_w * marker_x
            elements.append(f'<line x1="{px:.1f}" x2="{px:.1f}" y1="{pad_t}" y2="{pad_t+plot_h}" class="event-marker"><title>{html.escape(label)}</title></line>')
    for name, ys, color in series:
        pts = []
        for idx, value in enumerate(ys):
            if value is not None:
                pts.append(f'{x_at(idx):.1f},{y_at(float(value)):.1f}')
        if len(pts) > 1:
            elements.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="2.2"/>')
        elif pts:
            x, y = pts[0].split(",")
            elements.append(f'<circle cx="{x}" cy="{y}" r="3" fill="{color}"/>')
    for idx, label in enumerate(labels):
        if idx in {0, len(labels)-1} or (len(labels) > 1 and idx % max(1, len(labels)//6) == 0):
            elements.append(f'<text x="{x_at(idx):.1f}" y="{height-9}" text-anchor="middle" class="axis">{html.escape(label)}</text>')
    elements.append('</svg>')
    legend = "".join(f'<span><i style="background:{color}"></i>{html.escape(name)}</span>' for name, _, color in series)
    return f'<section class="chart"><div class="legend">{legend}</div>{"".join(elements)}</section>'


def build_report(run_dir: str | Path, output_path: str | Path | None = None) -> Path:
    directory = Path(run_dir).resolve()
    metrics = _read_jsonl(directory / "metrics.jsonl")
    events = _read_jsonl(directory / "events.jsonl")
    lineage = _read_jsonl(directory / "lineage.jsonl")
    fossils = _read_jsonl(directory / "fossils.jsonl")
    try:
        run_metadata = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        run_metadata = {}
    deme_names = [str(row.get("name", f"Deme {index}")) for index, row in enumerate(run_metadata.get("config", {}).get("demes", []))]
    labels = [str(x.get("generation", i)) for i, x in enumerate(metrics)]
    colors = ["#3b82f6", "#f97316", "#22c55e", "#a855f7", "#ef4444", "#06b6d4", "#eab308", "#ec4899"]
    markers = []
    if len(metrics) > 1:
        for event in events:
            generation = int(event.get("generation", 0))
            markers.append((max(0.0, min(1.0, generation / max(1, len(metrics) - 1))), str(event.get("event", "event"))))
    charts: list[str] = []
    if metrics:
        n_demes = max((len(x.get("population_by_deme", [])) for x in metrics), default=0)
        population_series = []
        for deme in range(n_demes):
            population_series.append((f"Deme {deme}", [float(x.get("population_by_deme", [])[deme]) if deme < len(x.get("population_by_deme", [])) else 0.0 for x in metrics], colors[deme % len(colors)]))
        charts.append(_chart("Population size by deme", labels, population_series, markers=markers))
        charts.append(_chart("Energy per season", labels, [
            ("Mean bb", [float(x.get("mean_energy", 0.0)) for x in metrics], "#2563eb"),
            ("Max bb", [float(x.get("max_energy", 0.0)) for x in metrics], "#dc2626"),
        ], markers=markers))
        charts.append(_chart("Heterozygosity and neutral drift expectation", labels, [
            ("Overall", [float(x.get("heterozygosity", {}).get("overall", 0.0)) for x in metrics], "#2563eb"),
            ("Neutral", [float(x.get("heterozygosity", {}).get("neutral", 0.0)) for x in metrics], "#16a34a"),
            ("Strategy", [float(x.get("heterozygosity", {}).get("strategy", 0.0)) for x in metrics], "#9333ea"),
            ("Neutral drift expected", [x.get("neutral_drift_expected") for x in metrics], "#64748b"),
        ], markers=markers))
        charts.append(_chart("Between-deme FST", labels, [("FST", [float(x.get("fst", 0.0)) for x in metrics], "#ea580c")], markers=markers))
        charts.append(_chart("Inbreeding coefficient (F_IS)", labels, [("F_IS", [float(x.get("inbreeding_coefficient", 0.0)) for x in metrics], "#7c3aed")], markers=markers))
        charts.append(_chart("Neutral diversity decay estimate (not pedigree Ne)", labels, [
            ("Diversity-decay estimate", [x.get("neutral_diversity_decay_ne", x.get("metapopulation_effective_population_size", x.get("effective_population_size"))) for x in metrics], "#0f766e")
        ], markers=markers))
        charts.append(_chart("Neutral diversity decay estimate by deme", labels, [
            (deme_names[deme] if deme < len(deme_names) else f"Deme {deme}", [
                x.get("neutral_diversity_decay_ne_by_deme", x.get("effective_population_size_by_deme", []))[deme]
                if deme < len(x.get("neutral_diversity_decay_ne_by_deme", x.get("effective_population_size_by_deme", []))) else None
                for x in metrics
            ], colors[deme % len(colors)])
            for deme in range(n_demes)
        ], markers=markers))
        charts.append(_chart("Pedigree inbreeding estimate from per-individual birth records", labels, [
            ("Metapopulation", [x.get("pedigree_inbreeding_estimate") for x in metrics], "#7c3aed"),
        ], markers=markers))
        if any("standardized_selection_gradients" in row for row in metrics):
            charts.append(_chart("Standardized selection gradients (relative gametes per SD)", labels, [
                (trait.replace("_", " ").title(), [
                    x.get("standardized_selection_gradients", {}).get(trait)
                    for x in metrics
                ], color)
                for trait, color in zip(
                    ("poker_score", "fecundity", "selfing", "age"),
                    ("#2563eb", "#f97316", "#22c55e", "#9333ea"),
                )
            ], markers=markers))
        charts.append(_chart("Within-deme expected heterozygosity", labels, [
            (deme_names[deme] if deme < len(deme_names) else f"Deme {deme}", [
                float(x.get("heterozygosity_by_deme", [])[deme])
                if deme < len(x.get("heterozygosity_by_deme", [])) else 0.0
                for x in metrics
            ], colors[deme % len(colors)])
            for deme in range(n_demes)
        ], markers=markers))
        charts.append(_chart("Species count", labels, [("Species", [float(x.get("species_count", 0)) for x in metrics], "#0891b2")], markers=markers))
        for deme in range(n_demes):
            name = deme_names[deme] if deme < len(deme_names) else f"Deme {deme}"
            charts.append(_chart(f"Ancestry fractions — {name}", labels, [
                (author.title(), [
                    float((row.get("ancestry_by_deme", [{}] * n_demes)[deme] if deme < len(row.get("ancestry_by_deme", [])) else {}).get(author, 0.0))
                    for row in metrics
                ], color)
                for author, color in zip(("neon", "sol", "opus", "random"), ("#2563eb", "#f97316", "#8b5cf6", "#64748b"))
            ], markers=markers))
        selected = ["pf_open_early", "pf_open_late", "pf_3bet_value", "post_call_margin", "agg_river_bluff", "ada_model_weight"]
        allele_series = [(gene, [float(x.get("allele_frequencies", {}).get(gene, 0.0)) for x in metrics], colors[i % len(colors)]) for i, gene in enumerate(selected)]
        charts.append(_chart("Allele-frequency streams for key strategy genes", labels, allele_series, markers=markers))
        if any("migration_proposal_count" in row for row in metrics):
            charts.append(_chart("Migration proposals and realized moves", labels, [
                ("Proposals", [x.get("migration_proposal_count") for x in metrics], "#f97316"),
                ("Realized moves", [x.get("migration_count") for x in metrics], "#2563eb"),
            ], markers=markers))
    founder_counts: dict[str, int] = {}
    species_counts: dict[str, int] = {}
    for row in lineage:
        founder = row.get("founder") or "unknown"
        if str(founder).lower() != "mixed":
            founder_counts[founder] = founder_counts.get(founder, 0) + 1
        species = row.get("species") or "unassigned"
        species_counts[species] = species_counts.get(species, 0) + 1
    lineage_text = ", ".join(f"{html.escape(k)}: {v}" for k, v in sorted(founder_counts.items())) or "No founder tags recorded"
    species_births = sum(1 for row in events if row.get("event") == "speciation")
    species_extinctions = sum(1 for row in events if row.get("event") == "species_extinction")
    latest = sorted(fossils, key=lambda x: (float(x.get("shrunk_score", 0.0)), int(x.get("generation", 0))), reverse=True)[:12]
    champion_rows = "".join(
        f'<tr><td>{html.escape(str(x.get("id", "")))}</td><td>{x.get("generation", "")}</td><td>{float(x.get("shrunk_score", 0.0)):.3f}</td><td>{int(x.get("hands", x.get("multi_season_energy_stats", {}).get("total_hands", 0)))}</td><td>{html.escape(str(x.get("species", "")))}</td><td>{html.escape(str(x.get("founder", "")))}</td></tr>'
        for x in latest
    )
    event_rows = "".join(
        f'<tr><td>{x.get("generation", "")}</td><td>{html.escape(str(x.get("event", "")))}</td><td>{html.escape(json.dumps(x.get("parameters", {}), sort_keys=True))}</td><td>{float(x.get("effect", {}).get("heterozygosity_change", 0.0)):+.5f}</td></tr>'
        for x in events
    ) or '<tr><td colspan="4">No events recorded</td></tr>'
    output = Path(output_path).resolve() if output_path else directory / "report.html"
    title = html.escape(directory.name)
    body = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Evolution report — {title}</title><style>
body{{font:15px system-ui,-apple-system,sans-serif;background:#f4f6f9;color:#172033;margin:0}}header{{background:#101827;color:#fff;padding:24px 5vw}}main{{max-width:1120px;margin:24px auto;padding:0 18px}}h1{{margin:0 0 6px}}h2{{font-size:19px;margin:28px 0 10px}}.grid{{stroke:#d8dee9;stroke-width:1}}.axis{{fill:#536174;font-size:10px}}.chart-title{{fill:#172033;font-size:13px;font-weight:650}}.chart{{background:#fff;border:1px solid #dce2ea;border-radius:12px;margin:14px 0;padding:12px;overflow:hidden}}svg{{width:100%;height:auto;display:block}}.legend{{display:flex;flex-wrap:wrap;gap:12px;font-size:12px;margin:0 0 6px}}.legend i{{display:inline-block;width:10px;height:10px;margin-right:5px;border-radius:2px}}.event-marker{{stroke:#be123c;stroke-width:1.1;stroke-dasharray:3 3;opacity:.35}}table{{width:100%;border-collapse:collapse;background:white;border-radius:10px;overflow:hidden}}th,td{{text-align:left;padding:9px 11px;border-bottom:1px solid #e5e9ef}}th{{background:#e9eef5}}.summary{{background:white;border-radius:10px;padding:14px 18px}}small{{color:#c8d2e0}}
</style></head><body><header><h1>Evolution report</h1><div>{title} · {len(metrics)} generations · {len(events)} event records</div></header><main>
<section class="summary"><b>Phylogeny summary</b><p>Founder tags (seed labels): {lineage_text}</p><p>Ancestry fractions are the lineage measure; founder tags describe the initial seed source.</p><p>Distinct recorded species labels: {len(species_counts)} · Species births: {species_births} · Species extinctions: {species_extinctions} · Lineage records: {len(lineage)}</p><p>Ancestry charts show the mean neon, sol, opus and random genome fractions in each deme per generation.</p><p>The neutral diversity decay estimate is an indirect trend-based proxy, not a pedigree or variance effective population size. Pedigree inbreeding uses per-individual F stored at birth; clones inherit source F, selfing uses F = 0.5(1 + F_parent), and founders and immigrants are excluded.</p><p>Migration counts represent realized transfers. When proposal counts are present, the migration chart compares proposals with successful moves.</p></section>
{''.join(charts)}
<h2>Event timeline and measured diversity effect</h2><table><thead><tr><th>Generation</th><th>Event</th><th>Parameters</th><th>Δ heterozygosity</th></tr></thead><tbody>{event_rows}</tbody></table>
<h2>Hall of fame</h2><table><thead><tr><th>Individual</th><th>Generation</th><th>Shrunk skill (bb/100)</th><th>Hands</th><th>Species</th><th>Founder tag</th></tr></thead><tbody>{champion_rows or '<tr><td colspan="6">No fossils recorded</td></tr>'}</tbody></table>
<p><small>Charts and records are embedded in this file; no external assets or services are used.</small></p></main></body></html>'''
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(body, encoding="utf-8")
    return output
