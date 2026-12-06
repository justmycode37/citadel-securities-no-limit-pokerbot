# evopoker — evolutionary poker playground (spec v1)

A from-scratch package. Python >= 3.11, **stdlib only** (no numpy), so it runs in CI as-is. The
champion-only saved-bot adapter lazily loads the repository's independent policy for evaluation; the
simulation and training paths do not depend on it. Tests live in `evopoker/tests/` and run with
`python -m unittest discover -s evopoker/tests -t .`.

Goal: grow a strong 6-max No-Limit Hold'em bot by simulating evolution as faithfully to real biology as
practical, starting from founder strategies written by three different LLMs (Gemini 4 Neon, GPT-6.2 Sol,
Claude Opus 5.5), and prove how strong the result is on held-out benchmarks.

## 1. Game

- 6-max NLHE, blinds 0.5/1 (1 bb = 1 chip unit), optional ante. Full rules: posting, min-raise rules,
  all-ins, side pots, split pots, showdown, button rotation.
- Cash-game format: every seat starts each hand with `climate.stack_bb` (stack reset per hand). Net result
  per hand is measured in big blinds. This keeps variance low and makes "chips won" = energy gathered.
- `Climate` = the abiotic environment: `stack_bb` (default 100), `ante_bb` (default 0), `table_size`
  (default 6, allowed 2..9). Climate can change during evolution (see events).

## 2. Genome (biology)

Gene list and meaning: `evopoker/genome_spec.json` (all genes in [0,1], ordered on 6 chromosomes).

- **Diploid.** Each individual carries two homologous copies of every chromosome. Each allele = value in
  [0,1] plus a dominance score in [0,1]. Expressed value = dominance-weighted mean of the two alleles
  (codominance when equal; a highly dominant allele masks a recessive one).
- **Founder origin and kinship.** Lineage records distinguish copied founder templates from fresh random
  genome draws. Template copies share the template's self-kinship, `0.5 * (1 + F)`; the homozygous founder
  templates have `F = 1` and self-kinship `1.0`, while an outbred random-fallback template has `F = 0` and
  self-kinship `0.5`. Members seeded from a random-fallback template draw fresh genomes and are unrelated
  to its fixed template genotype. Founder-template rows remain as kinship anchors after the original copies
  die, so later template immigrants retain their relationships to living descendants. Legacy checkpoints
  rebuild kinship by replaying the full recorded lineage from generation 0, including deceased template copies.
  Older generation-zero random-fallback records did not retain genomes, so they are conservatively treated as
  fresh draws; current records explicitly distinguish fixed fallback-template clones from fresh draws.
- **Genetic load.** Each individual also carries `LOAD_LOCI` (default 24) biallelic load loci, wild type or
  deleterious-recessive. Each homozygous deleterious locus adds a fixed amount of decision noise / leaks
  (e.g. random misclicks) and a multiplicative default 4% reduction in survival and fertility; heterozygotes
  receive the configured dominance fraction of that cost (default `h = 0.1`). Load costs are configurable in
  `biology.load_homozygous_selection_cost` and `biology.load_heterozygous_dominance`, and are disabled with
  other selection when `ecology.selection_enabled` is false. This gives direct inbreeding depression and
  purging after bottlenecks.
- **Meiosis.** Gametes are made by recombination between homologs; the number of crossovers per
  chromosome is Poisson with mean from `lh_recombination`; crossover points are uniform along the gene
  order (so neighboring genes are linked). Independent assortment between chromosomes.
- **Mutation** (per locus per gamete, rate = base x `lh_mutation_rate` modifier, itself heritable):
  small-effect Gaussian point mutation (most), rare large-effect macro-mutation (new uniform value), dominance
  mutation, load-locus mutation (wild -> deleterious far more often than back), and chromosomal
  inversions (a reversed segment flag that suppresses crossover inside it with non-inverted homologs).
- **Reproduction.** Sexual by default (two parents, one gamete each), with mate choice from
  `lh_choosiness` (fitness preference) and `lh_assortative` (genetic-similarity preference). Selfing /
  asexual reproduction occurs with probability `0.5 * lh_selfing`. A failed outcross produces no offspring
  by default; the optional `biology.selfing_fallback` setting (default `false`) enables reproductive assurance
  by making a separate fallback selfing draw. `biology.pollen_discount` (default `0.5`) reduces an individual's
  weight as an outcross pollen donor in proportion to its expressed selfing propensity; setting it to `0`
  restores undiscounted donor weights. Hybrid incompatibility is
  applied once as a mating-acceptance
  probability on each configured attempt, falling with genetic distance between parents
  (Dobzhansky–Muller style), which allows reproductive isolation and speciation. Species detection uses
  the success probability across all `mating_attempts`, matching reproduction. `speciation.min_mating_success`
  is the minimum success chance for species connectivity; the legacy `isolation_threshold` key is read as
  an isolation measure and converted to mating success with `1 - value`. When selection is disabled,
  mating ignores hybrid incompatibility and pollen discount, and species detection does too. Species clustering uses complete
  linkage: every pair across two candidate groups must clear the connectivity threshold, so one compatible
  bridge cannot chain otherwise isolated groups together.
- **Neutral genes** (`neutral_*`) never affect play: they measure drift.

## 3. Population and ecology

- **Demes (islands).** Population split into N demes (default 4) with carrying capacity K each (default 48).
  Migration between demes each generation with rate `m` (stepping-stone or island model). Gene flow.
- **Overlapping generations / age structure.** Individuals have an age; juveniles, adults, senescence
  (rising mortality with age, modulated by `lh_fecundity` trade-off: r- vs K-strategists).
- **Life-history trade-off.** The default fecundity selection weight (`fecundity_strength: 1.3`) is calibrated
  through the survival-then-mating path, including both transmitted gametes and the first survival check before
  breeding. Fecundity weights first-parent sampling; second parents are sampled from the mating pool. The
  calibration keeps expected lifetime gamete contributions similar across fecundity 0, 0.5, and 1 while high
  fecundity still produces more contributions per season and shorter lives. Configurations that change survival
  can choose a different `fecundity_strength`.
- **Fitness = paired duplicate poker plus deme ecology.** Each generation ("season") adults use a configurable
  share of their planned hands (default 50%) for duplicate tables against a frozen training panel: the baseline
  zoo, LLM founders, and a sampled set of the run's own fossils. Fossils must be at least 25 generations old;
  the fossil sample refreshes every 25 generations, is deduplicated by genome hash, and the panel is stored in
  the checkpoint. Unregistered names in `baseline_zoo` are skipped and listed in panel metrics until their
  baseline implementation is available; they join on the next panel refresh after registration. At six-max,
  each five-opponent lineup contains one baseline, three founders, and one fossil
  when all groups have enough distinct seats. Category counts do not repeat a panel ID within a lineup when
  enough seats exist; heads-up and three-max tables rotate category assignments across seats, demes, and
  generations so all available groups are sampled. The subset rotates by generation through each group. For a given deme and
  season, every adult receives identical lineups, deterministic deal seeds, and candidate seat rotations. Fossil
  assignment to hero rotations and opponent order are permuted deterministically by run seed, generation, and
  deme, with the same mapping shared by every candidate in that deme-season. Metrics record the panel roster ID
  and the panel seat IDs actually played in each deme. The remaining hands
  use random within-deme tables with occasional visitors and baseline bots, preserving frequency-dependent
  Red Queen dynamics. `hands_per_table`, `tables_per_individual_per_season`, and `duplicate_hand_fraction` are
  configurable; total planned hands per adult stay approximately constant. Before shrinking, each duplicate
  score is centered by subtracting the mean absolute panel score for the same deme and season. The centered
  score uses empirical-Bayes shrinkage with residual variance measured after removing candidate and seat
  effects. The uncentered panel-level mean is retained only as a diagnostic and never contributes to fitness.
  Fitness combines the centered duplicate and within-deme shrunk scores using `duplicate_fitness_weight`
  (default 0.85) and `within_deme_fitness_weight` (default 0.15), then applies the exponential transform using
  `fitness_transform_scale_bb_per_100` (default 50 bb/100). Per-deme records include each component's weighted
  marginal standard deviation. Fossils rank by their multi-season average centered duplicate score when
  available, falling back to the within-deme score; the fossil gate uses hands in the score history being ranked
  (default minimum 450 duplicate hands; custom configs without an explicit gate derive it from
  `fossil_min_hands * duplicate_hand_fraction`). Fossil records retain the ranking hands, seasons, panel IDs, simulator
  versions, and policy versions.
- **Juveniles.** Newborns that have not played are protected for a season, but cannot breed or undergo
  fitness-based survival selection. This protection ends after their first season; stranded adults with no
  table exposure then face normal mortality. Parent selection draws only from individuals with play history.
- **Survival and reproduction are stochastic**: survival probability and number of offspring depend on
  energy, but sampling is random (Wright–Fisher / Moran style). Small populations therefore drift.
  Finite K + stochastic sampling = genetic drift is real, not faked.
- **Selection strength** is a config value (uncertainty-shrunk score -> fixed-scale fitness
  transform), so drift-vs-selection balance is tunable and measurable. Each generation records covariance
  of realized gamete contributions with poker score, fecundity, selfing, age, homozygous and heterozygous
  load counts, and expressed mutation rate, plus selection gradients
  regressed on within-deme z-scores and pooled across demes. Selfed offspring contribute two gametes to these
  counts. The records also include offspring counts and the realized selfed-offspring fraction. Rank-deficient
  joint gradients retain estimable coefficients and report unidentifiable coefficients as null; marginal
  differentials remain separately labeled. Gradient instability uses the design condition number
  `kappa(X) = sqrt(lambda_max(X'X) / lambda_min(X'X))` and flags values above 30.
- **Exposure accounting.** Records include baseline-bot net bb, per-exposure participation and bb/100,
  home-deme net energy, and visitor net energy grouped by the visitors' home demes.

## 4. Extreme events (random, each with a configurable per-generation probability and parameters)

1. **Bottleneck (Flaschenhalseffekt):** a deme crashes to a few random survivors (non-selective), then
   regrows. Loss of heterozygosity is logged.
2. **Founder effect:** a handful of individuals colonize a new empty deme (or a deme wiped out). Lineage
   records identify whether each founder genome was copied from a template or freshly drawn at random.
3. **Mass extinction (selective):** kills a phenotype class (e.g. all very loose or very passive players), or
   everyone below an energy quantile.
4. **Meteor / catastrophe (non-selective):** random fraction of the whole population dies.
5. **Epidemic:** a pathogen targets the most common cluster in a populated deme under a configured
   genotype-distance rule (negative frequency-dependent selection; rare genotypes are resistant), with an
   explicit mortality cap and stochastic rounding of deaths.
6. **Climate shift:** stack depth, ante, and table size are drawn from configurable environments for a
   number of generations, including short and deep stacks.
7. **Invasive species:** fresh immigrants arrive (re-introduced LLM founders, or random genomes).
8. **Mutagen burst (radiation):** mutation rate multiplied for a few generations.
9. **Horizontal gene transfer:** a chromosome segment is copied from one unrelated individual into another.
10. **Resource boom / famine:** a boom or famine is drawn and carrying capacity K changes temporarily.
11. **Continental drift / vicariance:** migration between some demes is cut (allopatry) or restored. A
    configured isolated subset is separated from every deme outside it for the event duration.

Every event is logged with its actual affected demes, local before/after diversity, whether it had an effect,
and its population-wide effect when applicable. Resource events compare effective carrying capacities before
and after the event, including overlapping active capacity multipliers.

## 5. Measurements (per generation, appended to JSONL)

Population size per deme, mean/max energy, allele-frequency summaries per gene, expected heterozygosity
(mean pairwise absolute allele-value distance, overall, neutral-only, strategy-only), F_ST from the ratio of
between-deme to total allele-value variance, number of species (groups linked by modeled mating success),
within- and between-deme expected mating success, realized cross-group parentage, and per-deme plus pooled
neutral-diversity decay estimates. These estimates are indirect trend proxies, not pedigree or variance Ne;
they are reported only after at least 15 generations of history and use smoothed sliding regressions. Also
measure recent pedigree inbreeding from per-individual F values stored at birth, with sample counts and coverage.
Birth mode distinguishes sexual, selfed, clone, immigrant, and founder records; clones inherit source F and
selfing uses `F = 0.5(1 + F_parent)`. This keeps pedigree measurement O(N) per generation even when ancestors
have left the population. Founder-origin metadata records template copies separately from fresh random draws;
legacy matrix upgrades replay the full available lineage from generation 0, including deceased founder copies,
and preserve template anchor rows for later immigrants. Also measure genetic load,
F_IS from within-individual versus within-deme allele distances, mean evolved mutation rate, ancestry
fractions by founder author, events, and champions. Phylogeny: every individual has an id, parents, birth
generation, deme, ancestry fractions, and a stable species label allocated from a checkpointed monotonic
counter; write to `lineage.jsonl`. Species births and extinctions are event records. Ancestry fractions are
the lineage measure; the `founder` field is only a seed-source tag. Migration metrics distinguish proposals
from realized moves; `migration_count` means successful transfers. Energy records separate home-deme,
visitor, and cross-deme-table exposure and include baseline-bot net bb.
Every metrics row also records the effective fitness inputs used that season, including direct load-selection
costs, simulator and policy code versions, training-panel roster ID, and the panel seat IDs actually played by
each deme. Fossil rows carry the same settings and panel ID, plus provenance for each observation used in their
ranking score. HGT resets score histories when it changes the recipient's expressed strategy phenotype.

Adjacent strategy-locus LD samples at most 128 adults, proportionally across demes, and uses one stable
hash-selected homolog per individual without consuming simulation RNG state. Earlier allele-level sampling
counted both homologs of selfed/inbred adults as independent and let singleton or tiny demes produce |r|=1;
the estimate also changed with the number of demes represented. Demes with fewer than eight sampled adults
are now excluded. Metrics report the number of demes and adults used, mean |r|, and mean `r^2 - 1/n`
for each deme/locus-pair sample, where n is that deme's sample size. The correction addresses the standard
finite-sample expectation of r-squared; mean |r| remains a descriptive statistic with residual small-sample bias.

## 6. Champions, fossil record and the benchmark

- Each generation, the top individuals by multi-season energy are copied to the **fossil record**
  (hall of fame) with their full genome and phenotype.
- **Benchmark** (`python -m evopoker bench`), never used for selection: a candidate plays duplicate-style
  matches (same card seeds, seats rotated so every seat sees every deal) against
  (a) the baseline zoo (random-legal, calling station, nit, maniac, tight-aggressive rule bot,
  loose-aggressive rule bot, pot-odds bot), (b) every LLM founder, (c) fossils from a different run/seed.
  Report bb/100 with a 95% CI, per-opponent breakdown, and win rate of matches. Fixed held-out seed domain.
- The "best bot" = the fossil with the best benchmark score among a shortlist chosen by evolution fitness
  only (shortlist chosen before benchmarking to avoid selecting on the test).
- **Two-run champion playoff** (`python -m evopoker champion --runs RUN_A RUN_B --out DIR`) screens both
  fossil pools on the panel selected by `--rank-panel`, then ranks stage-two finalists and rechecks the winner
  on fresh deals. `common` screens on common baseline/founder groups, `unseen` screens on unseen groups, and
  `both` screens on both. The selected panel also ranks stage-two finalists and stage three.
  Opponent groups receive equal weight by default. For ranking only, each unseen group's bb/100 contribution
  is clipped to ±500 before averaging; the report retains its raw value and includes each unseen group's
  session-level standard error. The `both` score is the equal-weight mean of the common group mean and the
  clipped unseen group mean.
  The fixed unseen panel contains four champion-only hand-coded families (`limp-first`,
  `short-stack-pushfold`, `multiway-fit-or-fold`, and `position-weighted-pressure`), the independent saved
  Ivey-transfer bot, and mixed lineups; each group is evaluated at 100bb and 40bb. Custom families are not
  registered in the training baseline zoo. Their deterministic seeds use the versioned
  `evopoker-unseen-policy-v1` domain. `champion.json` and `champion.md` record panel provenance, identity
  disjointness from readable training sources, and `provenance_complete`; incomplete provenance includes
  reasons for unreadable run metadata or founder pools.
  They also compare fixed-probe VPIP, PFR, and open-limp fingerprints for each unseen group with each training
  baseline at the matching stack depth, reporting each group's nearest baseline and Euclidean distance.
  Stage two reports exploratory paired session-level gaps to up to the next three finalists. These use the same deals that selected the
  leader, are optimistic, and are not an independent confirmation; their 95% intervals use Student-t critical
  values.

## 7. Founders

`evopoker/founders/{neon,sol,opus}.json`:

```json
{
  "author_model": "gemini-4-neon",
  "spec_version": 1,
  "founders": [
    {"name": "short-unique-name", "archetype": "one line", "rationale": "1-3 sentences",
     "genes": {"pf_open_early": 0.21, "...": "every strategy gene (chromosomes with strategy=true)"},
     "life_history": {"lh_mutation_rate": 0.5, "...": "optional"}}
  ]
}
```

Founders are haploid; they enter the population as homozygous individuals (both alleles = the value),
random dominance, wild-type load loci. A deme can be seeded from one LLM only (to compare lineages) or mixed.

## 8. Module layout and contracts

```
evopoker/
  genome_spec.json, SPEC.md
  cards.py        card/deck utils, deterministic RNG from seed
  evaluator.py    fast 5/6/7-card hand evaluator
  equity.py       preflop hand ranking (169 classes) + fast postflop equity/strength estimate (cached)
  engine.py       NLHE table engine (rules, side pots, showdown)
  policy.py       GenomePolicy(phenotype: dict[str, float]) -> decisions; uses spec genes
  baselines.py    baseline zoo policies, by name
  arena.py        play_table(...) — the only entry point the biology side uses
  benchmark.py    duplicate benchmark + CI
  biology/        genetics.py, population.py, events.py, speciation.py, metrics.py
  playground.py   evolution main loop, checkpoint/resume
  report.py       static HTML dashboard of a run (inline SVG, no external deps)
  __main__.py     CLI: evolve | resume | bench | report | play | founders-check
  founders/       neon.json, sol.json, opus.json
  tests/
```

Contract between the poker side and the biology side (`arena.py`):

```python
@dataclass(frozen=True)
class Climate:
    stack_bb: float = 100.0
    ante_bb: float = 0.0
    table_size: int = 6

# A seat is either an evolved phenotype or a named baseline. Must be picklable.
SeatSpec = dict  # {"kind": "genome", "id": str, "phenotype": dict[str, float], "load_noise": float}
                 # {"kind": "baseline", "id": str, "name": str}

@dataclass
class TableResult:
    net_bb: list[float]          # per seat, sums to ~0 (minus nothing; no rake)
    hands: int
    stats: list[dict]            # per seat: vpip, pfr, aggression factor, wtsd, wsd, bb_won_showdown, ...

def play_table(seats: list[SeatSpec], n_hands: int, climate: Climate, seed: int) -> TableResult: ...
```

Determinism: same inputs + seed -> identical result. `phenotype` contains only strategy genes (expressed
values). `load_noise` in [0,1] = extra decision noise from genetic load.

## 9. Performance and durability

- Target >= 1,500 hands/sec/core for genome-vs-genome tables in pure Python (measure and report).
  The playground parallelizes tables with `multiprocessing` (configurable workers, default cpu_count-1).
- Runs are durable: checkpoint the full population state every generation (atomic write), append metrics
  and events to JSONL, and fsync the parent directory after atomic replacements. `resume` continues from the
  last checkpoint and never duplicates a generation. The checkpoint is authoritative for mutable settings
  such as generation limits and workers. Metrics and fossil records persist the effective fitness settings,
  policy code version, and training panel ID; `run.json` records the effective fitness settings alongside the
  user config. A missing or malformed `run.json` is regenerated from a validated checkpoint after resolving a
  stable run ID recovered from the checkpoint, metadata, or committed fossil prefix, while conflicting run
  identity and unsupported future model versions are rejected before output truncation.
- Resume upgrades apply newly introduced selection defaults when a legacy checkpoint has no explicit setting,
  replace the old default weight pair of 0.35/0.65 with 0.15/0.85, and set the default duplicate-fossil gate
  to 450 hands when the run used the shipped default settings. They append `limp-punisher` to the legacy
  shipped baseline roster; an unregistered pending baseline is skipped and reported until a later panel refresh
  after its implementation is available. Custom settings are retained. Applied settings are recorded in the
  `code_upgrade` event and the next metrics row.
- Long runs are launched detached (`nohup`), never in a foreground agent turn.
