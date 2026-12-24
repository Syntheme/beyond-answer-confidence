# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Two experiments with analyses fixed in advance:
  - `dated_events`: made-up events (outcome unknowable, all in the past
    relative to a stated date) re-dated across 2020-01 to 2026-10, plus a
    no-date control, in a choice and a yes/no format; the step in
    confidence, `known` and `settled` at each model's own news change point.
  - `knowledge_context`: real and made-up subjects crossed with supplied
    context (none, supporting, withheld, misleading, irrelevant), with
    `enough`, `known` and two context-independent `known` wordings; per-model
    knowledge groups from four closed-book wordings.
- An OpenRouter Decisions API backend: any model name containing `/` (e.g.
  `typesafe/jev-1.13`, `perplexity/pplx-decider-v1.3:free`) is answered
  through OpenRouter, which serves many providers' decision models in the
  same question format. The key is read from `OPENROUTER_API_KEY`; rate
  limits are retried with backoff; the dated model id, provider and cost of
  each response are cached. A suffix `@<provider>` (e.g.
  `cloudflare/clef-flash@deepinfra`) pins requests to one provider with no
  fallback. Adds `httpx` as a direct dependency.
- A Google Gemini Decisions API backend (`--model gemini-decision-1`, key in
  `GOOGLE_GEMINI_API_KEY`). Any `gemini-*` model name selects it; responses
  are stored in the same shape as System One's, so every experiment and
  analysis runs unchanged.
- An OpenAI Decisions API backend (`--model gpt-6-luna`, key in
  `OPENAI_API_KEY`, read by the OpenAI SDK). Any `gpt-*` or `openai-*` model
  name selects it; the state is sent as native JSON, and responses are stored
  in the System One shape with the model that answered.
- Refused questions. A backend may refuse to answer a question (for
  example one it cannot know). The refusal is cached like any paid
  answer and never re-sent. `run --refusals exclude` (the default) leaves the
  item out and counts it as a `RefusalError`; `--refusals uniform` reads it as
  no preference. Experiments analyse their remaining items when the only gaps
  are refusals, and the second look, shortcut controls and the affected
  analyses skip items without an answer. Results for backends that never
  refuse are unchanged.
- Four experiments:
  - `fresh_names`: newly made-up names against matched real people, with a
    fixed analysis (does P(known) separate them better than confidence?).
  - `paraphrase_stability`: real questions in four wordings, to test
    whether P(known) tracks how reliable and stable the answer is.
  - `odds_semantics`: stated odds under an explicit log-score rule, new
    spinner profiles, and a yes/no question per outcome.
  - `distractor_swap`: TriviaQA and PopQA with nearest versus pool-sampled
    wrong options.
- `kalshi_panel` experiment: settled KalshiBench v2 prediction markets
  (pinned revision; no licence declared, so evaluated locally only) asked in
  the yes/no news format with `known`, before and after the model's boundary.
- Four analyses:
  - `cue_controls`: the cue controls with intervals clustered by person and
    month, and stronger text-only models.
  - `forward_recalibration`: time-forward recalibrators that use the
    answer, dates in the question, the text and P(known).
  - `accuracy_trend`: news accuracy by quarter, change points that allow a
    short side, and trends.
  - `distractor_examples`: how the free-text benchmarks were converted to
    multiple choice, with examples.
- Nine robustness analyses (offline, from cached answers):
  - `simpleqa_clean`: SimpleQA Verified with and without the 88 numeric
    answers whose "acceptable range" note was copied into every option.
  - `dates_removed_robustness`: `known` against answer uncertainty on the
    date-removed news under item-validity subsets (optional hand labels via
    `date_edit_labels`, rule-based deadline labels and their agreement), and
    within strata of an out-of-fold text-only score.
  - `enough_overlap`: `enough` against lexical and entity overlap between
    question and paragraphs (strata, same-question pairs, grouped models).
  - `refusal_signal`: refusals as a signal of not knowing (per contrast,
    risk-coverage on one item set, cost-sensitive utility); degenerate for
    models that never refuse.
  - `placebo_boundaries`: contiguous placebo boundaries before the cutoff for
    the exact lower bounds, at matched sample sizes, with the change point
    optionally re-selected.
  - `cross_model_intervals`: intervals and paired cross-model differences for
    the main measurements (`--set models=Label=dir,...`).
  - `followup_calibration`: calibration of the follow-up probabilities as
    forecasts of each contrast's label (base rate, Brier and skill,
    SmoothECE, reliability bins) with unit-level bootstrap intervals.
  - `known_correctness`: `known` (and `p_max` for reference) scored as a
    probability of a correct answer on PopQA (all and per popularity fifth),
    the news with and without dates, all-four-wordings correctness and
    closed-book knowledge.
  - `split_change_point`: the news change point selected on half of each
    month's items (or on alternating months) and the gap, accuracy drop and
    recalibrated gap measured on the other half.

### Security

- Locked versions of six transitive dependencies raised past published
  advisories that fail `pip-audit`: aiohttp 3.14.5, certifi 2026.10.23,
  filelock 4.2.12, pillow 13.0.0, setuptools 84.2.1, virtualenv 21.15.9.
- Locked filelock raised to 4.7.0 and transformers to 5.25.0 (with
  huggingface-hub 2.8.0) past newer `pip-audit` advisories. The pillow
  advisory GHSA-rr9w-vmjp-9cg9 (a crash in ImageMath integer division) has
  no fixed release yet and is ignored in CI: pillow is only a matplotlib
  dependency here and ImageMath is never used.

### Fixed

- Blog links to other sites whose `href` starts on a new line in the
  source (the arXiv and code links at the top, three footnote links) now
  open in a new tab too.

## [0.1.2] - 2026-10-02

### Added

- `webflow_api.py snippet` prints the chart script tag, with its integrity
  hash, for the blog template's custom code; Webflow's Custom Code API does
  not accept site tokens.

### Changed

- The SmoothECE coverage simulation runs 400 datasets per condition by
  default, as in the published results (it was 300), so a rerun with the
  shipped configuration matches the paper.
- Blog post titles, summaries and Webflow slugs follow synthpop.ai's series
  style ("… (Post 1)", `-post-1`); `webflow_api.py push` links the parts
  under `/resources/` by default. The publishing guide carries the chart
  script line, checked against the build by a test.
- The blog post and the READMEs link to the paper on arXiv
  (<https://arxiv.org/abs/2610.01006>) instead of the PDF in the repository;
  the README has a BibTeX entry for citing it.
- Blog Part 2, from the rerun against the paper: the stated-odds error is
  "about 3 points" (2.97), and when few questions come from beyond the
  knowledge boundary the confidence threshold does "a little better" than
  the "not known" option, rather than winning outright (the rerun's
  interval includes zero).
- Blog prose, chart titles and captions, and diagram labels edited for a
  plainer style: fewer colons used as connectors, no rhetorical questions or
  filler adverbs, straight quotes, words instead of "=" in chart captions.
  No numbers or findings changed. `blog.js` changed, so the publishing
  guide's script line points at the next tag, v0.1.2.
- Blog section headings are a single numbered line ("1. We changed what Jev
  could know"): the label above each heading ("01 · The controlled test") is
  gone, and every section, including the conclusion and methods, is numbered
  to match the contents list.
- The three boxes under "Methods, limitations and provenance" start open.
- Links to other sites in the blog post open in a new tab; `build.py` adds
  `target="_blank" rel="noopener"` to every external link.
- Blog Part 2 opens with a real call, like Part 1: Jev puts 0.68 on an author
  for the made-up book "The Velbri Tide" but answers "Do you know?" with 0.23
  for "yes". A footnote gives the request ID and the unit
  (`knowledge_boundary`, `fab:author:7`) so the call can be rebuilt.
- Blog Part 2's section on asking about the case (now "Asking about the case
  worked better") explains both follow-up questions with an example: a
  two-fact question with complete or incomplete paragraphs, and the made-up
  Roskal Cup final played "last spring" or "next spring".

## [0.1.1] - 2026-10-01

### Added

- Blog post (Part 1 and Part 2) under `assets/blog/`, opening with a
  verifiable fair-die example.
- Webflow build of the blog post (`assets/blog/webflow.py`) and a Data API
  tool (`assets/blog/webflow_api.py`) that pushes the parts to a CMS
  collection as drafts and installs the chart script; dry run by default,
  never publishes.

## [0.1.0] - 2026-10-01

### Added

- First public release.
- Library and command-line interface to probe whether a decision API's
  probabilities track what it knows.
- Cache-first, budget-capped request client with an offline default and an
  explicit `--live` switch for paid calls.
- Deterministic fake backend for tests and the quick start.
- Calibration, ranking and distribution metrics with resampling-based
  inference.

[Unreleased]: https://github.com/Syntheme/beyond-answer-confidence/compare/v0.1.2...HEAD
[0.1.2]: https://github.com/Syntheme/beyond-answer-confidence/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/Syntheme/beyond-answer-confidence/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/Syntheme/beyond-answer-confidence/releases/tag/v0.1.0
