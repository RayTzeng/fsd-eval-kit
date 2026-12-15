# Aggregate views for the results page

Source: the user's doc "FullSpectrum: Beyond Rank" (https://claude.ai/artifact/Joym2SNBARpMo8j9JGsKm2, read 2026-12-02, rev 20).
Code: `aggregation.js` (ES5, paste into the template script). Check: `check_aggregation.py` (Python twin + Deno run of the JS).

## Shared definitions

For set s and model m: v = headline value (`res[m].hl`; `hl2` and `base.v2` when the page's plain-twin switch is on),
b = naive baseline (`base.v`), c = perfect score.

- c = 1 for higher-is-better metrics and c = 0 for error metrics (doc decision #2), COMET-22 included (#5).
- G-Eval (`geval_mean`, 1-5) has no stored baseline: b = 1 (scale floor) and c = 5 (#4).
- Normalised score: NS = max(-1, (v - b) / (c - b)). For error metrics this is 1 - v/b. The -1 floor is decision #6.
  0 = naive level, 1 = perfect, negative = below baseline. A set whose baseline is at or past the ceiling is skipped (none today).
- Unbounded metrics (MAE, RMSE, WER above 1, note error rate) need no extra rule: the floor caps their pull at -1.
  Without it, 91 model-set cells fall below -1 and one set (Covo-Audio FM-rate MAE 364 Hz, NS -110) moves a 293-set average by 0.38.
- Set list: every new view averages over the **common sets**, those where every shown model has a usable value
  (doc, Aggregation item 1). Today that is 293 of 296. The 3 G-Eval sets drop out because Qwen3-Omni, MOSS-Audio and Covo-Audio lack them.
  `setList: 'own'` switches to per-model lists. Mean rank keeps the page's current rule: each model is averaged over its own sets, and a set counts once 2+ models have values.
- Failed answers are already scored inside `hl` (high `fail` rates simply give low values), so the views add no failure rule.
  A missing `res` entry or a null `hl` counts as missing.
- Groups: each view returns per-family values over the same sets (`groupBy` can be any set field or function). Overall is a plain mean over sets, not a mean of family means (#3).
- Hidden models: every function takes the list of shown ids. The common set list is rebuilt from it, so hiding the 3 round-2 models brings the G-Eval sets back (296 sets).

## Views

| View | Per-set contribution | Aggregate | Depends on which models are shown? | What it shows that mean rank hides |
|---|---|---|---|---|
| **Normalised score** (doc proposal) | NS as above | mean over sets | only through the common set list | size of gaps: a 0.1-point gap and a 30-point gap no longer count the same; near-floor sets (room acoustics, 0.01-0.07 for all) stop spreading models over places 1-8 |
| **Above baseline** | 1 if v beats b by more than 10% of \|b\| (the page's "at or below naive" rule), else 0. `baseline:'maj'` uses the majority-class value | share of sets | no (set list only) | absolute competence: how often the model does better than a no-audio answer, whatever the others do |
| **Near the best** (performance profile at one δ) | 1 if NS ≥ max over shown models of NS − δ, δ = 0.05 | share of sets | yes (the best moves) | wins with ties: on sets where several models are equally good, all of them count, instead of one winner taking the set |
| **Clear-win rate** (margin-aware pairwise win rate) | mean over the other shown models of 1 (NS gap > δ), 0 (gap < −δ), 0.5 (otherwise) | mean over sets | yes | head-to-head order with noise-level gaps counted as ties |
| **Mean rank** (current) | 1 + number of shown models strictly better on v | mean over the model's own sets | yes | (reference) |
| Mean z-score (not recommended) | (v − mean) / SD over the shown models, sign flipped for error metrics, SD = population; all-equal set gives 0 | mean over sets | strongly | magnitude without a baseline, but a 1-point spread becomes ±1.5 SD (the doc's objection), so kept out of the toggle |

δ = 0.05 NS is 2.5 accuracy points on a set with a 0.50 random baseline, or 5 WER points against the empty-output baseline.

Not implemented, with the reason:
- Plain HELM mean win rate: with every model on every set it equals (N - mean midrank)/(N - 1), a linear rescaling of mean rank, so it adds nothing. Clear-win rate is the variant that differs.
- Bradley-Terry / Elo over sets: also ordinal. With 8 models and complete data it should track mean rank closely (not checked), and it needs fitting code.
- Baseline-to-best ((v − b)/(best − b)): the doc lists it with the objection that an in-pool best inflates tiny gaps on hard sets. It also conflicts with decision #2 (perfect-score ceiling).
- Family-weighted mean: decision #3 chose a plain mean over sets. Per-family values are still returned for the heatmap.
- Rank spread, bootstrap "places", noise-based ties, the Covo-Audio partial-run flag: decisions #7 and #8 are "no need for now".
- IRT: needs per-item outcomes.

## Values on today's data (data.json built 2026-12-02 14:50 CST, all 8 shown, headline metrics)

| Model | Mean rank | NS | NS unbounded | Above baseline | Near the best | Clear-win | z |
|---|---|---|---|---|---|---|---|
| Qwen3-Omni | 1.65 | 0.375 | 0.332 | 85.0% | 84.6% | 86.6% | 1.35 |
| Qwen2.5-Omni | 2.78 | 0.291 | 0.166 | 79.9% | 38.2% | 71.2% | 0.66 |
| MOSS-Audio | 4.20 | 0.209 | 0.160 | 74.4% | 14.0% | 52.7% | 0.06 |
| AF-Next | 4.64 | 0.190 | 0.051 | 64.8% | 14.7% | 47.6% | -0.08 |
| Kimi-Audio | 4.97 | 0.156 | -0.224 | 63.5% | 11.9% | 43.3% | -0.23 |
| AF3 | 5.05 | 0.150 | 0.060 | 63.5% | 12.3% | 40.4% | -0.29 |
| DeSTA2.5 | 5.92 | 0.121 | -0.043 | 48.8% | 11.3% | 32.8% | -0.59 |
| Covo-Audio | 6.45 | 0.056 | -0.554 | 44.0% | 7.8% | 25.4% | -0.88 |

The numbers reproduce the doc's figures: 91 cells below -1, Covo-Audio FM-rate NS -110.1, Kimi-Audio -0.22 and Covo-Audio -0.55 unbounded, and the unbounded scores without the Modulation MAE sets (0.35 / 0.29 / 0.19 / 0.16 / 0.09 / 0.11 / 0.07 / 0.00).

## Recommended toggle (`FSAgg.VIEWS` entries with `recommended: true`, in this order)

1. **Normalised score**: share of the gap from the naive baseline (0) to a perfect score (1) the model closes, averaged over sets. Below-baseline sets count as negative, down to -1.
2. **Above baseline**: share of sets where the model beats the naive baseline by more than 10% of its value.
3. **Near the best**: share of sets where the model is within 0.05 normalised score of the best shown model. Ties for first all count.
4. **Clear-win rate**: head-to-head against each other shown model, set by set. A win needs a gap above 0.05 normalised score; smaller gaps count as half.
5. **Mean rank**: average place among the shown models per set (1 = best). Ignores how large the gaps are. The doc keeps it as a secondary line for one release.

Each `VIEWS` entry carries `id, name, desc, higherIsBetter, recommended, format ('num2' | 'pct'), fn`.
Call `fn(activeSets(), shownIds, {plain: state.plain})`. It returns `{overall, groups, perSet, sets}`, where `overall[m] = {value, n}`.
