> **The internal build contract of the eval suite**, kept for reference: how every eval set was built, its size
> rule, item schema and metric rules. Paths are anonymised (`<kit>` = the original eval folder). The released eval
> sets are final: do not rebuild them (see README.md).

# FullSpectrum eval suite: lane spec (orchestrator, 2026-11-19)

This is the binding contract for every eval lane. User decisions are quoted where they set a rule. The
memory file `eval-suite-build.md` has the history.

## 1. What is built

For each **eval unit** (= one registry task `QA/<Dataset>/<Task>`, key `<Dataset>__<Task>`, listed in
`eval/units.json` with its lane), build `eval/tasks/<key>/`:

| File | Content |
|---|---|
| `build_eval.py` | Deterministic builder: test rows → selection → eval items. Re-running it gives byte-identical output. |
| `eval_templates.jsonl` | The eval question templates: `template_id`, `question_template`, plus any fields you use. |
| `eval.jsonl` | The eval items (schema in §4). |
| `task_eval.json` | Metric definition and size record (schema in §5), written by `fsd_eval.build.write_task`. |
| `cases.jsonl` | Example outputs with their expected verdicts (§7). They are shown on the review page and checked by `fsd_eval.check_cases`. |
| `README.md` | Short: eval form, metric, why the metric is standard for the task, gold source, any eligibility filter, known caveats. |

Units with no test split (`status: no_test` in units.json) are skipped. The user wants them **listed** on
the review page, so do nothing for them.

## 2. Size rule (user)

"1000 QA samples or 10 hours of audio or the dataset's test set is exhausted, whichever comes first. Yet
each task should have at least 100 testing QA samples." The user chose one question per clip, with top-up.

Always use `fsd_eval.build.select(key, rows, eligible)`. It shuffles clips with md5(key|clip) and takes
one row per clip. It stops at 1000 items, or at the clip that would pass 10 h of loaded audio (once at
least 100 items are in), or when the clips run out. When fewer than 100 clips exist, it tops up with more
rows on the same clips. `eligible` may drop rows whose metadata can't support your eval form. Say why in
`notes`, and never use it to cherry-pick easy items. The source is ONLY the task's `test.jsonl.gz`;
never use dev or train.

**Amendment (user, 2026-11-21): dense fill for sets capped at 10 h.** When `select()` stops at `cap_10h`, use
`fsd_eval.build.select_dense(key, rows, eligible, qkey)`. It fills the 10 h with several *distinct* questions per clip,
toward 1000 items.
- `qkey(row)` returns what the row asks: its target, not its wording. Examples: the passage question, the
  sub-question type plus its argument, the lyric line, the probe label.
- Rows of one clip with the same qkey count once. Repeats of one target are not added (user: "distinct questions
  only"). A task whose rows on a clip all share one target keeps one question per clip; pass `qkey=None` or let
  select_dense detect it.
- Clips are ranked by distinct questions per second of audio, ties broken by md5.
- Each clip gives at most `cap` questions. cap is the smallest value from 5 to 10 that reaches 1000 items (user:
  "max 5-10 per clip"); if none does, it is 10.
- Sets that stop at 1000 or run out of clips are unchanged (user: "only the 10 h-capped sets").

## 3. Eval questions (user decisions)

- **New eval templates for every task.** Don't reuse the training question wording verbatim. Write a
  dedicated set: "each task should have at least 50, ideally 100~150 different templates, can be even
  more if available, which is encouraged."
  - Composition (lead-in × ask × format line, with slot paraphrases) is fine, as long as the questions
    read naturally.
  - `write_task` warns below 50.
  - If a task really can't reach 50 natural templates, say so in the report with the reason. The user
    asked to be told.
- **Every question ends with an explicit format line** stating exactly what to output. Examples: "Answer
  with the letter of the correct option.", "Reply with the letters of all correct options, separated by
  commas.", "Answer yes or no.", "Give the number of speakers as a digit.", "Write only the transcript.",
  "Give the time in seconds with two decimals." The format line defines what a failure is, so the parser
  must accept what it asks for.
- **Closed forms for label-type answers.** The user prefers closed forms because "direct questions...
  might eventually need the help for LLM-as-a-judge".
  - Labels, names, categories and short-answer QA become multiple choice with **2 to 10 options**. The
    count may vary per item.
  - **Multi-answer multiple choice is encouraged**: select-all, or "which statements are true" with
    several correct.
  - A small label space may be shown in full as the options.
  - Yes/no probes are allowed but usually weaker. If you use them, keep the yes share within 0.35-0.65.
- **Open output only where the standard metric is rule-based on free output.** That covers ASR
  (WER/CER/MER), translation (BLEU/chrF), captioning (SPIDEr family), summarisation (ROUGE),
  timestamps / onsets / beats / chords / notes / segments (mir_eval, sed_eval or tolerance rules),
  numbers (MAE/PCC/accuracy within tolerance) and GEC (ERRANT). Pin the output format in the format line.
- **One headline metric per task** with one meaning. Several forms may share a task "as long as they use
  the same rule-based evaluation script and the reported number make sense". Accuracy over a mix of
  single- and multi-answer MCQ (multi = exact set) is fine. Accuracy mixed with WER is not.
- **The house wording rules still apply** (`summary/standing_rules.md`):
  - no dataset, corpus or ontology names (6b);
  - self-contained questions that name the audio, the action and every label token;
  - times on the 0.05 s grid, with comparisons and thresholds at margins ≥ 0.1 s (18);
  - option balance (8): no option text correct in more than 90% of the times it is shown, or in 0%;
    letters shuffled per item;
  - the task's existing multi-audio reference conventions (`multi-audio-template-conventions`,
    `qa-audio-tag-placeholder-rule`);
  - the 11-16 answer-format house rules (`qa-instruction-conflict-house-rules`).

  `write_task` prints option-balance and yes-share warnings. Fix them or justify them.
- **Gold comes from the test row's metadata** (the label, value, times...), not from the training answer
  text. The exception is open-output tasks, where the reference is the corpus text (transcript,
  translation, caption). Use the display names and canonical spellings the task's own QA uses, from its
  helpers, `label_semantics.json` and display modules.
- **Distractors** come from the task's real label space. Draw them in proportion to the label priors in
  the selected set (rule 8). They must be definitely wrong for this item, so respect related/overlapping
  labels the way the task's QA does (rule 9, the task's README).

## 4. Item schema (`fsd_eval.build.make_item`)

```json
{"eval_id": "<key>__00042", "key": "<key>", "question": "...ends with the format line",
 "audio": [ {"path": ..., "start_time": ..., "end_time": ..., "loaded_duration": ...}, ... ],
 "gold": "<the reference answer text, i.e. an ideal model output>",
 "score": {"form": "<form>", ...form parameters...},
 "template_id": "...", "source": {"test_row": <0-based line in test.jsonl.gz>}}
```

- `audio` is the test row's `metadata.audio_load`, unchanged (`build.audio_of`).
- `gold` must score as correct (or as a perfect `scored`) under its own form. `write_task` refuses
  otherwise.
- `score.form` names a registered form in `fsd_eval/core.py` or `fsd_eval/forms/`.

## 5. Built-in forms (fsd_eval/core.py)

| form | params | parse (lenient, house rules) | fail when |
|---|---|---|---|
| `mcq_single` | `options` [texts, letter order], `gold_letter`, opt. `gold_class` | leading letter ("B", "(B)", "B.", "B) text"), else bracketed letter or "answer is B", else a unique option text | empty or refusal; no letter or text; a letter that isn't an option; several letters |
| `mcq_multi` | `options`, `gold_letters`, opt. `allow_none` | letter list ("A, C", "(A) and (C)", "A C"), or option texts | as above. Correct = exact set; value = per-item F1 |
| `yesno` | `gold_yesno` | leading yes/no token, else one unambiguous yes/no word | no verdict |
| `label` | `labels` (all shown in the question), `gold_label`, opt. `synonyms` | exact normalised label, else exactly one listed label as a whole phrase | none, or several, of the listed labels |
| `number` | `gold_value`, `tol`, `rel_tol`, `grid`, `lo`/`hi` | first number (digits or spelled ≤ 99) | no number, or outside [lo, hi] |
| `text_edit` | `norm` (english / basic / lower_punct / none), `unit` (word / char / mixed) | strips one "Sure, here is the transcript:" preamble and quotes | empty or refusal, scored as an empty hypothesis |
| `text_free` | opt. `refs` (extra references) | same clean-up | empty or refusal, scored as an empty hypothesis |

**Failure rule (user):** one failure rate, meaning an unparseable output. A failure counts as wrong for
accuracy and F1. It counts as an empty hypothesis for WER, BLEU, chrF, ROUGE and the caption metrics, and
is left out of MAE, RMSE and correlations (the rate is printed beside them).

**New forms** (timestamps, event lists, note or chord sequences, word-time lists, speaker-attributed
transcripts...) go in your lane's module `fsd_eval/forms/<lane>_<topic>.py`, which is auto-imported.
Rules for them:

- Pure Python: stdlib + `regex` only.
- Return `core.result(...)` / `core.fail(...)`.
- Document params, parse and fail rules in the docstring.
- **Every form needs a JavaScript twin** in `fsd_eval/web/forms_<same module name>.js`, because the
  review page scores typed answers in the browser. It must pass `tools/parity.py`; the orchestrator will
  tell you when that tool is ready.

Don't edit core.py, metrics.py or build.py. Ask the orchestrator for changes there.

## 6. Metrics (`task_eval.json` → `metrics`)

```json
"forms": ["mcq_single"],
"headline": {"name": "accuracy", "higher_is_better": true},
"metrics": [{"aggregator": "accuracy"}, {"aggregator": "macro_f1"}],
"metric_text": "markdown shown on the page: what is computed, over what, how failures count",
"why_metric": "why this is the commonly used metric for this task (name papers / challenges / toolkits)",
"size": <select() stats>, "notes": [...]
```

- Built-in aggregators (`fsd_eval/metrics.py`):
  - `accuracy`, `macro_f1`, `balanced_accuracy`, `binary_f1(positive=)`;
  - `set_scores` (exact_set_accuracy, example_f1);
  - `regression` (mae, rmse, pcc, srcc, within_tol);
  - `error_rate(name=wer|cer|mer)` (corpus rate);
  - `bleu_chrf(tokenize=)`, `rouge`;
  - `caption` (BLEU-1..4, METEOR, ROUGE-L, CIDEr-D, SPICE, SPIDEr).
- New aggregators go in `fsd_eval/metric_ext/<lane>_<topic>.py` with `@metric('name')`, wrapping the
  standard package (meeteval for cpWER/tcpWER, sed_eval, mir_eval, errant...). Never write a home-made
  approximation when a standard implementation exists.
- The headline `name` must be a key the aggregators return.
- Metrics must be rule-based and reproducible: no LLM judge, no embedding models (no COMET, BERTScore,
  FENSE or CLAP score).

## 7. Cases (`cases.jsonl`)

Each line: `{"eval_id", "prediction", "expect": "correct|incorrect|fail|scored", "expect_value"?, "note"}`.

- Cover, with real items from your eval.jsonl:
  - the exact format the line asks for;
  - every lenient variant you accept (letter with text, option text alone, "2" vs "two", quotes,
    preambles...);
  - near-misses that are wrong;
  - at least 3 failures (empty, refusal, out-of-range letter or label, no number, malformed sequence...).
- Minimum: 3 fail, plus either 3 correct + 3 incorrect, or 3 scored. Aim for 10-20 per task.
- Each `note` says in plain words what the case shows. The user reads them on the page.
- `python3 -m fsd_eval.check_cases <key>` must print OK. It also runs your metrics on the gold outputs
  and on all-empty outputs.

## 8. Workflow and reporting

1. Read the task's README, done_report.md, qa_config.json and helpers, and look at its test rows. Note
   which metadata fields hold the gold.
2. Decide form + metric (§3, §6). Write build_eval.py, the templates, cases and README.
3. Run `python3 tasks/<key>/build_eval.py` and `python3 -m fsd_eval.check_cases <key>`.
4. **Pilot first:** build 2 representative tasks of your lane, then report to the orchestrator: form,
   metric and why, template count, 3 rendered example questions each, cases summary, size line, and
   open questions. Then continue through the rest of your lane unless told to stop. Report again after
   every ~10 tasks with the same summary per task. Report design decisions you are unsure about instead
   of guessing. The orchestrator relays them to the user.
5. `task_eval.json` status stays `draft`. Only the orchestrator sets `approved`, after the user's
   review on the atlas Evaluation page.

## 9. Boundaries

- Write only under `eval/tasks/<your keys>/` and your own `fsd_eval/forms/<lane>_*.py`,
  `fsd_eval/web/forms_<lane>_*.js` and `fsd_eval/metric_ext/<lane>_*.py`.
- Never modify `QA/`, `metadata/`, the atlas, or another lane's files. Never delete anything: ask the
  orchestrator.
- Every shell command starts with `source <main venv>/bin/activate`.
- No pip installs: ask the orchestrator.
- No `pkill` or `pgrep -f`.
- Use `$CLAUDE_JOB_DIR/tmp` or your own scratch folder for temporary files.
- No LLM or model calls while building items or scoring.

## 10. JavaScript twins and parity (added 2026-11-19)

The atlas Evaluation page scores typed answers in the browser with `fsd_eval/web/score.js`, a line-by-line
port of core.py and of the vendored Whisper normalisers. Every lane form needs a twin
`fsd_eval/web/forms_<module>.js`, written like this:

```js
(function (S) {
  'use strict';
  var U = S.util, result = S.result, fail = S.fail;
  S.FORMS.l5_key = function (sp, gold, pred) { /* same logic as the Python form */ };
})(FSDScore);
```

Mirror Python exactly:
- **Regex classes are Unicode in Python.** Python's `\w`, `\b`, `\d` and `\s` are Unicode-aware in str patterns,
  so use `U.rx(src, flags)` (adds `u`) with `U.W`, `U.B`, `U.D`, `U.WS`; never bare JS `\b`, `\w` or `\d`.
- **Whitespace.** `str.split()` is `U.pySplit` and `str.strip()` is `U.pyStrip`.
- **Text clean-up.** Use `U.normLabel`, `U.stripWrappers`, `U.isRefusal`, `U.parseNumber`, `U.normaliseText`,
  `U.tokens` and `U.editOps`, the twins of the core helpers.
- **Rounding.** Python `round()` is half-to-even (`U.pyRound`), and `'%g'` is `U.fmtG`.
- **Numbers.** JSON drops the float/int distinction, so compare numbers, not their text.
- **Results.** Return the same `status`, `parsed` (JSON-equal) and `value` (within 1e-9). The `detail`
  text should match too, but a mismatch there is only reported as a note.

Check with `python3 tools/parity.py --keys <your keys>`. It replays every case plus generated variants of
your items through both scorers with deno, and it must print `0 mismatches` and no `NO JS TWIN` line for
your forms. A task is published on the review page only after its forms pass parity.

Corpus-level aggregators (metric_ext) need no twin.
