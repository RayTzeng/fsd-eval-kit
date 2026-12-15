# Naive baselines for the FullSpectrum scorecard (2026-12-01)

One reference number per scored eval set (296 sets, the `approved` list of `models/reports/summary_full.json`), for
the headline metric that `models/results/data.json` shows. Every baseline is an answer that needs **no audio**, and
every number is produced by the **real scorer**: the per-item forms (`core.score_item`) plus the set's own
`task_eval.json` aggregators (`metrics.compute`), i.e. exactly what `fsd_eval.run_eval.score_task` does, on all items
of the set (the full-set `p123_full` runs score the same items).

Files

| file | what |
|---|---|
| `baselines.json` | the deliverable: `{key: {headline, value, plain_value, method, desc, extra}}`; `extra.models_beaten` = how many models the baseline beats (and `majority_beats` for the majority-class value) |
| `baselines_core.json` | the same plus checks: item count, forms, Monte-Carlo check, per-seed values, failure rate, gold self-check |
| `flags.json` | sets where the baseline (or, separately, the majority-class value) beats at least half of the models |
| `crosscheck.json` | the in-process numbers re-scored by the command-line runner (`run_eval --only-predicted --include-draft`) |
| `compute_baselines.py` | all baselines except COMET (`python3 compute_baselines.py --jobs 16`, ~25 min on CPU) |
| `comet_runs.py` | the shuffled-gold COMET-22 runs: same predictions, `run_eval` with model metrics on CPU (~30 min per seed) |
| `crosscheck.py`, `assemble.py` | the CLI cross-check; merge + comparison with the models (writes `baselines.json`, `flags.json`) |
| `point_preds/<key>.jsonl` | the deterministic baseline predictions (empty / constant / none / one-speaker, and seed 0 of shuffled gold) |
| `comet_seed<s>_report.json` | the `run_eval` reports of the COMET seeds |

Regenerate (scripts not included in this kit; ask the authors): `compute_baselines.py` → `comet_runs.py` →
`crosscheck.py` → `assemble.py` (all CPU). All randomness is seeded (shuffles: seeds 0..N-1;
Monte-Carlo check: seeds 1000..1004), so the numbers are reproducible.

## Rules per metric family

| headline metric(s) | sets | method | baseline answer | why |
|---|---|---|---|---|
| accuracy (MCQ, yes/no, pick-a-recording, counts, clock hour, IFEval choice) | 182 | `uniform_random_option` | uniform random choice among the item's allowed answers; the **exact expected** accuracy | "random performance"; options vary per item, so it is averaged per item, not 1/k of the set |
| example_f1 on select-all items | 16 | `label_rate_random` | each listed option ticked independently with its label's rate of being correct in this set (exact expectation) | the user's multi-label rule; a uniform coin-flip per option is in `extra.uniform_random_subset` |
| pitch_accuracy (NSynth note), mirex_weighted (keys) | 1 + 2 | `uniform_random_option` | a random note among the pitches the set uses / a random key among the 24 major and minor keys (MIREX partial credit included) | same rule; the answer space is the set's label space |
| wer, cer, mer, per, pc_* (PC-WER/CER/MER), cpwer, sa_wer/sa_cer, note_error_rate | 38 | `empty_output` | an empty answer | the user's "WER 1.0"; the scorer counts it as a failure and scores it as an empty hypothesis (every reference token deleted), so the rate is exactly 1.0 (failure rate 1.0); `plain_value` holds the plain twin (also 1.0) |
| der, target-speaker diarization | 2 | `none_output` | "none" (the target never talks) | DER 1.0 (all speech missed); "one speaker over the whole clip" is worse here (1.25 / 1.06, in `extra`) |
| der, who-spoke-when diarization | 1 | `one_speaker_whole_clip` | `[0.00-<dur>] Speaker 1` | the textbook naive diarization answer; "none" gives 1.0 (in `extra.none_output`) |
| mae | 13 | `constant_median` | the set's median gold value for every item | the median is the constant that minimises absolute error; `extra.constant_mean_mae` gives the mean |
| rmse | 1 | `constant_mean` | the set's mean gold value | the mean minimises squared error |
| within_tol, acc1 (tempo), within_1st (F0) | 2 + 2 + 1 | `constant_median` | the set's median gold value | a constant guess, as asked for tolerance metrics |
| srcc, mean_aspect_srcc, mean_utt_srcc | 7 + 1 + 2 | `shuffled_gold` (10 seeds) | another item's gold rating (per aspect for QualiSpeech) | a constant has no rank correlation (NaN), shuffled gold gives the chance level, ~0 |
| comet22 | 9 | `shuffled_gold` (3 seeds) | another item's reference translation, same target language | the usual "random output" baseline for generation; COMET-22 run on CPU through `run_eval` |
| errant_f05, disfluency_f1, aos, wcsr_majmin, example_f1 (NSynth note sets) | 5 | `shuffled_gold` (3 seeds) | another item's reference answer | structured outputs with no meaningful "random" generator; another item's real answer is a plausible, audio-free one |
| event_f1, psds1, onset_f1, f_measure (beats) | 3 + 2 + 1 + 2 | `shuffled_gold` (3 seeds) | another clip's reference times, its k-th label mapped onto this item's k-th listed label | the empty answer ("none" everywhere) is degenerate here: it scores exactly 0 by construction (in `extra.none_or_empty`) |
| geval_mean | 3 | `not_computed` | — | G-Eval needs the GPU judge; left null. `extra` has shuffled-gold ROUGE-1/2/L instead |

Details of the closed-answer rule (`uniform_random_option`)

- The allowed answers per form: MCQ = every option letter; yes/no = yes, no; `l2_pick` = every recording 1..n (plus
  "none" when allowed); `l2_ifeval` = every option, written in the requested format; `number` items in accuracy sets
  (all are counts) = the distinct gold counts of the set that fall inside the item's valid range `[lo, hi]`;
  `l4_c_hour` = 1..12; `l5_key` = 24 keys; `l5_note` = the pitches occurring as gold in the set; select-all items
  (inside accuracy sets) = every non-empty subset of the options (plus "none" when the item allows it), uniformly.
- Exact, not sampled: every allowed answer of every item is scored through the form and weighted by its probability.
  Check: a 5-seed Monte-Carlo run of the full aggregator pipeline agrees (mean |difference| 0.006 over 201 sets,
  largest 0.047 on a 5-seed run; 40-seed reruns of the largest gaps agree within 2 standard errors).
- `extra.majority_class`: always the set's most frequent gold answer (yes/no; option text for MCQ when it is among
  the item's options; the most frequent count per valid range; the most frequent recording position, key, note,
  hour), else the uniform guess. For select-all items: tick every option whose label is correct in at least half
  of the items that offer it (else the single most often correct option). It is computed on the eval set itself
  (an oracle prior), so it is an upper bound of what a prior-only guesser could do.
- `label_rate_random` rates: P(option text is correct | offered) over the set's select-all items; labels offered in
  fewer than 20 items (item-specific options such as L2-Arctic words) use the set-level rate, so the rate never
  leaks a single item's answer.

## Special cases

- Ali_Meeting__SpeakerDiarization: headline uses "one speaker over the whole clip" (DER 0.270), not "none" (1.0);
  it beats every model (see flags).
- Diarization extras: `shuffled_gold` DER is given too (1.02 / 0.99 / 0.72).
- Slakh2100__ChordTranscription: shuffled gold 0.055; extras: "N" (no chord) over the whole clip 0.021, the most
  common chord (G major) over the whole clip 0.130.
- SpeakAndImprove2025__SpokenGrammaticalErrorUnderstanding: shuffled gold F0.5 0.002; an empty answer and even the
  fluent source transcript itself (no edits, which would need the audio) both give 0.0, because ERRANT F0.5 is 0
  without proposed edits.
- AudioSet-Strong__SoundEventDetection: psds1 is 0.0 for shuffled gold as well as for "none" (no detection
  survives the 0.7 intersection criteria).
- COMET-22 is not 0 for unrelated sentences: shuffled gold scores 0.38-0.44, every model is above it (COMET-22 compresses the low end), so
  the COMET baseline is a meaningful floor, not 0.
- Error-rate forms (`text_edit`, `l1_*`, `l3_emo_asr`, `l3_cond_asr`, `l5_note_seq`): an empty answer is a scorer
  **failure** (failure rate 1.0) but is scored as an empty hypothesis, so the reported rate is 1.0 and comparable.
- The empty answer cannot score below 1.0 only because insertions are 0; models that hallucinate text get error
  rates above 1.0 and then lose to it (flags below).
- Gold self-check: the gold answers themselves score perfectly on every set except the regression sets where the
  gold text is rounded (REVERB C50/DRR/T60, AVID: MAE 0.01-0.25 for the gold string, since models are compared with
  the unrounded `gold_value`) and PAM SRCC 0.9999 (ties). Not a baseline issue, noted for completeness.

## Not computed

- MediaSum__ConciseSpeechSummarization, MediaSum__DetailedSpeechSummarization,
  Spoken-DREAM__SpeechDialogueSummarization (geval_mean): value null; G-Eval needs the GPU judge. Shuffled-gold
  ROUGE is in `extra` (ROUGE-L 0.097 / 0.119 / 0.159).

## Flags: baseline beats at least half of the models

Models compared: the 7 models with >= 50 scored items on the set (the '|native' variants and Covo-Audio, 6 items
per set, are left out; Qwen3-Omni and MOSS-Audio are partial runs of ~200-350 items per set, so their numbers come from a subset of the items the baseline uses). See `flags.json` for every model's number.

**Error rates and DER: the empty / "none" answer beats models whose output adds more errors than it removes (insertions, hallucinated or mis-attributed text give rates above 1.0)** (13)

| set | metric | baseline | models beaten | model range |
|---|---|---|---|---|
| AMI__MultiTargetSpeakerASR | pc_sa_wer | 1.000 | 7/7 | 1.460-2.027 |
| AMI__TargetSpeakerASR | pc_wer | 1.000 | 6/7 | 0.994-1.619 |
| AMI__TargetSpeakerDiarization | der | 1.000 | 6/7 | 0.997-1.044 |
| Ali_Meeting__MultiTargetSpeakerASR | pc_sa_cer | 1.000 | 7/7 | 1.516-2.174 |
| Ali_Meeting__SpeakerDiarization | der | 0.270 | 7/7 | 0.387-0.931 |
| Ali_Meeting__TargetSpeakerASR | pc_cer | 1.000 | 6/7 | 0.976-2.195 |
| Ali_Meeting__TargetSpeakerDiarization | der | 1.000 | 4/7 | 0.921-1.045 |
| LibriSpeech__InstructionFollowingASR_TimeInterval | pc_wer | 1.000 | 4/7 | 0.569-1.293 |
| MulJam2__AutomaticLyricsTranscription | wer | 1.000 | 4/7 | 0.393-2.462 |
| NSynth__MelodyExtraction | note_error_rate | 1.000 | 7/7 | 1.274-13.046 |
| ParaSpeechCaps__EmotionAwareASR | pc_wer | 1.000 | 5/7 | 0.890-1.500 |
| Slakh2100__MelodyExtraction | note_error_rate | 1.000 | 7/7 | 1.354-5.719 |
| VocalSet__MelodyExtraction | note_error_rate | 1.000 | 7/7 | 1.138-4.809 |

**Regression: a constant (the set median, or the mean for RMSE) beats the models; the models' numeric estimates carry less information than the label prior** (16)

| set | metric | baseline | models beaten | model range |
|---|---|---|---|---|
| AVID__SoundPressureLevelEstimation | mae | 7.129 | 7/7 | 19.574-27.768 |
| HarmonixSet__MusicExcerptLocalization | within_tol | 0.015 | 6/7 | 0.000-0.059 |
| JamendoMaxCap__MusicExcerptLocalization | within_tol | 0.010 | 4/7 | 0.005-0.020 |
| LibriSpeech__SpeakingRateEstimation | mae | 21.365 | 7/7 | 29.564-144.505 |
| LibriSpeech__WordCounting | mae | 10.097 | 5/7 | 7.359-15.405 |
| Modulation__AMRateEstimation | mae | 3.692 | 7/7 | 8.330-177.182 |
| Modulation__BeatRateEstimation | mae | 4.280 | 6/7 | 4.250-56.365 |
| Modulation__FMRateEstimation | mae | 3.277 | 7/7 | 7.954-139.836 |
| REVERB__ClarityIndexEstimation_Music | mae | 6.390 | 7/7 | 8.476-45.037 |
| REVERB__ClarityIndexEstimation_Speech | mae | 5.278 | 7/7 | 5.665-26.492 |
| REVERB__DirectToReverberantRatioEstimation_Music | mae | 3.616 | 7/7 | 8.213-16.316 |
| REVERB__DirectToReverberantRatioEstimation_Speech | mae | 3.716 | 7/7 | 6.807-13.502 |
| REVERB__ReverberationTimeEstimation_Music | mae | 1.183 | 7/7 | 1.301-1.874 |
| REVERB__ReverberationTimeEstimation_Speech | mae | 1.162 | 6/7 | 1.020-1.893 |
| SpeakAndImprove2025__ProficiencyEstimation_ByParts | rmse | 0.718 | 7/7 | 0.768-1.407 |
| VIMSketch__ImitationClosenessRatingEstimation | mae | 19.632 | 7/7 | 21.723-47.758 |

**Closed answers: the models are at or below a random guess** (12)

| set | metric | baseline | models beaten | model range |
|---|---|---|---|---|
| EasyCall__DysarthriaSeverityEstimation | accuracy | 0.221 | 4/7 | 0.142-0.370 |
| GiantStepKeys__HarmonicMixCompatibility | accuracy | 0.453 | 6/7 | 0.293-0.454 |
| L2-Arctic__MispronunciationDetection | example_f1 | 0.412 | 7/7 | 0.178-0.399 |
| NSynth__MultiLabelMusicalNoteClassification | example_f1 | 0.068 | 4/7 | 0.031-0.279 |
| ParaSpeechCaps__StressMeaningChoice | accuracy | 0.405 | 4/7 | 0.324-0.500 |
| SEP28K__StutteringTypeClassification | example_f1 | 0.358 | 4/7 | 0.197-0.591 |
| Slakh2100__RemovedInstrumentIdentification | example_f1 | 0.292 | 6/7 | 0.140-0.376 |
| Slakh2100__StemMixMatching | accuracy | 0.445 | 4/7 | 0.423-0.453 |
| Stress17K__StressedSpeechComparison | accuracy | 0.278 | 4/7 | 0.234-0.338 |
| TempoComparison__PitchLoudnessTempoContourDescription | accuracy | 0.192 | 4/7 | 0.174-0.214 |
| TinyStress__StressMeaningChoice | accuracy | 0.420 | 4/7 | 0.377-0.469 |
| VocalSound__NonSpeechSpeakerVerification | accuracy | 0.500 | 4/7 | 0.428-0.543 |

**Timing and structured outputs: the models are near 0 and another clip's reference answer scores higher** (8)

| set | metric | baseline | models beaten | model range |
|---|---|---|---|---|
| AudioSet-Strong__AudioQueriedSoundEventLocalization | event_f1 | 0.025 | 6/7 | 0.008-0.034 |
| HarmonixSet__BeatAndDownbeatTracking | f_measure | 0.146 | 5/7 | 0.066-0.165 |
| NMSQA__AnswerSpanLocalization | aos | 0.083 | 4/7 | 0.013-0.159 |
| Slakh2100__BeatAndDownbeatTracking | f_measure | 0.151 | 5/7 | 0.062-0.166 |
| Slakh2100__ChordTranscription | wcsr_majmin | 0.055 | 5/7 | 0.015-0.148 |
| Slakh2100__DrumHitDetection | onset_f1 | 0.080 | 6/7 | 0.052-0.086 |
| Slakh2100__InstrumentQueriedLocalization | event_f1 | 0.050 | 6/7 | 0.000-0.144 |
| SpeakAndImprove2025__DisfluencyMarkedASR | disfluency_f1 | 0.153 | 6/7 | 0.007-0.283 |

Worth the user's attention (not explained by models adding errors or by a weak regression head):
- Ali_Meeting__SpeakerDiarization: "one speaker over the whole clip" (DER 0.270) beats all 7 models; the models' turn lists are worse than not segmenting at all.
- L2-Arctic__MispronunciationDetection: random ticks at the label rate (example_f1 0.412) beat all 7 models; select-all answers by the models are worse than chance on the word options.
- VocalSound__NonSpeechSpeakerVerification (0.500), GiantStepKeys__HarmonicMixCompatibility, Slakh2100__StemMixMatching, Stress17K / TinyStress / ParaSpeechCaps stress-meaning choice, EasyCall__DysarthriaSeverityEstimation, TempoComparison__PitchLoudnessTempoContourDescription: 4-6 of 7 models at or below uniform random; check for answer-position bias or a constant answer.

## Majority class beats at least half of the models (uniform guess does not): 51 sets

The majority-class value is an oracle prior (computed on the eval set). These are label-prior signals rather than baseline problems; the largest gaps:

| set | uniform | majority | models beaten by majority |
|---|---|---|---|
| HarmonixSet__TimeSignatureClassification | 0.369 | 0.726 | 5/7 |
| MELD__EmotionRecognition | 0.132 | 0.455 | 4/7 |
| GLOBE__EnglishAccentClassification | 0.192 | 0.509 | 5/7 |
| MELD__EmotionStructureUnderstanding | 0.159 | 0.421 | 7/7 |
| UASpeech__DysarthriaSeverityEstimation | 0.180 | 0.405 | 6/7 |
| GLOBE__SpeakerAgeEstimation | 0.131 | 0.319 | 5/7 |
| MUStARD++__SarcasmTypeClassification | 0.264 | 0.437 | 7/7 |
| ParaSpeechCaps__DegradedCopyDetection | 0.328 | 0.500 | 5/7 |
| Slakh2100__DegradedCopyDetection | 0.332 | 0.497 | 5/7 |
| LibriSpeech__SpeechPauseAnalysis | 0.272 | 0.436 | 7/7 |
| REVERB__RoomAcousticsComparison | 0.319 | 0.480 | 4/7 |
| NSynth__DegradedCopyDetection | 0.328 | 0.488 | 5/7 |
| NotSoFar__SpeakerCounting | 0.141 | 0.298 | 6/7 |
| UASpeech__DysarthriaTypeClassification | 0.218 | 0.374 | 5/7 |
| EasyCall__DysarthriaTypeClassification | 0.288 | 0.441 | 6/7 |
| MUStARD++__EmotionRecognitionInSarcasticSpeech | 0.139 | 0.291 | 6/7 |
| MTG-Jamendo__MusicMoodThemeClassification | 0.554 | 0.689 | 5/7 |
| NewSynthetic__ReversedAudioDetection | 0.386 | 0.520 | 7/7 |
| LoudnessComparison__LoudnessPattern | 0.204 | 0.332 | 4/7 |
| NotSoFar__LaughterAttribution | 0.352 | 0.477 | 5/7 |
| PitchComparison__PitchPattern | 0.208 | 0.317 | 4/7 |
| TemporalMasking__TransientDetection | 0.417 | 0.518 | 6/7 |
| SpatialAudio__SpatialAudioComparison | 0.380 | 0.476 | 6/7 |
| SpeakAndImprove2025__MispronunciationDetection | 0.426 | 0.513 | 6/7 |
| PitchComparison__SingleAudio | 0.199 | 0.277 | 4/7 |
| TempoComparison__SingleAudio | 0.309 | 0.382 | 5/7 |
| VocalSet__VocalDynamicsClassification | 0.393 | 0.465 | 6/7 |
| ParaSpeechCaps__UtteranceLevelLoudnessAnalysis | 0.418 | 0.488 | 6/7 |
| TemporalMasking__TemporalMaskingDetection | 0.341 | 0.408 | 6/7 |
| Ali_Meeting__ConversationDynamics | 0.339 | 0.404 | 4/7 |
| ASVspoof2024__VoiceAuthenticityClassification | 0.333 | 0.397 | 5/7 |
| NotSoFar__ConversationDynamics | 0.280 | 0.341 | 4/7 |
| Stress17K__StressedSpeechUnderstanding | 0.375 | 0.435 | 7/7 |
| NewSynthetic__MistuningDetection | 0.457 | 0.516 | 5/7 |
| SpatialAudio__SoundSourceLocalization | 0.083 | 0.140 | 7/7 |
| AMI__ConversationDynamics | 0.309 | 0.366 | 5/7 |
| ParaSpeechCaps__UtteranceLevelDurationAnalysis | 0.361 | 0.414 | 6/7 |
| Slakh2100__MusicTemporalUnderstanding | 0.357 | 0.408 | 5/7 |
| ParaSpeechCaps__UtteranceLevelPitchAnalysis | 0.409 | 0.460 | 5/7 |
| GLOBE__SpeakerAttributeComparison | 0.333 | 0.380 | 4/7 |
| LibriSpeech__SpeakingRateComparison | 0.394 | 0.440 | 5/7 |
| BVCC__QualityPreferencePair | 0.323 | 0.366 | 4/7 |
| AMI__CloseTalkOrFarFieldDetection | 0.481 | 0.523 | 4/7 |
| iNatSounds__SpeciesPairComparison | 0.437 | 0.471 | 4/7 |
| TempoComparison__TempoLoudnessJointComparison | 0.193 | 0.223 | 4/7 |
| DurationComparison__DurationLoudnessJointComparison | 0.194 | 0.222 | 4/7 |
| AudioSet-Strong__TimeAwareTextToAudioRetrieval | 0.429 | 0.457 | 4/7 |
| LibriSpeech__UtteranceContinuationClassification | 0.451 | 0.479 | 5/7 |
| ParaSpeechCaps__WordLevelLoudnessAnalysis | 0.346 | 0.368 | 5/7 |
| SpatialAudio__SpatialReasoningQA | 0.500 | 0.520 | 6/7 |
| VoxCeleb1__SpeakerSimilarityComparison | 0.500 | 0.518 | 5/7 |
