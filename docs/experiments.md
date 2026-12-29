# Experiment log

One entry per experiment, newest last. Only results that were actually run and are reproducible from this repository.
The extraction benchmark's full record (data, protocol, every candidate) is `research/README.md`; entries here summarise it.

Machine for every timing below: Intel Core i7-13620H (10 cores), 15.7 GB RAM, integrated graphics, Windows 11, Python 3.13.
No GPU. Timings marked *under load* were taken while a language-model run was using the disk and memory and are not valid
latency figures.

---

## EXP-01 to EXP-04: creation extraction (summary; detail in `research/README.md`)

| ID | Candidate | Data | Result | Decision |
|---|---|---|---|---|
| EXP-01 | Rules v1 (`rule_based_extractor.py`, id `60c52dd6c5a2`) | `test`, 75 headline, run once 2026-10-07 | 0 unsafe, 61 fully correct, recall 84.9% | Baseline |
| EXP-02 | Rules v1.1 (`58e4fc6a3314`) and C2 = v1.1 + logistic regression on bge-small embeddings (`c9db446308f2`) | `test` (75) and `test2` (51), each once, 2026-10-13 | `test2`: unsafe v1 4, v1.1 6, C2 6; fully correct 27 / 31 / 31. C2 identical to v1.1 on both sets (0 of 75 and 0 of 51 differ) | Pre-registered rule **not met**. C2 not worth 750 MB and 45 ms for no measured gain |
| EXP-03 | Rules v1.2 (`0e0ef1f165d4`), frozen 2026-10-14 | `test3` (54 headline, blind) and `test`, run once 2026-10-22, opened 2026-11-13 | See EXP-10 | See EXP-10 |
| EXP-04 | C3 = v1.2 + Qwen2.5 as a closed-set scorer | Selection EXP-08, held-out run EXP-10 | Identical to v1.2 | No measurable effect |

Reproduction check, 2026-11-13: the three evaluator self-tests pass (20 + 31 + 9 checks) and v1, v1.1 and v1.2 give their
recorded development numbers again (v1.2: `dev` 66/66, `dev2` 101/101, `test2` 50/51 with 0 unsafe; all in-sample).

---

## EXP-05: how much of a v1-style correction score is repetition (2026-11-13)

- **Question.** The v1 report gave 299/300 for correction classification. Is that a generalisation figure?
- **Data.** The only v1 dataset left on disk: `backend/dataset.json` of the June 2026 app (archived copy), 300 generated
  rows, 6 labels (CANCEL 50, DELETE_LAST 40, REPLACE_TRANSACTION 50, AMOUNT_CORRECTION 50, CATEGORY_CORRECTION 50,
  NORMAL_TRANSACTION 60). The 500-sample intent set and the 2,695-utterance set named in v1 documents are no longer on disk
  and could not be audited.
- **Finding.** 192 unique texts in 300 rows (108 rows repeat an earlier text; "delete my last transaction" occurs 8 times);
  134 templates once numbers are masked; DELETE_LAST has 8 distinct wordings and CANCEL 10. No text carries two labels.
  In a random 5-fold split, 48% of test rows have their exact text in the training fold.

| Protocol (TF-IDF 1-2 grams, 5-fold) | Logistic regression | Linear SVM | Naive Bayes | Random forest |
|---|--:|--:|--:|--:|
| Random split of all 300 rows (v1-style) | 0.967 | 0.983 | 0.947 | 0.930 |
| Exact repeats removed (192 rows) | 0.817 | 0.927 | 0.775 | 0.880 |
| Repeats removed, whole templates held out | 0.756 | 0.854 | 0.709 | 0.740 |

- **Conclusion.** The same models lose 13 to 24 points of accuracy when a held-out fold may not contain a training template.
  A score near 99% on this data measures repetition, not generalisation. (299/300 on 300 rows is also consistent with
  scoring on the training rows themselves; that cannot be checked without the v1 code.)
- **Reproduce.** `research/correction_detection/benchmark.py final --source <dataset>` prints the first row; the other two
  rows came from a one-off audit script with the same models and are summarised here.

## EXP-06: correction detection, deterministic rules against learned classifiers (2026-11-13)

- **Question (from the brief).** Does a learned correction classifier give a real benefit over deterministic rules?
- **Systems.** (a) The app's own `fintalk.understand`, stateless, mapped to the six v1 labels. (b) TF-IDF (word 1-2 grams)
  with logistic regression (`max_iter=2000`), linear SVM, multinomial naive Bayes and a random forest (200 trees, seed 0);
  scikit-learn defaults otherwise, no tuning.
- **Data and protocol.** EXP-05's data with repeats removed, split by template into a development half (90 rows) and a
  held-out half (102 rows), stratified by label, seed 0, no template in both
  (`research/correction_detection/v1_correction_dev.json` sha256 `80e02cab1b38`, `v1_correction_test.json` `dc746e55bef6`).
  Rules were tuned on the development half only (61.1% before tuning, 84.4% after); classifiers were fitted on the same half.
  The held-out half was scored **once**, before anyone read it (`results/final_heldout.txt`).
- **Two views**, fixed before the held-out run: the six v1 labels, and the effect on the ledger (new / edit / delete /
  cancel), because v1's REPLACE_TRANSACTION label follows the generator's template family rather than the meaning.

| Held-out half (102) | Six labels: accuracy | macro-F1 | Effect: accuracy | macro-F1 | Saved as a new entry by mistake | Wrong delete |
|---|--:|--:|--:|--:|--:|--:|
| Deterministic rules | 0.892 (91) | 0.872 | 0.922 (94) | 0.868 | 4 | 0 |
| Logistic regression | 0.755 (77) | 0.605 | 0.912 (93) | 0.614 | 3 | 0 |
| Linear SVM | 0.892 (91) | 0.879 | **0.971 (99)** | **0.928** | 0 | 0 |
| Naive Bayes | 0.706 (72) | 0.476 | 0.892 (91) | 0.468 | 3 | 0 |
| Random forest | 0.814 (83) | 0.718 | 0.902 (92) | 0.730 | 5 | 0 |

- **Cost.** Rules 0.39 ms per utterance, no model file. Linear SVM 20 KB; its batched timing (4.6 ms) was taken *under load*.
- **Error analysis (rules, 11 misses, read after the run, so this half is no longer held out).** 4 are the declared
  convention conflict: "I spent 800 on rent no actually 1000" is one new entry of 1000 for the app and REPLACE in v1, which
  is also what "saved as a new entry by mistake" counts. 3 are "replace previous transaction with 1500", an amount change
  labelled REPLACE. 4 are real gaps, all safe (nothing done): three cancel wordings ("ignore that entry", "stop saving this",
  "forget this transaction") and "make it Savings". Those four were repaired afterwards and have tests; the table above does
  not include the repair.
  With the repairs the rules score 95/102 on the six labels and 98/102 on the effect view on this half. That is an in-sample
  figure (the misses were read first), not a held-out result, and must not be quoted as one.
- **What it shows.** On template-generated v1 data, a 20 KB linear SVM is as good as the rules on the six labels and better
  on the ledger effect (99 against 94 of 102; 4 of the 5 are the convention conflict). Logistic regression, naive Bayes and
  the random forest are worse than the rules and never find DELETE_LAST or CANCEL reliably with 4 or 5 training wordings.
- **What it does not show.** The data comes from one template generator, so both halves share its vocabulary, and it has no
  questions, no non-events and no real speech. A classifier fitted on it always answers one of six labels; it cannot say
  "none of these", which the app needs for everything that is not a command.
- **Decision.** The app keeps the deterministic rules as the only router. A linear SVM is **not** integrated: the measured
  advantage is on v1's template family, and it would add a component that cannot abstain. It stays a candidate for a second
  opinion once there is correction data written by people, with negatives.

## EXP-09: does the app's routing layer cost or invent entries? (2026-11-13)

- **Question.** The app recognises questions, commands and corrections before it lets the extractor make a new entry. Does that
  layer lose real entries or add wrong ones, compared with the bare extractor?
- **Method.** `research/nlu_baseline/app_adapter.py` runs the whole app (fresh conversation, empty ledger) on one utterance and
  reports the entry it saved or was building; `compare.py` pairs it with `rules_v12:extract`. Development sets only
  (`dev` 66, `dev2` 101, `test2` 51 headline examples), so this is a regression check, not evidence of generalisation.
- **First run.** 3 real entries were refused, none wrongly saved: "..., oh actually make that 100" and "... just put it as big
  amount" were read as commands, and "... my son drop it" as a delete request. A unit test written the same day found a worse
  path: a story containing "remove" could change the previous entry without a confirmation.
- **Fix.** A delete or change is now a command only in a command's form (a clause that opens with the verb, or "make it /
  set that ..."), and an utterance that itself reports a payment is a command only when the command comes first. Covered by
  tests in `tests/test_session.py` ("narration that only sounds like a command").
- **After the fix.** Identical to the bare extractor on all three sets: 0 broken, 0 fixed, 0 unsafe in either
  (`dev` 66/66, `dev2` 101/101, `test2` 50/51 fully correct for both).

## EXP-07: text-pipeline latency (2026-11-13)

- **Method.** `research/performance/bench_core.py` replays a 20-turn script (new entries, corrections, questions, deletes with
  confirmation, undo, non-events) for 2,000 turns against an on-disk SQLite ledger, every change committed to disk. Run on an
  idle machine after the language-model run had ended (`research/performance/results/bench_core_idle.txt`).
- **Result.** Per turn: median 2.4 ms, 95th percentile 4.5 ms, 99th 5.9 ms, maximum 13.7 ms. Questions 0.27 ms median; turns
  that write (create, change, delete, undo) 3.0 to 3.2 ms median, which is the disk commit. Import 64 ms, cold start (open
  ledger, load rules, first turn) 48 ms. Resident memory 26 MB. The ledger held 601 active entries at the end.
- **Reading.** The text pipeline is not a bottleneck: it is three orders of magnitude below any speech recogniser measured
  here. No optimisation is justified. An earlier run taken while a language model was thrashing memory showed 80 ms for
  writes; that figure was an artefact of the load and is discarded.
- **Not covered.** Speech recognition, a ledger with tens of thousands of entries, and concurrent use.

## EXP-08: C3 stage 2, model and threshold selection on development data (2026-11-13)

- **Candidate.** C3 = rules v1.2 plus a local Qwen2.5 instruct model used only as a closed-set scorer (it never writes text),
  with four abstaining jobs: accept an event the rules missed, veto one they accepted, confirm the type, name a category.
- **Protocol.** `research/nlu_baseline/run_stage2_selection.py`; development data only (202 unflagged examples from `dev`,
  `dev2`, `test2`, plus `rules_probe.json` and `oov_probe.json`); 525 threshold settings per model. A setting is eligible only
  if it adds no unsafe output, breaks nothing v1.2 gets right, and makes zero wrong category guesses on the unfamiliar-item
  probe. Help is measured on top of v1, harm on top of v1.2.
- **Prompt format** (pre-registered rule: highest event-versus-not balanced accuracy on 60 development examples):

| Model | letters | words | chat | Chosen |
|---|--:|--:|--:|---|
| Qwen2.5-0.5B-Instruct | 53% | 60% | 73% | chat |
| Qwen2.5-1.5B-Instruct | 81% | 88% | 53% | words |

- **Thresholds.**

| Model, format | Eligible settings | Best eligible setting | Help on top of v1 | Effect on top of v1.2 | Category guesses on the probe (right, wrong) at 0.9 |
|---|--:|---|---|---|---|
| 0.5B, chat | 4 of 525 | veto at 0.8, other jobs off | fixed 2, broke 0, removed 2 unsafe | fixed 0, broke 0 | 11, 7 |
| 1.5B, words | 1 of 525 | every job off | 0 | 0 | 14, 1 |

- **Cost.** Scoring the 391 questions took 1,072 s for the 0.5B and 6,808 s for the 1.5B on this PC, because the 1.5B's 3.1 GB of
  weights do not fit in free memory and are re-read from disk. Rules answer in 0.16 ms.
- **Reading.** The larger model is the better classifier (88% against 73% balanced accuracy; 14 right and 1 wrong category
  guesses at 0.9 against 11 and 7), but one confident wrong category and at least one harmful veto or acceptance at every
  threshold make every active setting ineligible. The smaller model is weaker but has one harmless setting. Neither improves
  v1.2 on development data.
- **Decision (pre-registered rule: greater net help, ties to the smaller).** C3 is frozen as v1.2 + Qwen2.5-0.5B, chat format,
  veto at P(none) >= 0.8, all other jobs off, and run once on `test3` and `test` (EXP-10).

## EXP-10: creation extraction, final held-out comparison (stage 1 run 2026-10-22, stage 2 run and unsealing 2026-11-13)

- **Sets.** `test3` (primary: 54 headline examples, 30 real events and 24 non-events, written by language-model personas, never
  read by the developer before these runs, deliberately heavy in hard negatives) and `test` (secondary: 75 headline, 21 written
  by people, text seen before the rules were written). Each extractor ran once per set through `compare_all.py --final`; stage 1
  output stayed unread until stage 2 had run. Outputs: `research/nlu_baseline/results/stage1_*.txt`, `stage2_*.txt`.

| Extractor | `test3` unsafe | `test3` fully correct | `test3` missed events | `test` unsafe | `test` fully correct (of which human-written) |
|---|--:|--:|--:|--:|--:|
| Rules v1 | 4 | 28 / 54 | 15 | 0 | 61 / 75 (18 / 21) |
| Rules v1.1 | 1 | 37 / 54 | 9 | 0 | 70 / 75 (20 / 21) |
| **Rules v1.2** | **0** | **39 / 54** | 8 | 0 | **71 / 75 (21 / 21)** |
| C2 = v1.1 + embedding layer | 1 | 38 / 54 | 8 | 0 | 70 / 75 (20 / 21) |
| C3 = v1.2 + Qwen2.5-0.5B veto | 0 | 39 / 54 | 8 | 0 | 71 / 75 (21 / 21) |

- **Pre-registered rule** (preferred only if, on every frozen set, unsafe is no higher and it fixes more than it breaks):
  - v1 to v1.2: **met on both sets**. `test3`: unsafe 0 against 4, fixed 13, broke 2, exact McNemar p = 0.007. `test`: fixed 10,
    broke 0, p = 0.002.
  - v1 to v1.1: met on both sets (`test3` fixed 11, broke 2, p = 0.02; `test` fixed 9, broke 0).
  - v1.1 to v1.2: met on both sets but on 2 and 1 differing examples, which is too few to separate them statistically.
  - v1.2 to C2: not met (fixes 1, breaks 2 and adds 1 unsafe output on `test3`; breaks 1 on `test`).
  - v1.2 to C3: not met, **0 of 54 and 0 of 75 examples differ**. The language-model veto never fired on either set.
- **What it shows.** The hand-written rules improved in the direction the earlier failures pointed, on a set written after
  those failures and not seen while repairing. Neither learned layer (sentence embeddings, a 0.5B instruct model) changed a
  single held-out outcome for the better at a setting that was safe on development data. The hypotheses H1 and H3 are not
  supported at this data size (about 200 labelled examples).
- **What it does not show.** v1.2 is not complete: it missed 8 of 30 real events on `test3` (all safe: the app would say it
  recorded nothing) and 15 of 54 examples are not fully correct. `test3` was written by language models from scenario cards by
  the same developer, so it is not evidence about real speakers; the only human-written evidence is 21 examples. Zero unsafe
  in 54 still allows a true rate of several percent (95% upper bound about 5.4%).
- **Cost.** v1.2: 0.16 ms per utterance, 17 MB. C3's single run on the two sets took 70 minutes on this PC (shared with a
  speech-recognition run) for no change in output.
- **Outcome for Area 5 (NLU strategy).** By the rule fixed in advance, v1.2 is preferred over v1, and no learned candidate is
  preferred over v1.2. The owner adopted v1.2 on 2026-11-13 (`docs/decisions.md`); `test3` has now been run by every candidate and is
  retired as a blind set once its failures are read.

## EXP-11: speech-recognition evaluation sets (2026-11-13; results pending)

Recognisers: faster-whisper `tiny`, `base`, `small` (int8, CPU, beam 5; MIT licence), run by `research/asr/eval_asr.py`, one process
per model and set, queued by `run_queue.py` and `run_queue_nptel.py`. Sets, and what each one can and cannot show:

| Set | What it is | Real speech? | Shows | Does not show |
|---|---|---|---|---|
| `synthetic_v1` (146 clips) | the English development sentences read by Windows machine voices (US and Hindi), plus 20 Hindi finance sentences I wrote | No | harness check; amount survival on clean audio | accents, real speakers, Hindi quality |
| `fleurs_hi_in_dev`, `fleurs_bn_in_dev` (100 clips each) | FLEURS dev split (CC-BY-4.0), people reading sentences | Yes | Hindi and Bengali recognition on real read speech | finance wording, amounts, code-mixing, spontaneous speech |
| `nptel_en_in` (100 clips, 790 s, 88 lecturers) | one shard of an NPTEL lecture corpus (`skbose/indian-english-nptel-test`) | Yes | Indian-accented English recognition on real speakers | finance sentences or amounts; licence not declared, so local evaluation only, never redistributed |

Indian-English substitute: Svarah (`ai4bharat/Svarah`) needs a Hugging Face login and accepted terms, which the owner could not do.
Re-uploads of Svarah by other accounts were not used, because they would sidestep its terms.
First results (tiny on `synthetic_v1`, forced language): English US voice WER 2.0%; English with a Hindi voice WER 21.6% and
the amount lost in 19 of 63 clips (kept 26, changed 1); Hindi sentences WER 105% because tiny writes Hindi in Latin letters.
Timings of the `base` run are not valid (a language-model run shared the machine). Full tables follow when the queue ends.
