# Judge transcripts: withdrawn rows, stale candidates, how the paper's counts are scored, two further judges, and the positive control

The judge transcripts in this directory (`judge_keras.json`, `judge_tf.json`,
`judge_torch.json`) are released as recorded at judging time. The paper's
counts are computed from these files by `judge_summary.py`.

## 0. How `judge_summary.py` scores the transcripts

Each transcript row stores the verdicts (three judgments per item), the
candidate file the judge saw, and the first 150 characters of each answer
(`raw_head`) --- enough to see the Q1--Q3 answers and the opening of the
reason, not the full reasoning, which was not persisted. Which items count as positives is *not* taken
from flags stored in the transcript: the summary re-derives, for every sampled
item, whether the arm's **final** candidate runs and whether the **final**
calibers (`audit/CALIBERS.md`) accept it.

- **positive**: the final candidate runs, is unguarded and non-empty, and is
  strict- or contract-preserved under the final calibers;
- **negative (scored rejection)**: the final candidate runs but the calibers
  reject it (empty files included: they run and are never preserved);
- **not scored**: the arm refused the item (it makes no accept/reject claim;
  most of these had runnable attempts that the gate turned down), or the
  candidate file the judge saw is not the final candidate (stale row).

Resulting counts (paper, Section 9.2): 55 positives --- 26 torch, 12 Keras,
17 tf --- with 0 REPLACED verdicts in 165 individual judgments and 2
majority-PARTIAL (both Keras); 22 scored rejections (5 of them empty files):
10 unanimously judged PRESERVED (1 on an empty file), 6 majority-PARTIAL,
4 majority-REPLACED, 2 split. Entries not scored: 14 arm refusals, 1 stale
(below).

## 1. Four withdrawn rows in `judge_torch.json` (key collision)

Four rows of `judge_torch.json` are withdrawn from the paper's counts (leaving
28 valid rows: 26 positives, all confirmed, 0 REPLACED votes in 78 judgments,
one scored rejection, 93% self-consistency):

| Row | Pre-migration seed actually judged | Current item API |
|---|---|---|
| `A\|t\|eig\|1` | `torch.Tensor.eig` | `torch.eig` |
| `A\|t\|stft\|1` | `torch.Tensor.stft` | `torch.stft` |
| `C\|t\|stft\|1` | `torch.Tensor.stft` | `torch.stft` |
| `C\|t\|symeig\|1` | `torch.Tensor.symeig` | `torch.symeig` |

Cause: during the 2026-10-14 item-ID migration on the torch axis, pre-migration
records for `torch.Tensor.{eig,stft,symeig}` remained under keys `t|eig|1`,
`t|stft|1`, and `t|symeig|1`. On 2026-12-13, the deterministic arms (B/C/D)
were re-run with zero LLM calls on the three true seeds, while the stale A-arm
records were marked `invalid` (excluded from all counts, $N{=}63$ for A on
torch) because the October model snapshot was no longer served. The four judge
rows stay in `judge_torch.json` verbatim for provenance and are excluded by
`judge_summary.py`.

## 2. Five `judge_tf.json` rows judged on an earlier attempt

For five items in `judge_tf.json`, the `cand_file` shown to the judge is an
earlier attempt rather than the arm's final candidate:

| Item | File judged | Final candidate |
|---|---|---|
| `C\|t\|keras_layers_experimental_SyncBatchNormalization\|1` | `..._a3.py` | `..._a4.py` |
| `C\|t\|keras_backend_reset_uids\|10` | `..._a3.py` | `..._a4.py` |
| `C\|t\|keras_metrics_MeanSquaredError\|10` | `..._a2.py` | `..._a3.py` |
| `C\|t\|keras_optimizers_Optimizer\|1` | `..._a3.py` | `..._a4.py` |
| `C\|t\|RaggedTensorSpec\|2` | `..._a3.py` | `..._a4.py` |

Cause: the harnesses wrote contract-arm LLM attempts as `_a{att+1}` (and torch
rule rounds as `_a{round}`), while the per-item log records `att`; the original
post-hoc scripts looked files up by `_a{attempts_used}` and read an earlier
candidate whenever it existed. On 2026-12-13, `replication/tf_axis/agg_tf.py`
and `replication/torch_axis/posthoc_t.py` were updated to record-driven lookup
(immune also to orphan files from aborted runs), and `audit/` and `behavior/`
carry the regenerated results.

Effect on the paper's audit: four of the five items were refused by the arm
(not scored); the fifth, `C|t|keras_metrics_MeanSquaredError|10`,
is a positive under the final calibers (its final candidate `_a3.py` removes
the argument the target no longer accepts), but the judge saw `_a2.py`; it is
reported as the one stale row and excluded. Two further tf rows
(`B|t|metrics_Poisson|1`, `B|t|metrics_MeanMetricWrapper|1`) had been flagged
as positives by the sampling-time bookkeeping although their candidates never
ran; they are not positives and not scored.

## 3. What the judge forgives

The judge is more permissive than the calibers on the negative side: of the
17 non-empty scored rejections it unanimously calls 9 preserved. On tf these
are migrations the hand-transcribed whitelist does not carry (a removed class
rebuilt from its documented replacement, a loss function renamed along an
alias module path), an added `name` argument, and rewritten invalid
`reduction` values; on Keras a seed array coerced to its first element and two
stand-ins for APIs Keras 3 removed or relocated. The judge has no access to
source-version defaults or target signatures, which is why acceptance --- not
rejection --- is what the calibers are trusted for.

## 4. Two further judges on the same 92 items (`judge_x_glm54_*.json`, `judge_x_ds_*.json`)

Two further blind re-judgments of every sampled item above (the same keys minus
the four withdrawn torch rows: 92 items) were run after the paper's judge:

- `judge_x_glm54_{keras,tf,torch}.json`: the vendor's next-generation model; the
  served-model identifier echoed on all 276 calls was `glm-5.4`. A check across
  model generations of one vendor (run on 2026-12-16).
- `judge_x_ds_{keras,tf,torch}.json`: a model from another vendor; the served
  identifier echoed on all 276 calls was `deepseek-flash`. The cross-vendor
  check (run on 2026-12-17; the endpoint had answered HTTP 402, no balance, on
  2026-12-16).

Both use the original protocol verbatim (system prompt, three questions,
temperature 0.2, three independent judgments per item, the same `parse_verdict`),
and the candidate shown is always the arm's final candidate under the final
calibers, so no row is stale. `judge_xvendor.py` produced the transcripts;
`judge_x_summary.py glm54` and `judge_x_summary.py ds` score them with this
directory's `judge_summary.py` (same positive/negative derivation, same
withdrawn rows). Two peculiarities of the DeepSeek run, all on scored
rejections with an empty candidate: in four votes it declined to judge
("Script F is missing") --- kept as unparsed votes; two votes spent the whole
4,000-token budget on reasoning and returned no answer --- re-requested once
with an 8,000-token budget by `judge_x_revote.py` (the vote records keep the
original error under `prev_error`).

| | GLM-4.6 (the paper's judge) | GLM-5.4 | DeepSeek-Flash |
|---|---|---|---|
| positives | 55 (26 torch, 12 Keras, 17 tf) | 56 (26, 12, 18) | 56 (26, 12, 18) |
| REPLACED votes on positives | 0 / 165 | 0 / 168 | 0 / 168 |
| positives with three PRESERVED votes | 51 | 42 | 30 |
| positives, majority PARTIAL | 2 | 9 (8 Keras, 1 torch) | 19 (9 Keras, 5 torch, 5 tf) |
| scored rejections | 22 | 22 | 22 |
| of which unanimous PRESERVED | 10 | 8 | 4 |
| of which majority PARTIAL | 6 | 9 | 12 |
| of which majority REPLACED | 4 | 5 | 6 |
| unanimous verdicts, Keras / tf / torch | 52% / 100% / 93% | 84% / 85% / 89% | 80% / 81% / 67% |
| item majorities agreeing with GLM-4.6 | --- | 79 / 92 | 65 / 92 |

The 56th positive is `C|t|keras_metrics_MeanSquaredError|10`, the stale row of
Section 2: both further judges saw its final candidate (`_a3.py`) and confirmed
it. On the Keras acceptances (12 items: eight `time_major` removals, one
`causal` removal, three `pool_size` default restorations) both further judges
put their PARTIAL verdicts on the argument deletions, which they read as a
change of layout or attention semantics (GLM-5.4: seven of the eight
`time_major` items and the `causal` item; DeepSeek-Flash: all nine), and both
judge the three default restorations unanimously PRESERVED. No acceptance is
marked REPLACED by any of the three judges; the two further judges differ in
degree only, calling more acceptances PARTIAL and forgiving fewer rejections.

## 5. Positive control: the judges do return REPLACED (`judge_pos_*.json`)

Three judges marking no acceptance REPLACED admits two readings --- the
acceptances keep the test, or the judges never say REPLACED. The control
separates them. From the cluster arm's accepted candidates (a fresh standard
model replaces the test by construction; 0% preserved on every axis), 20 per
axis were drawn with a fixed seed (20261217, sorted keys) --- the same 20 for
every judge --- and shown to each judge under the verbatim protocol (original
script as P, the cluster candidate as F, three votes, temperature 0.2):

| Judge | Items | Votes | REPLACED votes | Items with three REPLACED votes | Served identifier echoed |
|---|---|---|---|---|---|
| GLM-4.6 (the paper's judge; reached through the vendor API this time) | 60 | 180 | 180 | 60 | `glm-4.6` on all 180 |
| GLM-5.4 | 60 | 180 | 180 | 60 | `glm-5.4` on all 180 |
| DeepSeek-Flash | 60 | 180 | 180 | 60 | `deepseek-flash` on all 180 |

No vote errored or went unparsed. Every judge, including the one that had
rated a third of the Keras acceptances PARTIAL, returns REPLACED on every
cluster candidate; the zero on the paper's acceptances is therefore not a
floor effect of the prompts. `judge_xvendor.py --arm D` produced the
transcripts (`judge_pos_{glm54,m2,ds}_{keras,tf,torch}.json`; each record
carries the candidate file and the `control` marker), and
`judge_pos_summary.py` (run from any directory) reproduces the table.
