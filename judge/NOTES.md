# Judge transcripts: notes on withdrawn rows, stale candidates, and how the paper's counts are scored

The judge transcripts in this directory (`judge_keras.json`, `judge_tf.json`,
`judge_torch.json`) are released as recorded at judging time. The paper's
counts are computed from these files by `judge_summary.py`.

## 0. How `judge_summary.py` scores the transcripts

Each transcript row stores the verdicts (three judgments per item) and the
candidate file the judge saw. Which items count as positives is *not* taken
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
