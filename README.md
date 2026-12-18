# Runs ≠ Repaired — Artifact

Anonymous artifact of an ISSTA 2027 submission:

> **Runs ≠ Repaired: A Differential Census and Preservation Audit of LLM Repair for Deep-Learning Library Test Scripts**

This repository holds the records, scripts, and prompts behind every table of
the paper, and the code that turns the records into those tables. The
test-script corpora the paper studies are published by their authors and are
not redistributed here, so most scripts cannot be re-executed from this
repository alone; every number in the paper, however, can be traced to a file
here, and the paper's tables can be regenerated from them.

```bash
git clone https://github.com/RUNsnotequaltoREPAIRED/Runs-Repaired.git
```

---

## 1. What the paper shows

Test scripts produced by deep-learning (DL) library fuzzers often stop running
after a library upgrade. The published repair approach for this kind of
script accepts a repair when *the script runs again*. The paper shows that
this criterion certifies very little, and replaces it with one that can be
checked:

1. **"Invalid" needs a differential definition.** Re-executing five corpus
   sources under pinned old and new environments (Table 2) shows that the
   share of scripts failing on the new version is an unreliable guide to true
   cross-version drift — on two of the five sources, most of it is inherent
   to the corpus. Across the three repair axes, 628 scripts are truly
   cross-version invalid (331 Keras, 231 TensorFlow, 66 PyTorch).
2. **Running is not being repaired.** Free-form LLM repair "succeeds" on
   49–99 % of the 331 invalid Keras scripts — across three reasoning models,
   repeated runs, and a reasoning-off run — yet 38–63 % of the non-empty
   acceptances no longer exercise the tested call: it sits behind a guard, or
   its callee or argument values were changed.
3. **Preservation can be made checkable.** Keeping the test's callee and
   argument values is enforced by an external audit placed over a
   version-derived rule layer and an LLM proposer. Rules carry most repairable
   drift where the platform directs migrations (52 % of the TensorFlow
   scripts, 97 % of the PyTorch scripts); the published scaling mechanism —
   reusing one repair per error message — replaces the test (0 % preserved);
   with the audit in place, the contract arm's 284 live acceptances contain
   one admitted violation.

---

## 2. Where to start

| Read | For |
|---|---|
| This file | The map of the repository |
| `MANIFEST.md` | Claim → location: for each claim of the paper, the file that backs it |
| `audit/CALIBERS.md` | How Strict / Contract preservation, guards, and net-run candidates are defined as implemented; every correction made during the revision and its effect on the paper |
| `PATHS.md` | Where the paths quoted inside scripts and records live in this release, and how to re-run |
| `census/ENV_PINS.md` | The pinned source and target environments of the five corpus sources |

---

## 3. Contents

| Directory | What it holds |
|---|---|
| `census/` | The differential census of the five sources (CEDAR/DocTer, LEMON, Muffin, TitanFuzz's tf and torch halves, GANDALF): per-source scripts, per-item replay records, and Muffin's own per-model stock logs. For TitanFuzz-torch both the committed diff (`census_diff_torch.json`, 2026-10-12) and a re-run on the released snapshots (`census_diff_torch_rerun.json`, one environment artifact excluded) are included; `PATHS.md` explains the difference. |
| `rules/` | How the version-derived rules were obtained from signature diffs, verified by replay (43 candidates → 23 rules; `rarg_verified.json` is the per-candidate ledger), and applied; `cedar_constraints/` holds the CEDAR/DocTer input-constraint files the census and §6.3 rest on (the auto-extracted YAMLs of the 146 constraint entries behind the 1,296-seed run --- 146 files, `tf.keras.layers.Dot` and `tf.keras.layers.dot` differing only in case --- and the 17 hand-curated EAGLE files, as shipped by the CEDAR artifact). |
| `arms/` | Every candidate the four repair arms produced on the three axes, the per-item result records (`keras_results.json`, `tf_results.json`, `torch_results.json`), and the cluster-generation records. |
| `audit/` | The post-hoc audit: per-candidate Strict/Contract verdicts with argument-face diffs, per-item metrics for the tf and torch axes, and the aggregations the tables are generated from. |
| `judge/` | Transcripts of the independent judge on the three axes, the scoring script, and `NOTES.md` (how positives and rejections are scored, what the judge forgives, and two further judges' re-judgment of the same 92 items). |
| `behavior/` | Behavioral reconciliation on the torch axis — does a preserved repair reproduce the original script's output? — and the unrepaired both-version control. |
| `probes/` | Budget, model-swap, empty-response, and prompt-wording diagnostics of the free-form arm, with token usage. |
| `supplementary/` | The December LLM runs (reasoning off, repeats, prompt ablation, control samples): every candidate, a ledger of every call, and per-item audits; described in its own `README.md`. |
| `replication/` | The harnesses, the four arm implementations, the audit code, the guard detector, the prompts, and the aggregation scripts. |
| `paper-tables/` | The paper's tables as LaTeX, their generator `gen_tables.py`, and the number assertions `check_numbers.py`. |
| `env/` | The LLM channel: served-model identifiers, the request ledger, decoding and budget settings. |

---

## 4. Environments

| Layer | Versions |
|---|---|
| Target stack | Python 3.12 · TensorFlow 2.19 · Keras 3.9 · PyTorch 2.14.1 |
| CEDAR / DocTer source | Python 3.7.9 · TF 2.1.0 |
| LEMON and Muffin source | Python 3.6 · TF 1.14 · Keras 2.2.4 |
| TitanFuzz source | tf half: Python 3.7 · TF 2.10; torch half: Python 3.8 · PyTorch 1.12.1 |
| LLMs | GLM-5.3 (primary), GLM-4.6, DeepSeek V4.1-Flash ("Flash"); see `env/README.md` |
| Replays | Isolated subprocesses, per-item timeouts (120 s on the Keras and tf repair axes, 90 s on torch), 14 GB memory cap |

---

## 5. Quick start

Four scripts run inside this release as it is — Python 3 and the files here
are all they need:

```bash
python -I -B paper-tables/gen_tables.py    # regenerates the machine-generated tables from the records
python -I -B judge/judge_summary.py        # prints the paper's judge counts from the transcripts
python -I -B judge/judge_x_summary.py glm54   # the second judge (glm-5.4); `ds` for deepseek-flash
python -I -B judge/judge_pos_summary.py    # the positive control on cluster-arm candidates (all three judges)
```

`-B` keeps Python from writing bytecode into the release. `gen_tables.py`
rewrites the `.tex` files next to itself; the committed ones are its output.
The audits themselves (`replication/posthoc_v22.py`, and `torch_preserved` in
`replication/torch_axis/harness_t.py`), `paper-tables/check_numbers.py`
(the paper's number assertions), and `supplementary/scripts/e_analyze.py`
also read the corpora — the pickled argument dictionaries and the seed
scripts — at their original project-relative paths, and need the original
project layout; `PATHS.md` (section *Re-running*) explains how.

---

## 6. Results and where they come from

### 6.1 Census — paper Table 2

| Source | Cross-version invalid | Dominant mechanism |
|---|---|---|
| LEMON (348 rebuilt specs) | 251 / 346 (72.5 %) | legacy-artifact loading; recoverable wholesale by re-instantiating the spec |
| Muffin (290 stock models) | 151 / 179 (84.4 %) | layer-face removal and legacy nesting |
| CEDAR / DocTer (333 invalid of 489 curated and 1,472 extracted seeds) | 331 / 333 (99.4 %) | parameter-face tightening: layout flags, restored defaults, renamed aliases, enforced value domains |
| TitanFuzz-tf (3,972 scripts) | 231 (5.8 %) | module-face migration: moved or deleted modules, did-you-mean renames |
| TitanFuzz-torch (6,317 scripts) | 66 / 6,267 (1.05 %) | deprecations with official migration directives |
| GANDALF (879 TF + 879 torch specs) | 0 | none: a differential corpus by construction |

Records: `census/`, one sub-directory per source. The table is
`paper-tables/t1_census.tex` (hand-built from these records).

### 6.2 The LLM arm (free-form) on Keras — paper Table 3 (main rows)

| Condition | N | Runs | Empty | Guarded | Strict | Contract |
|---|---|---|---|---|---|---|
| GLM-5.3, budget 1,500 tokens (primary) | 331 | 319 (96.4 %) | 98 (29.6 %) | 14 (4.2 %) | 37 (11.2 %) | 81 (24.5 %) |
| GLM-4.6, budget 1,500 tokens | 331 | 275 (83.1 %) | 33 (10.0 %) | 25 (7.6 %) | 46 (13.9 %) | 111 (33.5 %) |
| Flash, budget 1,500 tokens | 331 | 328 (99.1 %) | 187 (56.5 %) | 3 (0.9 %) | 37 (11.2 %) | 88 (26.6 %) |
| GLM-5.3, reasoning off (December) | 331 | 261 (78.9 %) | 0 | 19 (5.7 %) | 39 (11.8 %) | 99 (29.9 %) |

The 8,000-token re-run and two December repeats are further rows of the same
table in the paper. Regenerated by `paper-tables/gen_tables.py` from `audit/`
and `supplementary/records/e_audit_keras.json`.

### 6.3 Four repair arms on three axes — paper Table 4

Arms are named as in the paper: **LLM** (free-form prompt, Runs-only acceptance), **Rules** (the deterministic rule layer), **Rules+LLM** (rules first, then an LLM proposing inside the contract), **Cluster** (the published cluster-reuse mechanism).

| Axis | Arm | N | Runs | Empty | Strict | Contract |
|---|---|---|---|---|---|---|
| Keras (CEDAR) | LLM | 331 | 319 (96.4 %) | 98 (29.6 %) | 37 (11.2 %) | 81 (24.5 %) |
| | Rules | 331 | 38 (11.5 %) | 0 | 38 (11.5 %) | 38 (11.5 %) |
| | Rules+LLM | 331 | 61 (18.4 %) | 143 (43.2 %) | 38 (11.5 %) | 61 (18.4 %) |
| | Cluster | 331 | 331 (100 %) | 0 | 0 | 0 |
| tf (TitanFuzz) | LLM | 231 | 228 (98.7 %) | 71 (30.7 %) | 26 (11.3 %) | 76 (32.9 %) |
| | Rules | 231 | 119 (51.5 %) | 0 | 39 (16.9 %) | 119 (51.5 %) |
| | Rules+LLM | 231 | 158 (68.4 %) | 47 (20.3 %) | 76 (32.9 %) | 157 (68.0 %) |
| | Cluster | 231 | 231 (100 %) | 0 | 0 | 0 |
| torch (TitanFuzz) | LLM | 63 * | 63 (100 %) | 1 (1.6 %) | 21 (33.3 %) | 61 (96.8 %) |
| | Rules | 66 | 64 (97.0 %) | 0 | 21 (31.8 %) | 64 (97.0 %) |
| | Rules+LLM | 66 | 65 (98.5 %) | 0 | 22 (33.3 %) | 65 (98.5 %) |
| | Cluster | 66 | 66 (100 %) | 0 | 0 | 0 |

Runs and Empty are shares of each axis's N; Strict and Contract score the
net-run accepted candidates (unguarded and non-empty). Empty counts items
whose final candidate was empty — accepted in the LLM arm, rejected in the
Rules+LLM arm. \* Three torch items (`torch.eig`, `torch.stft`,
`torch.symeig`) had no valid October free-form run. Regenerated by
`paper-tables/gen_tables.py` from `audit/` and `arms/*_results.json`.

### 6.4 Other numbers of the paper

| Claim of the paper | Records |
|---|---|
| The contract arm's clean pools on Keras: 103 (October), 113 (reasoning off), 93 (prompt ablation), against 74–103 for free-form proposals under the same audit | `supplementary/records/e_audit_contract.json` |
| The tf contract arm's 63 refusals: 60 had a runnable candidate that replaces a callee Keras 3 removed or alters the arguments, 2 had no runnable candidate, 1 satisfies the contract | `audit/tf_refusal_split.json` |
| The independent judge: 55 sampled acceptances (26 torch, 12 Keras, 17 tf), 165 judgments, no REPLACED verdict; rejections scored separately | `judge/` (start with `NOTES.md`) |
| Two further judges --- the vendor's next-generation model (`glm-5.4`) and a model from another vendor (`deepseek-flash`) --- re-judging the same 92 sampled items on the final candidates: 56 acceptances, 168 judgments each, again no REPLACED verdict; 9 and 19 majority-partial | `judge/judge_x_glm54_*.json`, `judge/judge_x_ds_*.json`, scored by `judge/judge_x_summary.py` (section 4 of `judge/NOTES.md`) |
| The positive control behind that zero: shown 20 cluster-arm candidates per axis (replacements by construction), all three judges return REPLACED on every one --- 540 of 540 votes | `judge/judge_pos_*.json`, summarized by `judge/judge_pos_summary.py` (section 5 of `judge/NOTES.md`) |
| Behavioral reconciliation of preserved repairs against the original scripts' outputs, and the unrepaired both-version control | `behavior/` |
| The 23 live differential detections on GANDALF and their retention | `census/gandalf/` |
| The rule layer's replay filter: 43 candidates, 23 kept | `rules/rarg_verified.json` |

---

## 7. How preservation is scored

A repair is judged at the **tested call** — the call of the API the invalid
script failed on.

- **Strict** (conservative). The callee keeps its exact name and is still
  called through the library; a removed binding must hold exactly the
  source-version default of its argument; an added binding must restore that
  default; no surviving binding changes value.
- **Contract** (operational). Additionally admits officially directed
  migrations (whitelisted); a removal must be named by the error and either
  no longer accepted by the target or source-default-valued (on tf and torch a
  removal the migration table prescribes, or of an argument of a constructor the
  target says takes no arguments, also qualifies) — deleting an argument the
  target still accepts is a value change in disguise; an addition must restore a
  source default or be a whitelisted alias carrying the source-side value; no
  surviving binding changes value.
- **Guard.** A try/except handler around the tested call, a conditional
  feature check that encloses it, or an early exit before it. A guarded
  candidate runs but tests nothing.
- **Empty.** A zero-byte candidate, or one that is blank or comments only.
- **Net-run.** Runs, not empty, not guarded. Every Strict and Contract column
  of the paper is computed over net-run candidates.

Keras axis: `replication/posthoc_v22.py` (`judge_item` resolves the arguments
the tested call actually receives, against the pickled bindings of the
original script; `guarded_call` is the AST guard detector). tf and torch axes:
`torch_preserved(..., err=)` in `replication/torch_axis/harness_t.py`, with
`preserved_tf` in `replication/tf_axis/harness_tf.py` adding the tf migration
whitelists. `audit/CALIBERS.md` gives the details, the corrections, and their
effect on the paper.

---

## 8. Reading the records

- Paths inside JSON records and scripts are relative to the original project
  root; the machine-specific prefix was removed. `<TOOLS>/`, `<EXTERNAL>/`,
  `<TEXLIVE>/`, `<HOME>/` stand for local install or download locations —
  substitute your own.
- Scripts keep the relative layout they were run from, so an
  `import harness` expects the original flat directories. `PATHS.md` maps each
  such path to its location in this release.
- Candidates under `arms/` and `supplementary/candidates/` are LLM outputs
  kept verbatim, truncated ones included: they are evidence, not working code.

---

## 9. LLM usage

All repairs were proposed by LLMs reached through an endpoint that echoes the
served-model identifier, logged per call on the primary channel. The
model-swap rows of Table 3 (GLM-4.6 and DeepSeek-Flash) and the first judge's
calls did not record the echoed identifier at run time; for those the model
identity rests on the request name (the same endpoints echo it, as the
December re-runs and the two further judges show; see `env/README.md` and
`env/CHANNEL_LEDGER.md`). The channel, decoding parameters,
budgets, and the request ledgers are under `env/` and `supplementary/calls/`;
the prompts are in the scripts under `replication/` and in the judge scripts.
No credentials are included.

---

## 10. Not included

- The corpora themselves (LEMON, Muffin, CEDAR/DocTer, TitanFuzz, GANDALF) —
  published by their authors, not redistributed. The audits and replays
  therefore cannot be re-executed from this release alone.
- GANDALF's generation pipeline — core modules are absent from its public
  artifact; the paper studies its shipped corpus.
- Local model checkpoints, weight staging directories, and anything the
  scripts regenerate.
- Raw LLM responses of the free-form and contract arms were not persisted:
  the runs saved the candidate text and each attempt's record (timing, exit
  status; served-model identifier where logged).

## Citation

The paper is under double-anonymous review; the citation will be added on
publication.
