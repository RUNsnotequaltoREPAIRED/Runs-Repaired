# Artifact: Runs != Repaired --- Differential Census and Test-Preserving Repair of Invalid Test Scripts for Deep Learning Libraries

Anonymous artifact for an ISSTA 2027 submission. It holds the records, code,
and prompts behind the paper's tables.

Start here: this file, then `audit/CALIBERS.md` (how the preservation calibers
are implemented and where each paper number comes from) and `PATHS.md` (where
the files referenced inside scripts and records live in this release).

## Contents

| Directory | Contents |
|---|---|
| `census/` | Five-source differential census. `ENV_PINS.md` gives the source/target environment pins per corpus. `cedar/`: the DocTer/EAGLE pipeline embedded in CEDAR --- generation, the hand-curated constraint re-run (`phaseA_replay.log`, per script: 436 ok / 53 invalid of 489; `phaseA_manifest.json`), Phase-B census, and the source-side replay of the 333 invalids (`phaseA_replay_report.json`, `phaseB_census.json`, `srcenv333_replay.json`). `lemon/`: spec re-instantiation and two-ended judging. `titanfuzz/`: the tf and torch halves --- pair census and replay census (`census_diff_torch.json`, `census_tf210_tf_fix_papi2.json`, `census_tf219_tf_fix_papi2.json`). `gandalf/`: mirror-pair inventory, weight synchronization, cross-stack differential census (`diff_census.json`, `diff_torch_errors.json`), the retention experiment, and the standard-template seed check (`stdcnn_seeds.json`). `muffin_stock_scripts/`: the scripts of the stock-pipeline inventory, target replay, census aggregation, custom-objects ladder, and direct-build cross-reference (their `a6_*.json` outputs and Markdown summaries sit at the top of `census/`). `muffin_stock_logs/`: the per-model `generation.log` / `detection.log` files the stock pipeline itself wrote (291 model directories). `a1_lemon_backend_family.*`: a side record of which legacy Keras-2 backends (cntk / theano / mxnet) execute each LEMON model family; the paper's own LEMON replay uses the TensorFlow backend pinned in `ENV_PINS.md`. |
| `rules/` | Rule derivation and application for the Keras axis (`cedar_sig_diff_v2.py`, `cedar_sig_export_v2.py`, `cedar_rarg_diff.py`, `cedar_rarg_verify.py`, `cedar_repair_applier.py`), the torch-axis counterparts (`torch_sig_*.py`, `torch_rarg_verify.py`), the raw signature exports and verified rule tables (`k3_sig_v2.json`, `tf21_sig_v2.json`, `sig_v2_rules.json`, `rarg_verified.json` --- the per-candidate ledger of the replay filter: 43 candidates, 22 true removals, 1 rename, 18 absorbed by `**kwargs`, 1 other failure, 1 not probeable), and `constraint_quality.py`, which reproduces the constraint-coverage audit. |
| `arms/` | Every LLM-produced candidate of the Keras-axis arms: `keras_out_a` (free-form, primary), `keras_out_am2` and `keras_out_ads` (model swaps), `keras_out_a8k` (8,000-token re-run), `keras_out_c` (contract arm), `keras_out_d` (cluster arm), `keras_out_psens` (prompt-wording probe), `keras_out_a_diag` (diagnostics); `keras_out_b/`: the deterministic rule candidates of the rules-only arm (39 files, 38 of which run); the October candidates of the tf and torch arms under `tf_out_a` ... `tf_out_d` and `torch_out_a` ... `torch_out_d` (free-form, rules, contract, cluster; the December supplementary candidates are under `supplementary/candidates/`). The per-item result records of all three axes are `keras_results.json`, `tf_results.json`, `torch_results.json`; the cluster-generation records `keras_clusters.json`, `tf_clusters.json`, `torch_clusters.json` also carry token usage. `muffin5_fails.json` is the provenance of the Muffin pilot items. |
| `audit/` | Post-hoc calibers. Keras axis: strict/contract verdicts with the argument-face diff of every candidate (`threearm_posthoc_v22.json`, `posthoc_am2ads.json`), the source-side default table and the target-side constructor parameter table the audit reads (`src_defaults.json`, `k3_params_v4.json`). tf and torch axes: per-item metrics of the final candidates (`posthoc_tf.json`, `posthoc_torch.json`). Aggregations (`final_agg_331.json`, `agg_tf.json`, `agg_torch.json`, `strict331_recompute.json`), the rules-extension analysis (`b_eagle16.json`), the unified-whitelist sensitivity (`e4_unified_whitelist.json`), the split of the tf contract arm's 63 refusals (`tf_refusal_split.json`), and `CALIBERS.md`, which states the calibers as implemented and lists the corrections made to them. |
| `judge/` | Independent-judge transcripts for the three axes (`judge_keras.json`, `judge_tf.json`, `judge_torch.json`), the aggregation script (`judge_summary.py`), provenance notes (`NOTES.md`: withdrawn rows, stale candidates, and how positives and rejections are scored), and the Keras and torch judge scripts (the tf judge script is under `replication/tf_axis/`). |
| `behavior/` | Torch-axis behavioral reconciliation (`recon_behavior_final.json`) and the 100-API unrepaired both-version control (`e5_unrepaired_control.json`). |
| `probes/` | Budget and prompt diagnostics: the 8,000-token re-run, the model-swap re-runs (with token usage), the empty-response diagnostics, and the prompt-wording sensitivity probe. |
| `supplementary/` | The December LLM experiments (reasoning off, budget, prompt ablation, repeats) with every candidate, the per-call ledger, the per-item records (including the per-item audit of every contract-arm attempt, `records/e_audit_contract.json`), and the analysis scripts; see `supplementary/README.md`. |
| `replication/` | Harnesses and arm implementations: Keras axis (`harness.py`, `llm.py`, `arm_d.py`, `arm_a_m2.py`, `arm_a_ds.py`, `b_eagle16.py`), `torch_axis/` (with `harness_t_october.py`, the harness as it ran in October, whose decision-time check compared only the first invocation of the tested API), `tf_axis/`; the post-hoc audit and AST guard detector (`posthoc_v22.py`: `judge_item`, `guarded_call`; `torch_preserved(..., err=)` in `torch_axis/harness_t.py` serves the tf and torch axes; `matrix_final.py` keeps the legacy text-level helper); the aggregations (`final_agg.py`, `strict331_recompute.py`); `torch_axis/fix_symeig_rerun.py` regenerates the twelve candidates of the corrected `torch.symeig` rule; `tf_axis/refusal_split.py` produces `audit/tf_refusal_split.json`. Prompts are in these scripts (the free-form and contract prompts in `harness.py`, the cluster template in `arm_d.py`, the judge prompt in the judge scripts). |
| `paper-tables/` | The paper's tables: the hand-built census table (`t1_census.tex`) and the machine-generated ones, including retired ones, with the generator (`gen_tables.py`) and the number assertions (`check_numbers.py`). `gen_tables.py` runs inside this release; `check_numbers.py` needs the corpora and the original project layout (see `PATHS.md`). |
| `env/` | LLM channel description, the served-model request ledger (`request_ledger.json`), its summary (`CHANNEL_LEDGER.md`), and reproduction notes. |

## Calibers in one paragraph

Preservation is scored statically at the tested call. Keras axis
(`replication/posthoc_v22.py`): the arguments the call receives are resolved at
the call site against the pickled bindings; a callee that is no longer called
through the library, a rewrite of a binding the audit cannot resolve to a
literal, and deleting an argument the target still accepts (the call then falls
back to the default) are non-preservation. tf and torch axes
(`torch_preserved(..., err=)`): every invocation of the tested API is compared,
whitelisted additions must carry the source-side value, and removals must be
prescribed by the migration table or named by the error and no longer accepted
by the target. A guard (try/except around the call, a feature check, an
early-exit guard) is flagged on the AST on all three axes. The paper's Strict
and Contract columns score net-run candidates --- unguarded and non-empty ---
on every axis. `audit/CALIBERS.md` gives the details and the corrections.

## Environments

- Target stack: Python 3.12, TensorFlow 2.19, Keras 3.9, PyTorch 2.14.
- Source-side replays: TF 2.1 / Keras 2 (Python 3.7), TF 1.14 / Keras 2.2.4
  (Python 3.6), PyTorch 1.12.
- Replays run in isolated subprocesses with per-item timeouts (120 s on the
  Keras and tf repair axes, 90 s on torch).

## Path and placeholder conventions

- Recorded paths inside JSON records and scripts are relative to the original
  project root; the machine-specific prefix was removed for anonymity.
- `<TOOLS>/`, `<EXTERNAL>/`, `<TEXLIVE>/`, `<HOME>/` stand for local install or
  download locations (Python environments, corpus downloads); substitute your
  own.
- Scripts keep the relative layout they were run from (`threearm\...`,
  `threearm_torch\...`, `tools\cedar_corpus\...`), so imports such as
  `import harness` expect the original flat directories. `PATHS.md` maps each
  such path to its location in this release; adapt paths before re-running.

## LLM usage

See `env/README.md` and `env/CHANNEL_LEDGER.md`. No credentials are included.

## What is not here

- The corpora themselves (LEMON, Muffin, CEDAR/DocTer, TitanFuzz, GANDALF) are
  published by their authors and are not redistributed; the audits therefore
  cannot be re-executed from this release alone, only inspected.
- GANDALF's generation pipeline is not runnable from its public artifact (core
  modules are absent); its shipped corpus was used.
- Raw LLM responses were not persisted for the free-form and contract arms:
  what the runs saved is the candidate text plus each attempt's record.
