# Release manifest

Built 2026-12-18 10:42 from the assembly area. This file is public.

- Files: 11,447 besides this manifest (27.6 MB)
- JSON files: 93 (all parse); JSONL ledgers: 1 (all lines parse); non-candidate Python files: 131 (all parse). Candidate scripts under `arms/` and `supplementary/candidates/` are LLM outputs kept verbatim (truncated ones included) and are not syntax-checked.
- Anonymity scan (machine paths, project name, internal document names, identities, credentials, internal review markers): clean

## Top-level directories

| Directory | Files | Size |
|---|---|---|
| `(root)/` | 3 | 0.0 MB |
| `arms/` | 4,307 | 2.7 MB |
| `audit/` | 14 | 1.4 MB |
| `behavior/` | 2 | 0.1 MB |
| `census/` | 568 | 11.1 MB |
| `env/` | 3 | 0.3 MB |
| `judge/` | 27 | 0.6 MB |
| `paper-tables/` | 12 | 0.1 MB |
| `probes/` | 7 | 0.6 MB |
| `replication/` | 37 | 0.3 MB |
| `rules/` | 177 | 1.2 MB |
| `supplementary/` | 6,291 | 9.1 MB |

## Where to look (claim -> location)

Start with `README.md`, then `audit/CALIBERS.md` (the calibers as implemented and the corrections made to them) and `PATHS.md` (original project-relative path -> location in this release).

| If you are checking... | Open |
|---|---|
| What "apparent invalid" vs "true cross-version invalid" means per source | `census/ENV_PINS.md`, then the per-source sub-directories under `census/` |
| The CEDAR/DocTer census (333 invalids, 331 true cross-version) and the constraint files behind §6.3 and Table 9 (the auto-extracted constraint YAMLs behind the 146 entries of the 1,296-seed run, 145 distinct API files, and the 17 hand-curated EAGLE files) | `census/cedar/phaseB_census.json`, `census/cedar/phaseA_replay_report.json`, `census/cedar/srcenv333_replay.json`; `rules/cedar_constraints/auto_extracted/`, `rules/cedar_constraints/eagle_curated/` |
| The hand-curated constraint re-run (489 seeds, 53 invalid) | `census/cedar/phaseA_replay.log` (per script), `census/cedar/phaseA_manifest.json` |
| Muffin stock-pipeline numbers (290 / 179 / 151 / 198 of 232) | `census/a6c_muffin_census.json`, `census/a6_muffin_stock_inventory.json`, `census/a6b_muffin_stock_replay.json`, `census/a6e_directbuild_xref.json` (scripts under `census/muffin_stock_scripts/`) |
| TitanFuzz tf / torch true-drift populations | `census/titanfuzz/` (the per-script snapshots `census_torch{1,2}_torch_fix_papi5.json`, the committed `census_diff_torch.json` of 2026-10-12, and `census_diff_torch_rerun.json`, the re-run on the released snapshots with the one environment artifact excluded; `PATHS.md` explains the difference) |
| GANDALF mirror pairs, the 23 live detections, detection retention, the standard-template seed check | `census/gandalf/` |
| How the rules were derived and replay-filtered (23 of 43 candidates; one not probeable) | `rules/` (`rarg_verified.json` is the per-candidate ledger) |
| Every candidate the arms produced (free-form, rules, contract, cluster) | `arms/` (Keras: `keras_out_*`, with the rules-only candidates under `keras_out_b/`; tf: `tf_out_*`; torch: `torch_out_*`; December supplementary candidates under `supplementary/candidates/`) |
| The four-arm numbers (Runs / Empty / Guarded / Strict / Contract) | `audit/` (post-hoc verdicts, per-item metrics and aggregations), `arms/*_results.json` |
| The post-hoc calibers as implemented (call-site resolution; literal, dynamic and unresolvable value rewrites are never preservation; guard detector is AST-based; Strict/Contract are over net-run candidates) | `audit/CALIBERS.md`, `replication/posthoc_v22.py` (`judge_item`, `guarded_call`), `replication/torch_axis/harness_t.py` (`torch_preserved`) --- read with the paper's §3 |
| The December controls behind Table 3's repeat and reasoning-off rows and the contract-arm controls of §8.4 (reasoning off, prompt ablation, control samples), and the §10 proposer swaps (E9: GLM-4.6, and E13: DeepSeek-Flash, proposing under the same contract; the same 23 live acceptances both times; LLM-layer clean pool 68 and 69 vs. 65 in October, 106 and 107 vs. 103 once the 38 rule-layer items are added, as the paper counts them) | `supplementary/` (start with `supplementary/README.md`; counts in `supplementary/records/e_summary.json` (`E9_keras`, `E13_keras` for the proposer swaps), per-item verdicts in `e_audit_keras.json`, `e_audit_contract.json`, `e_audit_e9.json`, `e_audit_e13.json`) |
| The independent judge and how positives and rejections are scored, two further judges' (next-generation and cross-vendor) re-judgment of the same 92 items, and the positive control showing that all three judges do return REPLACED on cluster-arm candidates | `judge/` (start with `judge/NOTES.md`; further judges in `judge_x_glm54_*.json` and `judge_x_ds_*.json`; the control in `judge_pos_*.json`, summarized by `judge/judge_pos_summary.py`) |
| Behavioral reconciliation and the unrepaired control | `behavior/` |
| The tf contract arm's 63 refusals, split by what the last runnable candidate did | `audit/tf_refusal_split.json` |
| The corrected `torch.symeig` rule and its regenerated candidates | `replication/torch_axis/fix_symeig_rerun.py`, `replication/torch_axis/harness_t.py` (`_fix_symeig`), `arms/torch_out_b/`, `arms/torch_out_c/` |
| Prompts | `replication/harness.py` (free-form and contract prompts), `replication/arm_d.py` (cluster template), judge scripts |
| How the paper's tables are generated from these files | `paper-tables/gen_tables.py` (runs inside this release), `paper-tables/check_numbers.py` (assertions; reads the records at their original project-relative paths and needs the corpora, so it does not run inside this release alone --- see `PATHS.md`); the independent recomputations behind the positive-control and second-judge counts are in `judge/judge_x_summary.py` and `judge/judge_pos_summary.py` (both run inside this release) |
| Served-model identifiers and channel details | `env/` |

## Not included

- The corpora themselves (published by their authors; not redistributed).
- Local model checkpoints, weight staging directories, and anything regenerable by the scripts.
- Credentials. All LLM calls are accounted for in the ledgers under `env/` and `supplementary/calls/`, except the proposer swaps E9 and E13, whose per-call accounting (echoed model, token usage, latency) is in the attempt records of `supplementary/records/e_results_E9.json` and `e_results_E13.json`.

## How to read the records

- Paths inside JSON records and scripts are relative to the original project root (the machine-specific prefix was removed). `<TOOLS>/`, `<EXTERNAL>/`, `<TEXLIVE>/`, `<HOME>/` stand for local install or download locations.
- Start with `README.md` at this directory's root, then `env/README.md`.
