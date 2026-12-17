# Where the files referenced by scripts and records live in this release

Scripts and JSON records keep the project-relative paths they were produced
with (the machine prefix was removed). This table maps each such path to its
location in the release. `PATHS.md` is navigational only; nothing in the
release depends on it.

## Records and tables

| Path as referenced | Location here |
|---|---|
| `threearm\threearm_results.json` | `arms/keras_results.json` |
| `threearm\d_clusters.json` | `arms/keras_clusters.json` |
| `threearm\out_a\...`, `out_a8k\`, `out_am2\`, `out_ads\`, `out_c\`, `out_d\`, `out_psens\`, `out_a_diag\` | `arms/keras_out_a/`, `keras_out_a8k/`, `keras_out_am2/`, `keras_out_ads/`, `keras_out_c/`, `keras_out_d/`, `keras_out_psens/`, `keras_out_a_diag/` |
| `threearm\out_b2\...` | `arms/keras_out_b2/` |
| `tools\cedar_corpus\repaired\<api>\<hash>.py` | `arms/keras_out_b/<api>/<hash>.py` (rules-only arm) |
| `threearm\muffin5_fails.json` | `arms/muffin5_fails.json` |
| `threearm_tf\threearm_tf_results.json`, `d_clusters_tf.json`, `out_[abcd]\...` | `arms/tf_results.json`, `arms/tf_clusters.json`, `arms/tf_out_[abcd]/` |
| `threearm_torch\threearm_torch_results.json`, `d_clusters_torch.json`, `out_[abcd]\...` | `arms/torch_results.json`, `arms/torch_clusters.json`, `arms/torch_out_[abcd]/` |
| `threearm\threearm_posthoc_v22.json`, `posthoc_am2ads.json`, `final_agg_331.json`, `strict331_recompute.json`, `b_eagle16.json`, `e4_unified_whitelist.json`, `src_defaults.json`, `k3_params_v4.json` | `audit/` (same file names) |
| `threearm_tf\posthoc_tf.json`, `agg_tf.json`; `threearm_torch\posthoc_torch.json`, `agg_torch.json` | `audit/` (same file names) |
| `threearm_tf\tf_refusal_split.json` | `audit/tf_refusal_split.json` |
| `threearm\am2_rerun.json`, `ads_rerun.json`, `a8k_rerun.json`, `diag_empty2.json`, `prompt_sens.json` | `probes/` |
| `threearm\judge_keras.json`, `judge_keras.py`; `threearm_torch\judge_torch.json`, `judge_torch.py`, `judge_preserved_t.py`; `threearm_tf\judge_tf.json` | `judge/` (same file names; `judge_tf.py` is under `replication/tf_axis/`) |
| `threearm\judge_x_glm54_*.json`, `judge_x_ds_*.json`, `judge_xvendor.py`, `judge_x_revote.py`, `judge_x_summary.py` | `judge/` (the two further judges) |
| `threearm\judge_pos_{glm54,m2,ds}_{keras,tf,torch}.json`, `judge_pos_summary.py` | `judge/` (the positive control on cluster-arm candidates; the candidates themselves are under `arms/keras_out_d/`, `arms/tf_out_d/`, `arms/torch_out_d/`) |
| `threearm_torch\recon_behavior_final.json` | `behavior/recon_behavior_final.json` |
| `threearm_torch\e5_unrepaired_control.json` | `behavior/e5_unrepaired_control.json` |
| `threearm\e_results_E*.json`, `e_summary.json`, `e_audit_keras.json`, `e_audit_contract.json`, `e_calls_1213.jsonl`, `e_run.log`, `e_out\...`, `e_*.py` | `supplementary/records/`, `supplementary/calls/`, `supplementary/logs/`, `supplementary/candidates/`, `supplementary/scripts/` |
| `tools\cedar_corpus\sig_v2_rules.json`, `tf21_sig_v2.json`, `k3_sig_v2.json`, `rarg_verified.json`, `constraint_quality_attribution.json` and the `cedar_*.py` rule scripts | `rules/` |
| `tools\cedar_corpus\phaseA_replay_report.json`, `phaseB_census.json`, `phaseC_repair_report.json`, `srcenv333_replay.json`, `phaseA_replay.log`, `phaseA_manifest.json` and the `cedar_phase*.py` scripts | `census/cedar/` |
| `tools\lemon_corpus\judge_*_all.json` | `census/lemon/` |
| `gandalf\diff_census.json`, `retention_report.json`, `diff_torch_errors.json`, `stdcnn_seeds.json` | `census/gandalf/` |
| `torch_axis\census_torch1_torch_fix_papi5.json`, `census_torch2_torch_fix_papi5.json` (per-script replays behind the TitanFuzz-torch census counts; the inputs of `census/titanfuzz/census_diff.py`) | `census/titanfuzz/` (same file names) |
| `torch_axis\gandalf_torch_census_torch1.json`, `gandalf_torch_census_torch2.json` (per-spec torch-side status of the 879 GANDALF pairs) | `census/gandalf/` (same file names) |
| `audit\out\a6c_muffin_census.json`, `a6e_directbuild_xref.json` and the other `a6*` outputs | `census/` (top level) |
| `paper\gen_tables.py`, `check_numbers.py`; `paper\tables\*.tex` | `paper-tables/` (the tables sit next to the scripts) |

## Scripts

| Path as referenced | Location here |
|---|---|
| `threearm\harness.py`, `llm.py`, `arm_d.py`, `arm_a_m2.py`, `arm_a_ds.py`, `a8k_rerun.py`, `posthoc_*.py`, `final_agg.py`, `strict331_recompute.py`, `b_eagle16.py`, `matrix_final.py`, `prompt_sens.py`, `diag_*.py` | `replication/` |
| `threearm_torch\harness_t.py`, `posthoc_t.py`, `agg_torch.py`, `fix_symeig_rerun.py`, `recon_behavior_t.py`, `recon_v2.py`, `recon_final_tab.py`, `arm_d_t.py`, `smoke_rules_t.py` | `replication/torch_axis/` (plus `harness_t_october.py`: the torch-axis harness as it ran in October, whose decision-time check compared only the first invocation of the tested API) |
| `threearm_tf\harness_tf.py`, `agg_tf.py`, `refusal_split.py`, `arm_d_tf.py`, `judge_tf.py`, `smoke_rules_tf.py` | `replication/tf_axis/` |
| `threearm\judge_summary.py` | `judge/judge_summary.py` |

## Re-running

`paper-tables/gen_tables.py` reads its inputs through `load()`, which looks
each file up by name in this release; it regenerates the tables next to
itself. `judge/judge_summary.py` reads the transcripts and the per-item
records from this release and prints the paper's judge counts;
`judge/judge_x_summary.py` and `judge/judge_pos_summary.py` do the same for
the two further judges and the positive control, from any working directory.
Run them with `python -I -B` so that no bytecode cache is written into the
release. The audits (`replication/posthoc_v22.py` `judge_item`,
`torch_preserved`), `paper-tables/check_numbers.py` (the number assertions;
it opens the records at the original project-relative paths in the left
column) and `supplementary/scripts/e_analyze.py` also need the original
directory layout and the corpora --- the pickled argument dictionaries and
the seed scripts --- which are not redistributed; to re-run them, restore
the original layout in the left column and place the corpora where the
scripts expect them.
