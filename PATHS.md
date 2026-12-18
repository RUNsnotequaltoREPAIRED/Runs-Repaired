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
| `tools\CEDAR\src\all_constr\tf2.1\<api>.yaml` for the 146 auto-extracted constraint entries of the census (146 files; `tf.keras.layers.Dot` and `tf.keras.layers.dot` differ only in case, so the second keeps CEDAR's own file name `dot2.yaml`) --- the constraints behind Table 9 and §6.3's `dtype=float` example, and `tools\CEDAR\src\EAGLE\api_constraints\tf_constr\23\*.yaml` (the 17 hand-curated EAGLE constraint files of the Phase-A re-run) | `rules/cedar_constraints/auto_extracted/`, `rules/cedar_constraints/eagle_curated/` (the CEDAR/EAGLE artifacts' own files, unmodified) |
| `tools\cedar_corpus\phaseA_replay_report.json`, `phaseB_census.json`, `phaseC_repair_report.json`, `srcenv333_replay.json`, `phaseA_replay.log`, `phaseA_manifest.json` and the `cedar_phase*.py` scripts | `census/cedar/` |
| `tools\lemon_corpus\judge_*_all.json` | `census/lemon/` |
| `gandalf\diff_census.json`, `retention_report.json`, `diff_torch_errors.json`, `stdcnn_seeds.json` | `census/gandalf/` |
| `torch_axis\census_torch1_torch_fix_papi5.json`, `census_torch2_torch_fix_papi5.json` (per-script replays behind the TitanFuzz-torch census counts; the inputs of `census/titanfuzz/census_diff.py`) | `census/titanfuzz/` (same file names) |
| `torch_axis\census_diff_torch_rerun.json` (re-run of `census_diff.py` on the released snapshots, with the one environment artifact excluded explicitly) | `census/titanfuzz/census_diff_torch_rerun.json` |
| `torch_axis\gandalf_torch_census_torch1.json`, `gandalf_torch_census_torch2.json` (per-spec torch-side status of the 879 GANDALF pairs) | `census/gandalf/` (same file names) |
| `audit\out\a6c_muffin_census.json`, `a6e_directbuild_xref.json` and the other `a6*` outputs | `census/` (top level) |
| `paper\gen_tables.py`, `check_numbers.py`; `paper\tables\*.tex` | `paper-tables/` (the tables sit next to the scripts) |

## Scripts

| Path as referenced | Location here |
|---|---|
| `threearm\harness.py`, `llm.py`, `arm_d.py`, `arm_a_m2.py`, `arm_a_ds.py`, `a8k_rerun.py`, `posthoc_*.py`, `final_agg.py`, `strict331_recompute.py`, `b_eagle16.py`, `matrix_final.py`, `prompt_sens.py`, `diag_*.py` | `replication/` |
| `threearm_torch\harness_t.py`, `posthoc_t.py`, `agg_torch.py`, `fix_symeig_rerun.py`, `recon_behavior_t.py`, `recon_v2.py`, `recon_final_tab.py`, `arm_d_t.py`, `smoke_rules_t.py` | `replication/torch_axis/` (plus `harness_t_october.py`: the torch-axis harness as it stood at the end of the October runs --- first invocation only, positional arguments counted under Strict but not under Contract. It also is the gate the December runs of 2026-12-13/14 used, before the v2-metric rewrite of 12-15. Eleven torch records carry runtime flags written by an earlier same-day revision or by the 2026-12-13 regeneration of the symeig items, and do not reproduce from this file; every paper number comes from the post-hoc metric in `harness_t.py`) |
| `threearm_tf\harness_tf.py`, `agg_tf.py`, `refusal_split.py`, `arm_d_tf.py`, `judge_tf.py`, `smoke_rules_tf.py` | `replication/tf_axis/` (plus `harness_tf_october.py`: the tf-axis harness as it ran in October and in the December runs of 2026-12-13/14, before the rewrite of 12-14 19:51; it admits a positional-argument change under Contract, which is how the December reasoning-off run accepts the one candidate the post-hoc audit rejects) |
| `threearm\judge_summary.py` | `judge/judge_summary.py` |

## Counts and their calibers

A few numbers of the paper are sums over records under a stated caliber; this is where each comes from.

| Paper number | How to reproduce it |
|---|---|
| §5.5, 779 free-form-arm LLM calls | `attempts` summed over `arms/*_results.json` records with an `A\|` key, **including** the three torch free-form records later marked `invalid` (`torch.eig/stft/symeig`, four calls that were really made in October); excluding them gives 775. Contract 1,089 and cluster 242 sum the same way. |
| §7.2, "a text-level pattern … would have flagged 59" | The retired pattern in `replication/matrix_final.py` (lines 12–21: `try` with `except`, `if hasattr`, `if getattr`, `if X is None`) applied to the 221 non-empty accepted candidates of the primary condition: 50 + 5 + 4. |
| Table 2, TitanFuzz-torch (6,317 replayed; 591 apparent; 517 both-invalid; 66 drift; 8 outside the both-version set) | `census/titanfuzz/census_diff_torch.json`, computed 2026-10-12 12:46. The source-side snapshot gained 33 entries in a resume at 12:52, so `census_diff.py` on the released snapshots gives overlap 6,300 / drift 67 / both-invalid 518; `census_diff_torch_rerun.json` records that re-run and excludes the one extra drift item (`torch.set_num_interop_threads/3.py`, a Definition-1(d) environment artifact), after which the drift set equals the committed 66. With the full snapshot the 8 remaining apparent failures are 7 (one artifact, four whose source replay died, two absent from the source snapshot). |
| §8.3 / Table 11, the 333-item decomposition | `paper-tables/gen_tables.py`, list `FAMS`: each item's B-arm `reason` is assigned to the **first** matching error-text pattern, in order (removed kwargs, domain checks, dead API, layout flag, constructor-face junk, replay residue; everything else is "Other"). "Domain-check violations" is therefore a label for a regex family: of its 139 items, 46 break a documented scalar range, 86 pass an array (or a non-integer) where a scalar is documented, and 7 fail other type checks (a tuple where integers are required, a missing `shape`, a complex dtype). "Other" (35) is 19 tuples of NumPy integers (reachable by an R-type conversion the baseline trigger does not fire on) and 16 string-garbage literals. |
| §10, clean pools 106 and 107 vs. 103 | `supplementary/records/e_summary.json`: `E9_keras.clean_pool` 68 and `E13_keras.clean_pool` 69 are the LLM layer alone (65 in October); the paper's figures add the 38 rule-layer items (68 + 38 = 106, 69 + 38 = 107, 65 + 38 = 103). |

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
