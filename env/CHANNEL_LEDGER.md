# Request ledger (served-model echo, per record)

Generated from the result records by the ledger-builder script used during assembly (not included);
full data in `request_ledger.json`.

`served_model` is the model identifier the endpoint echoed in its response for that record (not the request's slot name).
Records with an echo: **1020**; distinct served identifiers: {'glm-5.3': 1020}.

| Source records | What | Records with echo | Served-model counts |
|---|---|---|---|
| `threearm/threearm_results.json` | keras-axis arms (A free-form, C contract), primary condition | 344 | {'glm-5.3': 344} |
| `threearm/d_clusters.json` | keras-axis cluster arm (D): one generation per cluster | 137 | {'glm-5.3': 137} |
| `threearm/a8k_rerun.json` | keras-axis free-form 8,000-token re-run of the empty-candidate items | 98 | {'glm-5.3': 98} |
| `threearm/diag_empty2.json` | keras-axis two-item diagnostic (8,000-token) | 2 | {'glm-5.3': 2} |
| `threearm_tf/threearm_tf_results.json` | tf-axis arms (A free-form, C contract) | 267 | {'glm-5.3': 267} |
| `threearm_tf/d_clusters_tf.json` | tf-axis cluster arm (D) | 85 | {'glm-5.3': 85} |
| `threearm_torch/threearm_torch_results.json` | torch-axis arms (A free-form, C contract; includes 3 pre-migration A records later marked `invalid` and excluded from counts, leaving 64 valid echoes) | 67 | {'glm-5.3': 67} |
| `threearm_torch/d_clusters_torch.json` | torch-axis cluster arm (D) | 20 | {'glm-5.3': 20} |

## LLM outputs without a served-model echo

These called the vendor API directly; the request's model name is in the script, but the response's echoed
identifier was not recorded at run time:

| Records | What | Script |
|---|---|---|
| `threearm/am2_rerun.json` | keras-axis free-form model swap 1 (GLM-4.6, vendor API) | `replication/arm_a_m2.py` |
| `threearm/ads_rerun.json` | keras-axis free-form model swap 2 (DeepSeek V4.1-Flash, vendor API) | `replication/arm_a_ds.py` |
| `threearm/prompt_sens.json` | keras-axis prompt-wording sensitivity probe | `replication/prompt_sens.py` |
| `threearm_torch/judge_torch.json` | independent judge, torch axis | `judge/judge_torch.py` |
| `threearm/judge_keras.json` | independent judge, Keras axis | `judge/judge_keras.py` |
| `threearm_tf/judge_tf.json` | independent judge, tf axis | `replication/tf_axis/judge_tf.py` |

## What is and is not here

- Raw response dumps were not persisted: what the runs saved is the candidate text plus this per-record
  usage/attempt information. Prompt texts are in `replication/` (system/user prompt builders).
- The primary channel was a local proxy whose request slot name differs from the upstream model; the
  echoed identifier is the evidence binding each record to the served model, and it is uniform in every
  record that carries one.
