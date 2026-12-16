# Census environment pins (five sources)

All replays run per item in isolated subprocesses with per-item timeouts; the
harness applies a Job-Object memory cap (14 GB) on Windows.

| Source | Source environment (pinned) | Target environment | Target-side loading convention |
|---|---|---|---|
| LEMON | official generator, Python 3.6.8, TF 1.14, Keras 2.2.4 (12 official seed models; mutation chain depth 5, 348 models) | Python 3.12, TF 2.19, Keras 3.9 | direct `keras.saving.load_model(h5, compile=False)` then `predict(inputs)`; the spec-rebuild counterfactual re-instantiates from the generator's JSON |
| Muffin | official `run.py` main loop (generation + detection), Python 3.6, TF 1.14, Keras 2.2.4, three stock backends (tensorflow/theano/cntk) via subprocess | Python 3.12, TF 2.19, Keras 3.9 | bare `keras.saving.load_model` of the h5 the stock run itself wrote — the same convention as the pipeline's own detection phase (`src/incons_detection/train.py`) |
| CEDAR (embedded DocTer pipeline) | Python 3.7.9, TF 2.1.0 (DocTer fuzzer + EAGLE constraint extraction; curated tier 489 seeds, Phase-B tier 1,472) | Python 3.12, TF 2.19, Keras 3.9 | script replay; source-side confirmation replay under TF 2.1 |
| TitanFuzz (torch half) | Python 3.8, PyTorch 1.12.1 | Python 3.12, PyTorch 2.14.1 | script replay on both ends; both-end failures classed corpus-inherent |
| TitanFuzz (tf half) | Python 3.7, TF 2.10 | Python 3.12, TF 2.19 | script replay on both ends; missing-import NameErrors classed environment artifacts |
| GANDALF | published spec corpus (879 TF + 879 torch) | TF side: Keras 3.9 build; torch side: PyTorch 1.12 and 2.14 | spec build; differential pairs replayed with same weights/inputs |

## Documented harness adaptations (Muffin stock re-run)

The stock pipeline itself is unmodified; the driver adapts only:

1. subprocess interpreter paths (`/root/anaconda3/envs/<bk>/bin/python` to the
   pinned local interpreters), with Windows exit codes normalized to the Linux
   convention the pipeline's logging expects;
2. per-round timeout 300 s instead of the original 60 s (slower CPU here; the
   deviation is recorded per model and timeouts are counted as resource
   exclusions, Definition 1(b)).

Generation mode and config mirror `run.py`'s `main()` (template mode).
