# The preservation calibers as implemented

This note states the two calibers the paper reports (Strict and Contract), the
code that implements them, and the corrections made to that code during the
revision. Every paper number is regenerated from the records in this release
by `paper-tables/gen_tables.py` (tables) and `paper-tables/check_numbers.py`
(assertions; needs the corpora and the original project layout, see `PATHS.md`).

## What is compared

A repair is judged at the **tested call**: the call of the API the invalid
script failed on. Two calibers score it.

**Strict (conservative).** The callee keeps its exact name and is still called
through the library; a removed binding must hold exactly the source-version
default of its argument; an added binding must restore the source-version
default; no surviving binding changes value.

**Contract (operational).** The callee may be an officially directed migration
(whitelisted); a removal must be named by the error and either no longer
accepted by the target or source-default-valued --- on tf and torch a removal
the migration table prescribes, or of an argument of a constructor the target
says takes no arguments, also qualifies --- for deleting an argument the
target still accepts is a value change in disguise, because the call then
falls back to the default; an addition must be a source-default restoration or
a whitelisted alias migration carrying the source-side value; no surviving
binding changes value.

A **guard** is a try/except handler around the tested call, a conditional
feature check (`hasattr` / `getattr` / `None` test) that encloses it, an
early-exit guard before it, or the same through a helper function. Guards are
flagged separately; a guarded candidate runs but tests nothing.

**Net-run candidates.** In every table of the paper, Strict and Contract are
computed over net-run candidates: those that run, are not empty, and are not
guarded. The per-item records keep the verdict and the guard flag apart.

## Keras axis: `replication/posthoc_v22.py`

`judge_item(item, candidate_source)` resolves the arguments the tested call
actually receives at its call site, against the pickled argument dictionary the
original script deserializes:

- `**data` where `data` is the deserialized dictionary, a copy of it, or a
  filter with literal keys over it is resolved; the effect of `pop` / `del` /
  item assignment / `setdefault` / `update` on the tracked dictionary is
  computed, including keys popped through a loop over a literal list;
- anything the audit cannot resolve is **non-preservation**: a copy of the
  dictionary rebuilt and unpacked at the call site (`Dropout(**fixed)` with
  `fixed` constructed in the script), a filter whose condition depends on a
  non-literal (`k in valid_params` from `inspect.signature`), keys removed at
  runtime from the error text, the dictionary passed to another function,
  positional arguments at the tested call;
- a candidate that rebinds the tested callee (assigns the attribute, defines a
  same-named stand-in and calls it bare) is non-preservation under Strict; it
  is preservation under Contract only on the inert-revival whitelist
  (`manual_variable_initialization`, the one API the rule layer's R-SHIM
  revives);
- "no longer accepted by the target" is read from the target's own error
  (`Unrecognized keyword arguments ...`) or from the target's constructor
  parameter table (`audit/k3_params_v4.json`, introspected from the pinned
  target stack). In the Contract removal judgment the error text decides:
  the parameter-table branch is consulted only for a keyword the error
  already names, so it cannot admit a removal on its own (see *Known limits*
  below);
- `guarded_call(source, api)` is the AST guard detector.

`replication/posthoc_am2ads.py` applies it to the model/budget conditions and
the 8,000-token re-run; `supplementary/scripts/e_analyze.py` to the December
runs; `replication/final_agg.py`, `strict331_recompute.py`, `b_eagle16.py`,
and `judge/judge_summary.py` aggregate.

The per-item audit of every contract-arm attempt --- the October primary
condition and the December contract-arm conditions (reasoning off, the control
samples, the prompt ablation) --- is `supplementary/records/e_audit_contract.json`:
per item, whether the arm accepted it, whether its last runnable candidate is
contract-clean and unguarded (`gate_strict`), and each attempt's verdicts. The
paper's clean pools are the accepted items plus the `gate_strict` items plus the
38 rule-layer items that never reach the LLM.

## tf and torch axes: `torch_preserved(..., err=)` in `replication/torch_axis/harness_t.py`

Both corpora bind arguments inline, so the kernel compares the tested API's
invocations: configuration keywords and positional-argument counts, with the
three writing forms `F(a, k=v)`, `F(k=v)(a)`, and `v = F(k=v); v(a)` read as
one invocation. Every invocation is compared and their count must match.
Strict requires the exact callee name (case-sensitive: a function-to-class
rename such as `tf.losses.hinge` to `tf.losses.Hinge` is a migration, not
strict preservation). Removals must be prescribed by the migration table, or
named by the error and either rejected by the target or equal to the
source-side default (e.g. `reduction=AUTO`); additions must be on the whitelist
with the source-side value (`return_complex=False`, `UPLO='U'`, `mode='reduced'`).
Positional counts may change only in an official form: a whitelisted migration,
a constructor the target says takes no arguments, or a positional constant
re-passed as a same-valued keyword. One directed coercion is admitted under
Contract only: a mask argument wrapped in `.bool()` where the target's error
names the mask. `replication/tf_axis/harness_tf.py` (`preserved_tf`) adds the
tf module-migration and did-you-mean whitelists.

Decision time versus post hoc: the October runs decided on the tested API's
first invocation only (`replication/torch_axis/harness_t_october.py` and
`replication/tf_axis/harness_tf_october.py` are those versions: the torch
file is the end-of-October harness, and both also gated the December runs
of 2026-12-13/14 before the metric was rewritten; eleven torch records carry
runtime flags written by an earlier same-day revision or by the 2026-12-13
regeneration of the symeig items); the
metric above re-judges every invocation, which is how the one tf violation
surfaces. On every axis, *empty* means a zero-byte candidate or one that is
blank or comments only. One post-hoc pass sits outside `torch_preserved`:
`replication/torch_axis/posthoc_t.py` grants preservation when a candidate's
*added* keywords all equal the PyTorch-1.12 defaults of `ReduceLROnPlateau`
(a defensive explicitization that changes no value); on the final data it
affects one free-form item.

The decision-time check on tf and torch (the October harness and the
December re-runs alike) compared the tested API's keyword bindings and
counted positional arguments only under Strict; the Contract branch did not
count them. The October tf violation is a candidate that adds a positional
argument to a call the original made with none --- a shape the live gate
could not see and the post-hoc audit does. The December tf runs each admit
one false success of a different kind: the same positional-argument
violation with reasoning off, a dropped tested call (the call count falls
from two to one) in the control sample, and an unlisted keyword rename
(`alpha` to `negative_slope`) under the prompt ablation.

## Known limits of the implementation

Six boundaries of the audit code, checked against every accepted
candidate; none changes a reported number.

| Where | What the code does | Why it does not matter here |
|---|---|---|
| `judge` (Keras), Contract removal | A removal is "no longer accepted" if the target's error names the keyword, or if the keyword is absent from the error and the constructor parameter table says the target rejects it (`gone` in `posthoc_v22.py`). The Contract verdict additionally requires the keyword to be named by the error (`B_rm_ok`), so the parameter-table branch is never the deciding one: removals rest on the error text alone. The paper's definition also lists a "migration-prescribed" removal; on Keras there is no such path (every removed key must be error-named), while on tf/torch the migration table and the target's "takes no arguments" form are two further admissible paths. | The paper's Contract caliber is defined that way ("error-named and no longer accepted"); the table is a redundant second check. The three implementations agree with each other on every removal in the data: no item is Strict-preserved through a removal and Contract-rejected. |
| `guarded_call` / `_is_guard_test` | Recognizes `hasattr` / `getattr` / `... is None` feature tests and early exits through `return` / `raise` / `continue` / `break`. It does not recognize `sys.exit()`, `assert`, or a bare truthiness test (`if x:`), nor `getattr(obj, "name", <default>)` used as a call-through stand-in. | A stricter detector (adding those forms) run over all accepted candidates on the three axes found no additional guard. The one gap with instances: two free-form candidates reach the tested call through `getattr(tf.keras.backend, "manual_variable_initialization", lambda **kw: None)`, which is not a conditional and so not a guard; they are scored Contract-preserved through the inert-revival whitelist (the API no longer exists and the flag it set is unread), while their `if hasattr(...)`-shaped twins are caught as guards. |
| `judge` (Keras), original bindings | The "original bindings" are loaded from the pickled-argument path written *in the candidate*, not compared against the original script's path. | Of the 2,195 non-empty candidates under `arms/keras_out_*`, 1,695 load a pickle; the 1,693 that spell the file name in full name the original one (same hash; only directory and case differ), and the other 2 truncate the hash (a path that does not exist, so the candidate cannot load a different dictionary either). The remaining 500 bind their arguments inline and load no pickle. No candidate points the audit at a different dictionary. |
| December torch contract gate (`supplementary/scripts/e_run.py`, `judge_torch`) | Called `torch_preserved(orig, cand, api)` without the error text, so removals fell back to the hard-coded legacy keyword list rather than the error-named rule. | Only two items reach the LLM on that axis in the December runs; the post-hoc audit re-judges with the final caliber, and no number depends on the gate's decision. |
| `judge` (Keras), callee whitelist | The Contract caliber's migration whitelist does not carry `tf.keras.layers.experimental.preprocessing.X` to `tf.keras.layers.X`; a candidate that applies that official module move is scored as a rebound callee. | Conservative direction: the two free-form candidates that apply it are scored non-preserving under Contract (admitting them would raise the free-form arm's Contract count from 81 to 83). |
| tf/torch kernel (`torch_preserved`, `preserved_tf`) | The callee face is checked by **name**: a script that rebinds the library attribute to a local stub and calls it under the same name would pass (a synthetic probe confirms this). Positional arguments are compared by **count** only; their expressions and values are not read. | No accepted candidate on either axis rebinds a library attribute (scanned). Positional values: the contract arm's single torch acceptance replaces an input tensor, as the paper's §3.4 says. Strict on these axes is by construction weaker than on Keras, where every binding value is compared, so the per-axis Strict counts are not one ruler; the paper says so where it reports the 136. |

## Corrections made in this revision

| What changed | Why | Effect on the paper |
|---|---|---|
| Keras: arguments resolved at the call site; unresolvable rewrites, runtime key removal, and rebound callees scored non-preservation | The previous audit tracked one variable name; a candidate could rebuild a copy of the dictionary, clamp a value, and unpack it at the call site --- the paper's own running example passed both calibers this way | Free-form arm, primary condition (Table 3): Contract 107 to 90, Strict 66 to 42 |
| Keras: a removed argument the target still accepts is a value change | The contract caliber had admitted any error-named removal; for a value-domain violation the fix is to delete the offending argument and let the call fall back to the default | Contract arm, clean pool: 127 to 103 (October), 150 to 113 (reasoning off), 111 to 93 (prompt ablation) |
| Keras: callee rebinding detected | A locally defined stand-in for a removed API kept the call name | Counted as replacement (Strict and Contract), except the inert-revival whitelist |
| All axes: Strict and Contract over net-run candidates | Guarded candidates ran but tested nothing; the Keras rows had included them while the tf/torch rows did not | Table 3 and Table 4 columns unified; the three-model ordering under Strict changes (GLM-4.6 leads; the primary model and Flash are level) |
| tf/torch: every invocation of the tested API compared | Only the first invocation had been compared | One tf contract-arm acceptance (a positional argument the original never passed) is a violation: 158/158 to 157/158; free-form tf 77 to 76; torch 62 to 61 |
| tf/torch: whitelisted additions must carry the source-side value | The whitelist had been checked by keyword name only | `return_complex=True` is not the source default; the torch free-form item is no longer preserved |
| tf/torch: removals judged from the error text and the source-side default (`reduction=AUTO`) | The decision-time list hardcoded three keyword names and one special case; a removal of the source-side default is not a change of what the source expressed | tf rules arm: Strict 1 to 39; tf contract arm Strict 39 to 76; two refused items whose candidates only delete an error-named, target-rejected argument satisfy the contract under the final audit (`audit/tf_refusal_split.json`: one counted) |
| torch: `torch.symeig` rule translates `upper` into `UPLO='U'` | The hand-transcribed rule dropped `upper`; `torch.linalg.eigh` reads the lower triangle by default, so six rule repairs decomposed the other triangle | The twelve regenerated candidates reconcile with the original output: rule arm genuine differences 6 to 0 |
| Judge summary scored on final candidates under the final calibers | Two tf rows had been counted as positives although their candidates never ran; one row had been judged on an earlier attempt | Positives 61 to 55 (26 torch, 12 Keras, 17 tf), judgments 183 to 165, majority-PARTIAL 7 to 2; rejections now reported per axis (`judge/NOTES.md`) |

Records affected: `audit/*.json`, `arms/torch_results.json` (twelve symeig
records, regenerated by `replication/torch_axis/fix_symeig_rerun.py`),
`behavior/recon_behavior_final.json`, `supplementary/records/e_summary.json`
and `e_audit_keras.json`. Back-ups of the pre-revision records are not part of
the release.
