# Changelog

Format: based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)

## [Unreleased]

## [1.1.0] - 2026-12-20

**Breaking Change**

### Changes

- Added: `CumulativeLogitLoss` (ordinal cumulative-logit likelihood for level targets).
- Added: kernels recompile on the next `fit` or `infer` when the generated code changed (for example new loss parameters).
- Added: `CumulativeLogitLoss.set_logit_thresholds`.
- Added: `infer(X)`, returns namedtuple `Inference(y_pred, y_prob, v)`.
- Added: `calc_class_sums(X)`, the class sums `v`.
- Added: `vote_sensitivity(X)`, the change in each class sum when one input feature is set to each of its values.
  Shape `(N, n_feats, V, n_classes)`, NaN outside a feature's range. No convolution yet.
- Removed: `to_prob`; use `predict_proba`.
- Fixed: `class_active` honored in coalesced feedback and in voting.
- Some functions with `sklearn` semantics:
  - `decision_function(X)`: Returns the class sums `v`, same as `calc_class_sums`.
  - `predict_proba(X)`: Returns the `y_prob`.
  - `predict(X)`: Returns the `y_pred`.
- Loss-Guided TM:
  - Optimized the whole `delta_l` mechanism.
  - Added: `delta_l_method` option, `"exact"` (default) or `"first-order"`.
  - `lambda_` scaled by `NORM`: feedback probability is `1 - exp(-lambda_ * NORM * |delta_L|)`, so `lambda_` does
    not depend on the number of clauses.
  - Added: `loss_sensitivity(X, Y)`, the change in each sample's loss when one input feature is set to each of its
    values. Shape `(N, n_feats, V)`, NaN outside a feature's range. No convolution yet.
  - Added: classifiers accept soft targets in `[0, 1]`.
  - Added: `prepare_Y` warns when the target rows do not sum to 1, when using activations like `softmax`.
  - Added: `ActLoss.decision_threshold` and `ActLoss.normalized`, with `set_decision_threshold()`.
  - Removed: classifier `decision_threshold` property; use `ActLoss.decision_threshold`.
  - Binary and multi-label `predict` raise `ValueError` when no decision threshold is set; `infer` returns
    `y_pred=None`.
  - Removed: `grad` feedback type.
  - Overhauled the `ActLoss` system.
  - Custom `ActLoss` defined with C expressions; `act`, `src` and `ActFn` removed.
  - Loss calculation more accurate by doing them in logit form. `eps` removed.
- Clause weights are clause-major, `(n_clauses, n_classes)`.
- Fit loop and hooks moved from device to model.
- Added: saved models record the ytm version; models saved by 1.0.x are upgraded on load.
- Added: short `repr` for models, configs, `ActLoss`, TA initializers and `ClauseInfo`.

### Breaking

- `predict(X)` returns only `y_pred`, not a tuple.
- `to_prob` removed and merged with general inference path (`infer_batch`).
- Clause weights are clause-major.
- Fit loop and hooks moved from device to model.
- Loss-Guided TM:
  - Custom `ActLoss` defined with C expressions.
  - Classifier `decision_threshold` property removed.
  - Binary and multi-label `predict` without a decision threshold raise `ValueError` instead of returning the
    prediction probabilities.
  - `lambda_` is in new units: divide old values by `NORM` (`n_clauses / 2`, or `n_clauses` without negative clauses). For example, `lambda_=25` with 80000 clauses becomes `6.25e-4`.
- Removed: `ytm._o` (old implementations), moved to `archive/` in the repo and no longer installed.

### Deprecations

- `score`: use `decision_function` or `predict_proba`.
- Loss-Guided TM: `fb_signal`, ignored.

## [1.0.1] - 2026-10-28

### Changes

- Added: versioned docs on GitHub Pages with a version switcher (`pixi run docs-publish`).
- Faster inference, fit and interpretation for all-binary features: clauses and inputs are bit-packed on CPU and CUDA.
- Fixed: `ClauseInfo.print` docstring list; the docs build is free of warnings.

## [1.0.0] - 2026-10-27

First stable release.

### Changes

- Added: Loss-Guided TM, `ytm.guided`: clause weights learned from a loss, with `ActLoss` pairs (`SoftmaxCE`, `SigmoidBCE`, `MSE`, `MAE`, `Huber`, `ASL`, `SCE`, `Tversky`, `FocalBCE`, `FocalCE`).
- Added: `ytm.simple`, a pure numpy reference TM.
- Added: TA initializers, `ta_init` (`ConstTAInit`, `UniformTAInit`, `SampleTAInit`), and `weight_init`.
- Added: device strings, `"cpu:N"` and `"cuda:N"`, in the constructor and `to()`.
- Added: `transform`; `wic` and `wac` as model methods.
- Added: `ClauseInfo.print` and `clause_to_str`.
- Added: `boost_tp_inc` and `boost_tp_dec`, replacing `boost_tp_fb`.
- Added: per-sample class sampling for non-coalesced models.
- Added: Sphinx docs.
- `ytm.discrete` renamed to `ytm.tm`; old modules moved to `ytm._o`.
- Options in config dataclasses (`TMConfig`, `DeviceConfig`), replacing `TMArgs`.
- Batch sizes chosen from free device memory; fit splits samples into chunks that fit.
- Faster CPU and CUDA kernels: bit-packed inference for all-binary features on CPU, vote sums, RNG, feedback.
- Removed: `batch_size` from `fit`, `predict` and `score`.
- Removed: `freeze_clauses`, `unfreeze_clauses`.
- Removed: `get_state_dict`, `load_state_dict`, `from_state_dict`; use pickle.
- Removed: `ytm.discrete.interpret` functions; use the `wic` and `wac` methods.
- Removed: `ThermometerBinarizer`.
- Fixed: `max_includes` budget check.
- Fixed: negatives encoded as `T_min`.
- Fixed: exact T1a increment without boost.
- Fixed: position literals only with patches.
- Fixed: pickling rebuilds the device from the saved state, without rerunning the initializer.
- ...

### Breaking

- `ytm.discrete` renamed to `ytm.tm`.
- `TMArgs` replaced by config dataclasses; `-1` defaults (`seed`, `max_includes`, `include_state`) are now None.
- `batch_size` removed.
- `freeze_clauses`, state dict methods and interpret functions removed.
- `boost_tp_fb` replaced by `boost_tp_inc` and `boost_tp_dec`.
- ...

## [0.7.4] - 2026-06-28

### Changes

- Added: `normalize` option in `wac` and `wic`, default True.
- Added: `ytm.utils.print_table`.
- Better progress bars.
- Docs for base and utils; examples overhaul.

## [0.7.3] - 2026-06-23

### Changes

- Fixed: per-epoch seeding.

## [0.7.2] - 2026-06-08

### Changes

- Added: `wic`, global clause importance.

## [0.7.1] - 2026-06-03

### Changes

- Added: `get_state_dict`, `load_state_dict` and `from_state_dict`.
- Added: `batch_size` and `force_repack` in `wac`.
- Added: loading pickles from older module paths.
- `set_nthreads` renamed to `set_threads`.
- Fixed: `get_clauses()` returned garbage values.

### Breaking

- `set_nthreads` renamed to `set_threads`.

## [0.7.0] - 2026-05-25

First tagged release.

[Unreleased]: https://github.com/cair/YTM/compare/v1.1.0...HEAD
[1.1.0]: https://github.com/cair/YTM/compare/v1.0.1...v1.1.0
[1.0.1]: https://github.com/cair/YTM/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/cair/YTM/compare/v0.7.4...v1.0.0
[0.7.4]: https://github.com/cair/YTM/compare/v0.7.3...v0.7.4
[0.7.3]: https://github.com/cair/YTM/compare/v0.7.2...v0.7.3
[0.7.2]: https://github.com/cair/YTM/compare/v0.7.1...v0.7.2
[0.7.1]: https://github.com/cair/YTM/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/cair/YTM/releases/tag/v0.7.0
