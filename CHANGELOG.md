# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.1.0] - 2026-12-14

With the default hyperparameters, results are identical bit for bit to 1.0.0 with the same seed on the
same platform.

### Added

- Inequality (`constraints`, feasible when `g(x) <= 0`) and equality (`eq_constraints`, `eq_tol`) constraints,
  handled with Deb's feasibility rules in every optimizer and in `minimize`/`maximize`.
- Integer variables with `integrality`: integer variables are rounded within their bounds before evaluation.
- Early stopping with `max_nfev`, `target`, `patience` and `tol`, and per-generation callbacks that receive a
  read-only `GenerationState` (`RegressionState` for `SymbolicRegressor`) and stop the run with a truthy return.
- `OptimizeResult` fields `status`, `constraint_violation`, `feasible` and `violation_history`.
- `GeneticAlgorithm`: `crossover="two_point"` and `"uniform"`, and custom callables for `selection`, `crossover`
  and `mutation`.
- `DifferentialEvolution`: strategies `best/1/bin`, `current-to-best/1/bin` and `rand/2/bin`.
- `boundary` handling (`"clip"`, `"reflect"`, `"random"`) in `DifferentialEvolution` and `EDA`.
- `EDA`: multivariate Gaussian model (`model="multivariate"`, `covariance_scale`).
- `SymbolicRegressor`: multiple input features, `feature_names`, `function_set` with protected unary operators,
  `callback`, early stopping, `n_generations_` and `stop_reason_`.
- `py.typed` marker: the package ships its type hints (PEP 561).
- Documentation site at https://luispablo54.github.io/relax_gen/ with a user guide and an API reference.
- `quickstart.ipynb` notebook with basic examples, runnable locally or in Google Colab.
- Continuous integration on GitHub Actions (ruff, mypy, tests on Python 3.11 to 3.14 and on Windows and macOS,
  notebook, documentation and distribution checks) and a trusted-publishing release workflow.

### Changed

- `OptimizeResult.nit` is the number of completed generations (equal to `generations` unless the run stops early).
- Package metadata: SPDX license expression (`MIT`), classifiers, keywords, project URLs (including the
  documentation) and the `test`, `docs`, `notebook` and `dev` extras.

### Fixed

- `QuantumGeneticAlgorithm` no longer relies on a variable assigned in a previous loop iteration (no change in
  results).

## [1.0.0] - 2026-12-13

Never published on PyPI; 1.1.0 is the first release of the 1.x series on PyPI. This is a breaking release: see the
[migration guide](https://luispablo54.github.io/relax_gen/migration/).

### Added

- Unified API: `minimize` and `maximize` shortcuts with `method="de" | "eda" | "ga" | "qga"`, and one class per
  algorithm (`GeneticAlgorithm`, `QuantumGeneticAlgorithm`, `DifferentialEvolution`, `EDA`, `SymbolicRegressor`)
  with keyword-only hyperparameters.
- `OptimizeResult` with `x`, `fun`, `nfev`, `nit`, `history`, `success` and `message`.
- Reproducible runs with `seed` (an integer or a `numpy.random.Generator`).
- `vectorized=True` to evaluate a whole population in one call.
- Per-variable bounds for every optimizer.
- `curve_fit_objective` and the `polynomial`, `exponential` and `sine` model helpers.
- Opt-in progress output with `verbose`, through the `"relaxgen"` logger.

### Changed

- Parameter names: `population` is now `population_size`, `num_cycles` is now `generations`, and `i_min`, `i_max`,
  `num_variables` and `limits` are replaced by `bounds`, among others (see the
  [migration guide](https://luispablo54.github.io/relax_gen/migration/)).
- The objective receives one individual `x` of shape `(d,)` for every algorithm (or the whole population with
  `vectorized=True`).
- Silent by default: the library no longer prints.

### Removed

- `GEN`, `RelaxGEN`, the `alg_*` methods and the `relax_gen` alias package.

### Fixed

- The wheel did not include the `relaxgen` subpackages, so `import relaxgen` failed after installation.
- Genetic programming never evolved its population.
- The genetic algorithm changed its population size with crossover, and roulette selection returned a random
  individual.
- The quantum genetic algorithm maximized when asked to minimize and supported only one variable.
- The EDA returned a solution that did not match its reported objective value.
- Differential evolution crashed without limits or with fewer than 4 individuals.

## [0.4.1] - 2026-01-25

### Changed

- Package reorganization: algorithms moved to `relaxgen.algorithms` and imports were updated.
- Differential evolution and genetic programming (added in 0.4.0).

### Known issues

- The published wheel does not include the subpackages, so `import relaxgen` fails. Use 1.1.0 or later.

Earlier versions are described in the [git history](https://github.com/LuisPablo54/relax_gen/commits/main).

[Unreleased]: https://github.com/LuisPablo54/relax_gen/compare/v1.1.0...HEAD
[1.1.0]: https://github.com/LuisPablo54/relax_gen/releases/tag/v1.1.0
[1.0.0]: https://github.com/LuisPablo54/relax_gen/pull/1
[0.4.1]: https://pypi.org/project/relax-gen/0.4.1/
