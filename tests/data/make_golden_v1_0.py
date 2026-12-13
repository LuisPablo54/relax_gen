"""Generate ``golden_v1_0.json``: reference results of RelaxGEN 1.0 (commit d8e1914).

Uses only the 1.0 API. Run it from the repository root against a 1.0 checkout, e.g.::

    git worktree add <tmp>/rg10 d8e1914
    PYTHONPATH=<tmp>/rg10:tests python tests/data/make_golden_v1_0.py
    git worktree remove --force <tmp>/rg10 && git worktree prune

Each case stores the call specification (consumed by ``tests/test_compat_v1_0.py``) and the exact result.
Floats are written by ``json.dump`` (``repr``), so they round-trip exactly.
"""

import json
from pathlib import Path

import numpy as np

import relaxgen
from benchmarks import HEAT_EXCHANGER_BOUNDS, ackley, bump_1d, heat_exchanger, sphere, sphere_vectorized
from relaxgen import SymbolicRegressor, curve_fit_objective

HERE = Path(__file__).parent
DATA = np.loadtxt(HERE.parent / "data.csv", delimiter=",", skiprows=1)

FUNCTIONS = {
    "sphere": sphere,
    "sphere_vectorized": sphere_vectorized,
    "bump_1d": bump_1d,
    "ackley": ackley,
    "heat_exchanger": heat_exchanger,
    "polynomial_fit": curve_fit_objective("polynomial", DATA[:, 0], DATA[:, 1]),
}

GP_DATA = {
    "linear": lambda: (np.linspace(-10, 10, 30), 2 * np.linspace(-10, 10, 30) + 3),
    "quadratic_2d": lambda: (
        np.linspace(-5, 5, 40).reshape(-1, 1),
        np.linspace(-5, 5, 40) ** 2 + 2 * np.linspace(-5, 5, 40) + 1
        + np.random.default_rng(42).normal(0, 0.5, 40),
    ),
}

SPHERE_BOUNDS = [[-5.12, 5.12]] * 3
SMALL = {"population_size": 10, "generations": 15}


def optimizer_cases():
    cases = []
    for method in sorted(relaxgen.api.METHODS):
        for seed in (0, 123):
            cases.append(dict(id=f"{method}-sphere-seed{seed}", method=method, func="sphere", bounds=SPHERE_BOUNDS,
                              direction="minimize", seed=seed, vectorized=False, options=SMALL))
        cases.append(dict(id=f"{method}-bump-max", method=method, func="bump_1d", bounds=[[-2.0, 2.0]],
                          direction="maximize", seed=1, vectorized=False, options=SMALL))
        cases.append(dict(id=f"{method}-sphere-vectorized", method=method, func="sphere_vectorized",
                          bounds=SPHERE_BOUNDS, direction="minimize", seed=0, vectorized=True, options=SMALL))
    for selection in ("tournament", "ranking", "roulette"):
        cases.append(dict(id=f"ga-{selection}-ackley", method="ga", func="ackley", bounds=[[-2.0, 2.0]] * 2,
                          direction="minimize", seed=0, vectorized=False,
                          options={**SMALL, "selection": selection, "bits_per_variable": 8, "elitism": 0,
                                   "mutation_rate": 0.05}))
    cases.append(dict(id="de-heat-exchanger", method="de", func="heat_exchanger",
                      bounds=[list(b) for b in HEAT_EXCHANGER_BOUNDS], direction="maximize", seed=0,
                      vectorized=False, options={"population_size": 20, "generations": 20}))
    cases.append(dict(id="eda-polynomial", method="eda", func="polynomial_fit", bounds=[[-20.0, 20.0]] * 6,
                      direction="minimize", seed=0, vectorized=False,
                      options={"population_size": 30, "generations": 20}))
    cases.append(dict(id="qga-ackley", method="qga", func="ackley", bounds=[[-2.0, 2.0]] * 2,
                      direction="minimize", seed=0, vectorized=False,
                      options={"population_size": 10, "generations": 20}))
    return cases


def gp_cases():
    return [
        dict(id="gp-linear", data="linear", seed=0,
             options={"population_size": 30, "generations": 5, "max_depth": 3}),
        dict(id="gp-quadratic-2d-input", data="quadratic_2d", seed=7,
             options={"population_size": 30, "generations": 5}),
    ]


def run_optimizer(case):
    shortcut = relaxgen.minimize if case["direction"] == "minimize" else relaxgen.maximize
    res = shortcut(FUNCTIONS[case["func"]], case["bounds"], method=case["method"], seed=case["seed"],
                   vectorized=case["vectorized"], **case["options"])
    return {"x": res.x.tolist(), "fun": float(res.fun), "nfev": int(res.nfev), "nit": int(res.nit),
            "history": res.history.tolist()}


def run_gp(case):
    X, y = GP_DATA[case["data"]]()
    model = SymbolicRegressor(seed=case["seed"], **case["options"]).fit(X, y)
    return {"expression": model.expression_, "fitness": float(model.fitness_), "history": model.history_.tolist()}


def main():
    assert relaxgen.__version__ == "1.0.0", "run against a RelaxGEN 1.0 checkout"
    out = {"relaxgen_version": relaxgen.__version__, "optimizers": [], "gp": []}
    for case in optimizer_cases():
        result = run_optimizer(case)
        assert np.isfinite(result["fun"]) and np.all(np.isfinite(result["history"])), case["id"]
        out["optimizers"].append({**case, "result": result})
    for case in gp_cases():
        result = run_gp(case)
        assert np.isfinite(result["fitness"]), case["id"]
        out["gp"].append({**case, "result": result})
    path = HERE / "golden_v1_0.json"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")
    print(f"relaxgen {relaxgen.__version__} from {Path(relaxgen.__file__).parent}")
    print(f"wrote {len(out['optimizers'])} optimizer cases and {len(out['gp'])} GP cases to {path}")


if __name__ == "__main__":
    main()
