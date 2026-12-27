"""One reproducible Optuna study per model, using only development-fold scores."""

from itertools import product
from math import isfinite, prod

import optuna


def search(code, grid, budget, seed, evaluate, trials):
    if not grid or not all(isinstance(v, list) and v for v in grid.values()):
        raise ValueError("No valid search space. Supply nonempty lists.")
    # Sample indices so mixed types and structured estimator options survive intact.
    choices = {}
    for key, values in grid.items():
        choices[key] = []
        for value in values:
            if value not in choices[key]:
                choices[key].append(value)
    ranges = {key: range(len(values)) for key, values in choices.items()}
    limit = min(int(budget), 100, prod(map(len, ranges.values())))
    if limit < 1:
        raise ValueError("Iterations must be positive.")
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            seed=seed, n_startup_trials=min(4, max(1, limit // 3))
        ),
    )
    seen = set()
    remaining = product(*ranges.values())
    successful = []
    while len(seen) < limit:
        trial = study.ask()
        point = tuple(trial.suggest_categorical(k, v) for k, v in ranges.items())
        if point in seen:
            # TPE may revisit a strong setting. Spend the fit on an unseen point.
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            point = next(p for p in remaining if p not in seen)
            study.enqueue_trial(dict(zip(ranges, point)))
            continue
        seen.add(point)
        params = {k: choices[k][i] for k, i in zip(ranges, point)}
        record = {"model_code": code, "number": len(seen), "params": params}
        trials.append(record)
        try:
            result = evaluate(code, params)
            score = result[0]["cv_score"]
            if not isfinite(score):
                raise ValueError("Non-finite validation score")
        except Exception as exc:  # noqa: BLE001 - isolate estimator-specific fit failures
            record["error"] = str(exc)
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            continue
        study.tell(trial, score)
        record["score"] = score
        successful.append((score, params, result, record))
    return sorted(successful, key=lambda x: -x[0])
