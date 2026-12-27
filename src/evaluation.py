import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, log_loss, precision_score,
                             recall_score, roc_auc_score, roc_curve, auc)


class CalibratedClassifier(ClassifierMixin, BaseEstimator):
    """Wrap a fitted classifier, preserving the simulator's transformed-space interface."""
    def __init__(self, estimator, method):
        self.estimator = estimator
        self.method = method

    def fit(self, X, y):
        raise ValueError("Rebuild calibrated pipelines with an independent calibration split.")

    def calibrate(self, X, y):
        self.classes_ = np.array([0, 1])
        scores = self.estimator.predict_proba(X)[:, 1]
        if self.method == "sigmoid":
            self.mapper_ = LogisticRegression(C=1e3).fit(scores[:, None], y)
        else:
            self.mapper_ = IsotonicRegression(out_of_bounds="clip").fit(scores, y)
        return self

    def predict_proba(self, X):
        scores = self.estimator.predict_proba(X)[:, 1]
        if self.method == "sigmoid":
            p = self.mapper_.predict_proba(scores[:, None])[:, 1]
        else:
            p = self.mapper_.predict(scores)
        return np.column_stack([1-p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= .5).astype(int)


def metrics(y, p):
    pred = p >= .5
    values = dict(roc_auc=roc_auc_score(y, p), average_precision=average_precision_score(y, p),
                  accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                  recall=recall_score(y, pred), f1=f1_score(y, pred),
                  brier=brier_score_loss(y, p), log_loss=log_loss(y, p),
                  calibration_bias=abs(np.mean(p)-np.mean(y)))
    if not np.isfinite(list(values.values())).all():
        raise ValueError("Nonfinite evaluation metric.")
    return {k: float(v) for k, v in values.items()}


def compute_ks_and_curves(y_true, y_prob, ks_rows=10):
    y, p = np.asarray(y_true), np.asarray(y_prob, dtype=float)
    if set(y) != {0, 1} or ks_rows < 1:
        raise ValueError("Need both binary classes and positive band count.")
    result = metrics(y, p)
    fpr, tpr, _ = roc_curve(y, p)
    points = np.unique(np.linspace(0, len(fpr)-1, min(61, len(fpr)), dtype=int))
    frame = pd.DataFrame(dict(actual=y, pd=p))
    # Assign ties together by their average rank.
    ranks = frame.pd.rank(ascending=False)
    frame["decile"] = ((ranks-1)*min(ks_rows, len(y))/len(y)).astype(int)+1
    bands = frame.groupby("decile", as_index=False).agg(
        total=("actual", "size"), bads=("actual", "sum"), avg_pd=("pd", "mean"))
    bands["goods"] = bands.total-bands.bads
    bands["bad_rate_pct"] = 100*bands.bads/bands.total
    for kind in ("bad", "good"):
        counts = bands[kind+"s"]
        bands["pct_"+kind+"s"] = 100*counts/counts.sum()
        bands["cum_"+kind+"_pct"] = 100*counts.cumsum()/counts.sum()
    bands["ks_diff"] = abs(bands.cum_bad_pct-bands.cum_good_pct)
    bands["cum_pop_pct"] = 100*bands.total.cumsum()/len(y)
    bands["lift"] = bands.cum_bad_pct/bands.cum_pop_pct
    reliability = frame.groupby(np.minimum((p*10).astype(int), 9)).agg(
        count=("pd", "size"), predicted=("pd", "mean"), observed=("actual", "mean"))
    from sklearn.metrics import precision_recall_curve
    precision, recall, _ = precision_recall_curve(y, p)
    return dict(**result, gini=2*result["roc_auc"]-1, pr_auc=float(auc(recall, precision)),
                ks_stat=float(100*max(abs(tpr-fpr))), baseline_bad_rate_pct=float(100*y.mean()),
                mean_pd=float(p.mean()), calibration_curve=reliability.to_dict("records"),
                confusion_matrix=confusion_matrix(y, p >= .5, labels=[0, 1]).tolist(),
                roc_curve=dict(fpr=fpr[points].tolist(), tpr=tpr[points].tolist()),
                ks_table=bands.to_dict("records"))


def recommend(rows, warnings):
    """Equal-weight average ranks, with tied values sharing rank."""
    costs = {}
    for r in rows:
        cid = r["candidate_id"]
        code = cid.split("__")[0]
        costs[cid] = dict(objective=-r["cv_score"], discrimination=-r["cv_roc"],
                          probability_error=r["cv_brier"], calibration_bias=r["cv_bias"],
                          variability=r["cv_roc_std"], overfit=max(0., r["roc_gap"]),
                          complexity=0 if code in ("LR", "LDA", "NB") else 1 if code == "DT" else 2)
    ranks = pd.DataFrame(costs).T.rank()
    winner = ranks.mean(axis=1).idxmin()
    best = ranks.loc[winner]
    return dict(candidate_id=winner, ranks=ranks.to_dict("index"),
                reasons=["Lowest average development rank. Ties favor the optimization objective.",
                         *[f"Joint or sole leader for {k.replace('_', ' ')}." for k in best.index
                           if best[k] == ranks[k].min()]],
                tradeoffs=[f"Another candidate ranks better for {k.replace('_', ' ')}."
                           for k in best.index if best[k] > ranks[k].min()],
                warnings=["Selection CV can be optimistic. Review independent results and policy.",
                          *sorted({w["action"] for w in warnings})])
