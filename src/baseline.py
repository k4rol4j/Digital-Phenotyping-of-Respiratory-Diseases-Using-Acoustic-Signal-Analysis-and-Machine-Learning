"""Baseline classification on hand-crafted features (Coswara).

Design
------
* Unit of evaluation = participant. Every recording of a participant is in the same
  split / CV fold (see src/coswara.py), so no person is ever in train and test at once.
* One classifier per sound type (breathing-deep, breathing-shallow, cough-heavy,
  cough-shallow). Participant score = mean predicted probability over the sound types
  that participant has ("late fusion").
* Model selection uses only the training participants (5 predefined CV folds,
  out-of-fold predictions). The held-out test set is used once, at the end, with the
  model chosen on CV.
* Metric: ROC AUC (threshold-free, robust to class imbalance) + balanced accuracy at
  threshold 0.5. Classes are re-weighted (`class_weight="balanced"`).
* Hyper-parameters are fixed, sensible defaults - no tuning yet, so the CV estimate is
  not optimistic because of tuning.
* Reference baselines without audio: demographics (age, sex) and recording date. If
  audio is not clearly better than these, the audio model may just pick up who / when
  rather than disease.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42
SOUNDS = ["breathing-deep", "breathing-shallow", "cough-heavy", "cough-shallow"]
ALL_CASES = ["asthma", "cld", "pneumonia", "covid", "multiple"]

# task name -> (positive groups, negative groups)
TASKS = {
    "asthma vs healthy": (["asthma"], ["healthy"]),
    "covid vs healthy": (["covid"], ["healthy"]),
    "any condition vs healthy": (ALL_CASES, ["healthy"]),
    "asthma vs covid": (["asthma"], ["covid"]),
}

MODELS = {
    "logreg": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000)),
    # SVC + Platt scaling (sigmoid calibration) to get probabilities for late fusion
    "svm": make_pipeline(StandardScaler(), CalibratedClassifierCV(
        SVC(C=1.0, kernel="rbf", class_weight="balanced"), method="sigmoid", cv=5, ensemble=False)),
    "rf": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample",
                                 n_jobs=-1, random_state=SEED),
}

REFERENCE_MODEL = RandomForestClassifier(n_estimators=300, min_samples_leaf=10, class_weight="balanced_subsample",
                                         n_jobs=-1, random_state=SEED)


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def participants_table(rec: pd.DataFrame) -> pd.DataFrame:
    p = rec.drop_duplicates("id")[["id", "group", "age", "sex", "record_date", "split", "cv_fold"]].copy()
    p["male"] = (p.sex == "male").astype(int)
    p["days"] = (pd.to_datetime(p.record_date) - pd.Timestamp("2020-04-01")).dt.days
    return p.set_index("id")


def task_labels(p: pd.DataFrame, task: str) -> pd.Series:
    """1 = positive group, 0 = negative group; participants outside the task are dropped."""
    pos, neg = TASKS[task]
    sub = p[p.group.isin(pos + neg)]
    return sub.group.isin(pos).astype(int)


def month_balanced(y: pd.Series, p: pd.DataFrame, seed: int = SEED) -> pd.Series:
    """Subsample so that, within every calendar month, positives and negatives are equally many.

    Done separately for train and test participants. After this, the recording month
    carries no information about the label, so whatever the audio model still achieves
    cannot come from *when* people recorded (pandemic waves, app versions).
    """
    rng = np.random.default_rng(seed)
    month = pd.to_datetime(p.loc[y.index, "record_date"]).dt.strftime("%Y-%m")
    split = p.loc[y.index, "split"]
    keep = []
    for _, ids in y.groupby([split, month]):
        pos, neg = ids.index[ids == 1].values, ids.index[ids == 0].values
        n = min(len(pos), len(neg))
        if n:
            keep += list(rng.choice(pos, n, replace=False)) + list(rng.choice(neg, n, replace=False))
    return y.loc[keep]


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def scores(y: np.ndarray, prob: np.ndarray) -> dict:
    return {"auc": roc_auc_score(y, prob), "bal_acc": balanced_accuracy_score(y, prob >= 0.5)}


def bootstrap_auc(y: np.ndarray, prob: np.ndarray, n: int = 2000, seed: int = SEED) -> tuple[float, float]:
    """95% CI of AUC by resampling participants."""
    rng = np.random.default_rng(seed)
    y, prob = np.asarray(y), np.asarray(prob)
    aucs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            aucs.append(roc_auc_score(y[i], prob[i]))
    return tuple(np.percentile(aucs, [2.5, 97.5]))


# ---------------------------------------------------------------------------
# cross-validation (training participants only)
# ---------------------------------------------------------------------------
def oof_audio(feats: pd.DataFrame, cols: list[str], y: pd.Series, p: pd.DataFrame, model) -> pd.DataFrame:
    """Out-of-fold probabilities per recording for one model, one classifier per sound type.

    `feats` has columns id, sound + feature columns. Returns id, sound, prob.
    """
    train_ids = y.index[p.loc[y.index, "split"] == "train"]
    out = []
    for snd in SOUNDS:
        d = feats[(feats.sound == snd) & feats.id.isin(train_ids)]
        X, yy, fold = d[cols].values, y.loc[d.id].values, p.loc[d.id, "cv_fold"].values
        prob = np.full(len(d), np.nan)
        for k in np.unique(fold):
            tr, te = fold != k, fold == k
            m = clone(model).fit(X[tr], yy[tr])
            prob[te] = m.predict_proba(X[te])[:, 1]
        out.append(pd.DataFrame({"id": d.id.values, "sound": snd, "prob": prob}))
    return pd.concat(out, ignore_index=True)


def oof_reference(p: pd.DataFrame, y: pd.Series, cols: list[str], model=REFERENCE_MODEL) -> pd.Series:
    """Out-of-fold probabilities per participant for a no-audio baseline (e.g. age+sex, date)."""
    d = p.loc[y.index[p.loc[y.index, "split"] == "train"]]
    X, yy, fold = d[cols].values, y.loc[d.index].values, d.cv_fold.values
    prob = np.full(len(d), np.nan)
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        prob[te] = clone(model).fit(X[tr], yy[tr]).predict_proba(X[te])[:, 1]
    return pd.Series(prob, index=d.index)


def summarize_oof(oof: pd.DataFrame, y: pd.Series) -> dict:
    """AUC per sound type and for the participant-level fusion."""
    res = {}
    for snd, d in oof.groupby("sound"):
        res[snd] = scores(y.loc[d.id].values, d.prob.values)["auc"]
    fused = oof.groupby("id").prob.mean()
    res["fusion"] = scores(y.loc[fused.index].values, fused.values)["auc"]
    res["fusion_bal_acc"] = scores(y.loc[fused.index].values, fused.values)["bal_acc"]
    res["n_pos"] = int(y.loc[fused.index].sum())
    res["n_neg"] = int((1 - y.loc[fused.index]).sum())
    return res


# ---------------------------------------------------------------------------
# final evaluation on the held-out test participants
# ---------------------------------------------------------------------------
def test_audio(feats: pd.DataFrame, cols: list[str], y: pd.Series, p: pd.DataFrame, model) -> pd.Series:
    """Train on all training participants, return fused test probability per participant."""
    split = p.loc[y.index, "split"]
    train_ids, test_ids = y.index[split == "train"], y.index[split == "test"]
    probs = []
    for snd in SOUNDS:
        d = feats[feats.sound == snd]
        tr, te = d[d.id.isin(train_ids)], d[d.id.isin(test_ids)]
        m = clone(model).fit(tr[cols].values, y.loc[tr.id].values)
        probs.append(pd.DataFrame({"id": te.id.values, "prob": m.predict_proba(te[cols].values)[:, 1]}))
    return pd.concat(probs).groupby("id").prob.mean()


def test_reference(p: pd.DataFrame, y: pd.Series, cols: list[str], model=REFERENCE_MODEL) -> pd.Series:
    split = p.loc[y.index, "split"]
    tr, te = y.index[split == "train"], y.index[split == "test"]
    m = clone(model).fit(p.loc[tr, cols].values, y.loc[tr].values)
    return pd.Series(m.predict_proba(p.loc[te, cols].values)[:, 1], index=te)
