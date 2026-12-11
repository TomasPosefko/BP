import time
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    precision_recall_fscore_support,
    confusion_matrix
)

from config import COL, GENS, EQUAL_SPAM, TARGET_FPR


# Príprava dát pre klasifikáciu
def get_data(real, spam, gens, split, norm=False,
             length_range=None, equal_spam=False, seed=42):

    col = "text_norm" if norm else COL["text"]

    r = real[real["split"] == split]
    ss = [spam[g][spam[g]["split"] == split] for g in gens]

    if length_range is not None:
        lo, hi = length_range
        r = r[r["n_words"].between(lo, hi)]
        ss = [s[s["n_words"].between(lo, hi)] for s in ss]

    s = pd.concat(ss)

    if equal_spam and len(gens) > 1:
        s = s.sample(n=len(s) // len(gens), random_state=seed)

    X = np.concatenate([r[col].values, s[col].values])
    y = np.r_[np.zeros(len(r)), np.ones(len(s))]

    return X, y


# TF-IDF vektorizácia
def make_vec(kind):
    if kind == "word":
        return TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=3,
            sublinear_tf=True
        )

    if kind == "char":
        return TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=5,
            sublinear_tf=True,
            max_features=300000
        )

    raise ValueError(kind)


# Výber prahu podľa maximálneho F1
def best_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12)

    return th[np.argmax(f1[:-1])]


# Recall pri maximálnom povolenom FPR
def recall_at_fpr(y, p, fpr_max):
    fpr, tpr, _ = roc_curve(y, p)

    return tpr[fpr <= fpr_max].max()


# Trénovanie modelu
def fit(real, spam, gens, seed, kind="word",
        norm=False, length_range=None):

    Xtr, ytr = get_data(
        real, spam, gens, "train", norm,
        length_range, EQUAL_SPAM, seed
    )

    vec = make_vec(kind)

    clf = LogisticRegression(
        max_iter=2000,
        class_weight="balanced"
    )

    clf.fit(vec.fit_transform(Xtr), ytr)

    Xva, yva = get_data(
        real, spam, gens, "val", norm, length_range
    )

    p = clf.predict_proba(vec.transform(Xva))[:, 1]
    thr = best_threshold(yva, p)

    return vec, clf, thr


# Vyhodnotenie modelu
def evaluate(model, real, spam, gens, seed, kind,
             norm=False, length_range=None):

    vec, clf, thr = model
    rows = []

    for g in GENS:
        Xte, yte = get_data(
            real, spam, [g], "test", norm, length_range
        )

        p = clf.predict_proba(vec.transform(Xte))[:, 1]
        pred = p >= thr

        pr, rc, f1, _ = precision_recall_fscore_support(
            yte, pred, average="binary", zero_division=0
        )

        tn, fp, fn, tp = confusion_matrix(
            yte, pred, labels=[0, 1]
        ).ravel()

        rows.append({
            "train": "+".join(gens),
            "test": g,
            "in_domain": g in gens,
            "seed": seed,
            "kind": kind,
            "norm": norm,
            "lenmatch": length_range is not None,
            "pr_auc": average_precision_score(yte, p),
            "roc_auc": roc_auc_score(yte, p),
            "recall_at_fpr": recall_at_fpr(yte, p, TARGET_FPR),
            "f1": f1,
            "precision": pr,
            "recall": rc,
            "thr": thr,
            "n_test_spam": int(yte.sum()),
            "base_rate": yte.mean(),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "fpr": fp / (fp + tn),
            "fnr": fn / (fn + tp)
        })

    return rows


# Priemer a smerodajná odchýlka
def mean_std(df, index, columns, value="pr_auc"):
    g = df.groupby(index + columns)[value]

    m = g.mean().unstack(columns).round(3)
    s = g.std().fillna(0).unstack(columns).round(3)

    return m.astype(str) + " ± " + s.astype(str)