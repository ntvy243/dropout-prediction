"""Calibration of predicted probabilities on the 15 leakage-aware CV folds (same folds as run_paper3_compare.py and run_islam_fair.py).
Multiclass Brier score, log loss, top-label expected calibration error (10 equal-width bins); pooled out-of-fold probabilities saved for reliability plots."""
import time
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import log_loss
from common import *
from run_paper3_compare_defs import v1, v2

_, X, y = load_data(); XF = add_features(X)
def brier(y, P): Y = np.eye(3)[y]; return float(((P - Y) ** 2).sum(1).mean())
def ece(y, P, bins=10):
    conf, pred = P.max(1), P.argmax(1); e = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any(): e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)
def bench(tr, te):
    Xtr, Xte = X.iloc[tr], X.iloc[te]; lo, hi = iqr_limits(Xtr); Xtr, Xte = iqr_clip(Xtr, lo, hi), iqr_clip(Xte, lo, hi)
    top, _ = top_k_features(Xtr, y[tr]); Xs, ys = SMOTE(random_state=SEED).fit_resample(Xtr[top], y[tr]); sc = MinMaxScaler().fit(Xs)
    return XGBClassifier(random_state=SEED, eval_metric="mlogloss", n_jobs=N_JOBS).fit(sc.transform(Xs), ys).predict_proba(sc.transform(Xte[top]))
def ens(mk, tr, te): return np.mean([m.fit(XF.iloc[tr], y[tr]).predict_proba(XF.iloc[te]) for m in mk()], 0)
def unweighted():
    return [Model(k, p, None) for k, p in [("lgbm", BASE_LGB), ("cat", dict(iterations=500, depth=6, learning_rate=0.05, l2_leaf_reg=5)),
            ("xgb", dict(n_estimators=300, max_depth=4, learning_rate=0.05, min_child_weight=3, reg_lambda=5)), ("et", {})]]
MODELS = {"Benchmark XGBoost": bench, "Proposed v1": lambda tr, te: ens(v1, tr, te), "Proposed v2": lambda tr, te: ens(v2, tr, te),
          "Ensemble, no class weights": lambda tr, te: ens(unweighted, tr, te)}
rows, oof = [], {n: [] for n in MODELS}; t0 = time.time()
for f, (tr, te) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED).split(X, y)):
    for n, fn in MODELS.items():
        P = np.clip(fn(tr, te), 1e-15, 1); P = P / P.sum(1, keepdims=True)
        rows.append(dict(split=f, model=n, n_train=len(tr), n_test=len(te), brier=brier(y[te], P), log_loss=log_loss(y[te], P, labels=[0, 1, 2]), ece=ece(y[te], P),
                         mean_p_enrolled=float(P[:, 1].mean())))
        if f < 5: oof[n].append(pd.DataFrame({"y": y[te], "p0": P[:, 0], "p1": P[:, 1], "p2": P[:, 2], "idx": te}))
    print("fold", f, f"{time.time()-t0:.0f}s", flush=True)
pd.DataFrame(rows).to_csv(RESULTS / "calibration_folds.csv", index=False)
pd.concat([d.assign(model=n) for n, ds in oof.items() for d in ds]).to_csv(RESULTS / "calibration_oof_repeat1.csv", index=False)
print("done")
