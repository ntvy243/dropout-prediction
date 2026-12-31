"""Training and inference time per fold: benchmark pipeline (IQR clip, ExtraTrees top-20, SMOTE, Min-Max, XGBoost)
vs proposed v2 ensemble (18 engineered features + 4 cost-sensitive members) and each member alone. 15 folds, 2 CPU threads."""
import sys, time, json
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import *
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import RepeatedStratifiedKFold
_, X, y = load_data()
CATP = dict(iterations=500, depth=6, learning_rate=0.05, l2_leaf_reg=5)
XGBP = dict(n_estimators=300, max_depth=4, learning_rate=0.05, min_child_weight=3, reg_lambda=5)
def members(): return {"LightGBM": Model("lgbm", BASE_LGB, "sqrt"), "CatBoost": Model("cat", CATP, "sqrt"),
                       "XGBoost": Model("xgb", XGBP, "sqrt"), "ExtraTrees": Model("et", {}, "sqrt")}
rows = []
for f, (tr, te) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED).split(X, y)):
    Xtr, Xte = X.iloc[tr], X.iloc[te]
    # benchmark
    t0 = time.perf_counter()
    lo, hi = iqr_limits(Xtr); Xc = iqr_clip(Xtr, lo, hi)
    top, _ = top_k_features(Xc, y[tr]); Xs, ys = SMOTE(random_state=SEED).fit_resample(Xc[top], y[tr]); sc = MinMaxScaler().fit(Xs)
    t1 = time.perf_counter()
    m = XGBClassifier(random_state=SEED, eval_metric="mlogloss", n_jobs=N_JOBS).fit(sc.transform(Xs), ys)
    t2 = time.perf_counter()
    m.predict(sc.transform(iqr_clip(Xte, lo, hi)[top]))
    t3 = time.perf_counter()
    rows.append(dict(fold=f, model="Benchmark XGBoost pipeline", prep=t1 - t0, fit=t2 - t1, train=t2 - t0, infer=t3 - t2, n_test=len(te), n_fit=len(ys)))
    # proposed
    t0 = time.perf_counter(); Ftr = add_features(Xtr); t1 = time.perf_counter()
    fit_t, inf_t, probs = {}, {}, []
    for k, mm in members().items():
        a = time.perf_counter(); mm.fit(Ftr, y[tr]); b = time.perf_counter()
        Fte = add_features(Xte); p = mm.predict_proba(Fte); c = time.perf_counter()
        fit_t[k] = b - a; inf_t[k] = c - b; probs.append(p)
        rows.append(dict(fold=f, model=k + " (v2 weights)", prep=t1 - t0, fit=b - a, train=(t1 - t0) + (b - a), infer=c - b, n_test=len(te), n_fit=len(tr)))
    rows.append(dict(fold=f, model="Proposed ensemble (v2)", prep=t1 - t0, fit=sum(fit_t.values()), train=(t1 - t0) + sum(fit_t.values()),
                     infer=sum(inf_t.values()), n_test=len(te), n_fit=len(tr)))
    print(f, {r["model"]: round(r["train"], 2) for r in rows[-6:]}, flush=True)
df = pd.DataFrame(rows); df.to_csv(RESULTS / "timing_folds.csv", index=False)
s = df.groupby("model").agg(train_mean=("train", "mean"), train_sd=("train", "std"), prep=("prep", "mean"), fit=("fit", "mean"),
                            infer_mean=("infer", "mean"), infer_sd=("infer", "std"), n_test=("n_test", "mean"))
s["infer_ms_per_1000"] = s.infer_mean / s.n_test * 1e6
print(s.round(4)); s.to_csv(RESULTS / "timing_summary.csv")
