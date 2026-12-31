"""Ensemble with the 18 engineered features but no class weights, on the 15 leakage-aware CV folds (ablation row of Table 10)."""
from sklearn.model_selection import RepeatedStratifiedKFold
from common import *
from run_paper3_compare_defs import CATP, XGBP
_, X, y = load_data(); XF = add_features(X)
def members(): return [Model("lgbm", BASE_LGB, None), Model("cat", CATP, None), Model("xgb", XGBP, None), Model("et", {}, None)]
rows = []
for f, (tr, te) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED).split(X, y)):
    P = np.mean([m.fit(XF.iloc[tr], y[tr]).predict_proba(XF.iloc[te]) for m in members()], 0)
    rows.append(dict(kind="cv", split=f, model="v2 members, no class weights", n_train=len(tr), n_test=len(te), **metrics(y[te], P.argmax(1)))); print(f, flush=True)
pd.DataFrame(rows).to_csv(RESULTS / "unweighted_cv.csv", index=False)
