"""Does the TreeSHAP ranking of the LightGBM member represent the ensemble? Seed-42 hold-out split, v2 ensemble.
Compares group-level global importance of (i) each member's own SHAP values and (ii) model-agnostic SHAP of the full
soft-voting ensemble (PermutationExplainer on the averaged class probabilities)."""
import sys, time, json
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import *
import shap
from scipy.stats import kendalltau, spearmanr
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.model_selection import train_test_split
_, X, y = load_data(); F = add_features(X)
tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED)
Ftr, Fte = F.iloc[tr], F.iloc[te]
CATP = dict(iterations=500, depth=6, learning_rate=0.05, l2_leaf_reg=5)
XGBP = dict(n_estimators=300, max_depth=4, learning_rate=0.05, min_child_weight=3, reg_lambda=5)
M = {"LightGBM": Model("lgbm", BASE_LGB, "sqrt"), "CatBoost": Model("cat", CATP, "sqrt"), "XGBoost": Model("xgb", XGBP, "sqrt"), "ExtraTrees": Model("et", {}, "sqrt")}
for m in M.values(): m.fit(Ftr, y[tr])
ens = lambda A: np.mean([m.predict_proba(pd.DataFrame(A, columns=F.columns)) for m in M.values()], axis=0)
# correlated-feature groups, as in the paper (label-free, training part)
rho = spearmanr(Ftr).correlation; rho = np.nan_to_num(rho); D = 1 - np.abs(rho); np.fill_diagonal(D, 0); D = (D + D.T) / 2
grp = fcluster(linkage(squareform(D, checks=False), "average"), t=0.2, criterion="distance")
groups = {g: [c for c, k in zip(F.columns, grp) if k == g] for g in sorted(set(grp))}
rng = np.random.default_rng(0); idx = rng.choice(len(te), 300, replace=False); Xe = Fte.iloc[idx]
def group_imp(phi):            # phi: (n, p, K) -> group importance |sum over group| averaged over n and K
    return pd.Series({g: np.abs(phi[:, [F.columns.get_loc(c) for c in cols], :].sum(1)).mean() for g, cols in groups.items()})
imp = {}
t0 = time.time()
for k, m in M.items():
    ex = shap.TreeExplainer(m.m)
    if k == "CatBoost":
        from catboost import Pool
        v = m.m.get_feature_importance(Pool(Xe, label=y[te][idx]), type="ShapValues")   # (n, K, p+1)
        phi = np.transpose(v[:, :, :-1], (0, 2, 1))
    else:
        phi = np.asarray(ex.shap_values(Xe))
        if phi.ndim == 3 and phi.shape[0] == 3 and phi.shape[2] == F.shape[1]: phi = np.transpose(phi, (1, 2, 0))
    imp[k] = group_imp(phi); print(k, phi.shape, f"{time.time()-t0:.0f}s", flush=True)
bg = shap.sample(Ftr, 100, random_state=0)
pe = shap.PermutationExplainer(ens, bg.to_numpy())
sv = pe(Xe.to_numpy(), max_evals=2 * F.shape[1] + 1, silent=True)
phi = np.asarray(sv.values); imp["Ensemble (model-agnostic SHAP)"] = group_imp(phi); print("ensemble", phi.shape, f"{time.time()-t0:.0f}s", flush=True)
I = pd.DataFrame(imp); I.index = [groups[g][0] + (f" (+{len(groups[g])-1})" if len(groups[g]) > 1 else "") for g in I.index]
I.to_csv(RESULTS / "shap_check_group_importance.csv")
ref = I["Ensemble (model-agnostic SHAP)"]; out = []
def topk(s, k): return set(s.sort_values(ascending=False).index[:k])
for c in I.columns:
    out.append(dict(model=c, tau=kendalltau(I[c], ref).statistic, top3=len(topk(I[c], 3) & topk(ref, 3)) / 3,
                    top5=len(topk(I[c], 5) & topk(ref, 5)) / 5, top10=len(topk(I[c], 10) & topk(ref, 10)) / 10,
                    top5_list="; ".join(I[c].sort_values(ascending=False).index[:5])))
mean_members = I[list(M)].rank(ascending=False).mean(1)
out.append(dict(model="Mean rank of four members", tau=kendalltau(-mean_members, ref).statistic))
o = pd.DataFrame(out); o.to_csv(RESULTS / "shap_check_agreement.csv", index=False); print(o.round(3).to_string()); print(len(groups), "groups")
