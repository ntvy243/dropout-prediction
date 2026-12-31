from common import *
CATP = dict(iterations=500, depth=6, learning_rate=0.05, l2_leaf_reg=5); XGBP = dict(n_estimators=300, max_depth=4, learning_rate=0.05, min_child_weight=3, reg_lambda=5)
def v1(): return [Model("lgbm", BASE_LGB, "balanced"), Model("cat", CATP, "balanced"), Model("xgb", XGBP, "balanced"), Model("et", {}, "balanced")]
def v2(): return [Model("lgbm", BASE_LGB, "sqrt"), Model("cat", CATP, "sqrt"), Model("xgb", XGBP, "sqrt"), Model("et", {}, "sqrt")]
