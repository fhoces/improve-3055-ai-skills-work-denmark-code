"""The chain from the survey answers to Tables 5 and 6 of Holm and Lorenz (2022), written from the paper.

Steps: recode (items, AI use, occupation, controls) -> PCA of the 14 binary items with varimax -> factor scores ->
weighted OLS with interactions and robust SE (Table 8) -> marginal effects by occupation group (Tables 5 and 6).
"""
import numpy as np
import pandas as pd


def recode(raw, S):
    """Return a frame with the 14 binary items, AI dummies, occupation group, controls and weight. Missing stays NaN."""
    out = pd.DataFrame({"resp_id": raw[S.ID], "w": pd.to_numeric(raw[S.WEIGHT], errors="coerce")})
    for col, name in S.ITEMS:
        v = pd.to_numeric(raw[col], errors="coerce")
        valid = v.isin(list(S.ITEM_SCALE))
        b = np.where(v.isin(S.ITEM_YES_CODES), 1.0, 0.0)
        out[name] = np.where(valid, b, 0.0 if S.DK_AS_ZERO else np.nan)
    for col, name in ((S.AI_DECISIONS, "ai_decisions"), (S.AI_ORDERS, "ai_orders")):
        v = pd.to_numeric(raw[col], errors="coerce")
        valid = v.isin(S.AI_VALID_CODES)
        out[name] = np.where(valid, v.isin(S.AI_DAILY_CODES).astype(float), 0.0 if S.AI_DK_AS_ZERO else np.nan)
    digit = pd.to_numeric(raw[S.ISCO].astype(str).str.strip().str.zfill(S.ISCO_DIGITS).str[0], errors="coerce")
    grp = digit.map(S.OCC_GROUP)
    if S.OCC_OTHER_DIGITS != "drop":
        grp = grp.where(~digit.isin([0, 6]), S.OCC_OTHER_DIGITS)
    out["occ"] = grp
    out["educ"] = pd.to_numeric(raw[S.EDUC], errors="coerce").map(S.EDUC_MAP)
    age = pd.to_numeric(raw[S.AGE], errors="coerce")
    a0, a1, a2 = S.AGE_CUTS
    out["age"] = np.select([(age >= a0) & (age < a1), (age >= a1) & (age < a2), age >= a2], ["18-39", "40-59", "60+"], None)
    out.loc[age < S.AGE_MIN, "age"] = None
    out["industry"] = pd.to_numeric(raw[S.INDUSTRY], errors="coerce").map(S.INDUSTRY_MAP)
    return out


def item_names(S):
    return [n for _, n in S.ITEMS]


def varimax(A, kaiser=False, tol=1e-10, max_iter=1000):
    """Orthogonal varimax rotation (Kaiser 1958). Returns rotated matrix and rotation T (A @ T)."""
    A = np.asarray(A, float)
    h = np.sqrt((A ** 2).sum(1)) if kaiser else np.ones(A.shape[0])
    B = A / h[:, None]
    p, k = B.shape
    T = np.eye(k)
    d_old = 0.0
    for _ in range(max_iter):
        L = B @ T
        U, s, Vt = np.linalg.svd(B.T @ (L ** 3 - L @ np.diag((L ** 2).sum(0)) / p))
        T = U @ Vt
        d = s.sum()
        if d_old != 0 and d / d_old < 1 + tol:
            break
        d_old = d
    return (B @ T) * h[:, None], T


def pca_factors(X, w, S):
    """PCA on the correlation matrix of the binary items, k components, varimax as set by ROTATE_WHAT and KAISER.
    Returns loadings (items x factors, named), rotated variances, eigenvalues, and the standardization used."""
    X = np.asarray(X, float)
    if S.PCA_WEIGHTED:
        ww = w / w.sum()
        mu = (ww[:, None] * X).sum(0)
        C = ((X - mu) * ww[:, None]).T @ (X - mu)
        sd = np.sqrt(np.diag(C)) * np.sqrt(len(X) / (len(X) - 1))
    else:
        mu = X.mean(0); sd = X.std(0, ddof=1)
    Z = (X - mu) / sd
    R = np.corrcoef(Z, rowvar=False) if not S.PCA_WEIGHTED else C / np.outer(np.sqrt(np.diag(C)), np.sqrt(np.diag(C)))
    evals, evecs = np.linalg.eigh(R)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    k = S.N_COMPONENTS
    V = evecs[:, :k]
    if S.ROTATE_WHAT == "scaled_loadings":
        Ar, T = varimax(V * np.sqrt(evals[:k]), kaiser=S.KAISER)
        rot_var = (Ar ** 2).sum(0)
        Vr = Ar / np.sqrt(rot_var)
    elif S.ROTATE_WHAT == "eigenvectors":
        Vr, T = varimax(V, kaiser=S.KAISER)
        rot_var = np.diag(T.T @ np.diag(evals[:k]) @ T)
        Ar = Vr * np.sqrt(rot_var)
    else:
        raise SystemExit("unknown ROTATE_WHAT")
    o = np.argsort(rot_var)[::-1]
    Vr, rot_var, Ar = Vr[:, o], rot_var[o], Ar[:, o]
    names = item_names(S)
    # name each column by its anchor item: the column where the anchor has the largest absolute loading
    cols = {}
    for fac, anchor in S.ANCHORS.items():
        i = names.index(anchor)
        j = int(np.argmax(np.abs(Vr[i])))
        if j in cols.values():
            raise SystemExit(f"STOP: anchor of {fac} falls on a component already named; the factor structure differs")
        cols[fac] = j
    load = pd.DataFrame({f: Vr[:, j] * np.sign(Vr[names.index(S.ANCHORS[f]), j]) for f, j in cols.items()}, index=names)
    load = load[S.FACTOR_ORDER]
    var = pd.Series({f: rot_var[cols[f]] for f in S.FACTOR_ORDER})
    scaled = Ar[:, [cols[f] for f in S.FACTOR_ORDER]]
    return load, var, evals, mu, sd, scaled


def scores(X, load, mu, sd, S):
    Z = (np.asarray(X, float) - mu) / sd
    F = Z @ load.values
    if S.SCORE_METHOD == "unit_variance":
        F = F / F.std(0, ddof=1)
    elif S.SCORE_METHOD != "stata":
        raise SystemExit("unknown SCORE_METHOD")
    return pd.DataFrame(F, columns=load.columns)


def design(d, S):
    """Regressors of the interaction model (Table 8), in its order, plus the constant."""
    X = pd.DataFrame(index=d.index)
    X["AI.decisions"] = d.ai_decisions
    X["AI.orders"] = d.ai_orders
    X["Occ.middling"] = (d.occ == "Middling").astype(float)
    X["Occ.low"] = (d.occ == "Low").astype(float)
    X["AI.decisions*middling"] = X["AI.decisions"] * X["Occ.middling"]
    X["AI.decisions*low"] = X["AI.decisions"] * X["Occ.low"]
    X["AI.orders*middling"] = X["AI.orders"] * X["Occ.middling"]
    X["AI.orders*low"] = X["AI.orders"] * X["Occ.low"]
    for lev in ("secondary_short", "tertiary_long"):
        X["Educ." + lev] = (d.educ == lev).astype(float)
    for lev in ("40-59", "60+"):
        X["Age." + lev] = (d.age == lev).astype(float)
    for lev in dict.fromkeys(S.INDUSTRY_MAP.values()):
        if lev != S.INDUSTRY_REF:
            X["Ind." + lev] = (d.industry == lev).astype(float)
    X["Constant"] = 1.0
    return X


def wls_robust(y, X, w):
    """OLS with sampling weights and HC1 robust covariance, as Stata `regress y x [pw=w]`."""
    y = np.asarray(y, float); Xm = np.asarray(X, float); w = np.asarray(w, float)
    XtWX = Xm.T @ (Xm * w[:, None])
    bread = np.linalg.inv(XtWX)
    b = bread @ (Xm.T @ (w * y))
    e = y - Xm @ b
    u = Xm * (w * e)[:, None]
    n, k = Xm.shape
    V = bread @ (u.T @ u) @ bread * n / (n - k)
    yb = np.average(y, weights=w)
    r2 = 1 - (w * e ** 2).sum() / (w * (y - yb) ** 2).sum()
    return pd.Series(b, index=X.columns), pd.DataFrame(V, index=X.columns, columns=X.columns), r2


def marginal_effects(b, V=None, low_term="low"):
    """Tables 5 and 6: High = b_AI; Middling = b_AI + b_AI*middling; Low = b_AI + b_AI*<low_term>. SE by a'Va."""
    rows = []
    for ai in ("AI.decisions", "AI.orders"):
        for g, extra in (("High", None), ("Middling", f"{ai}*middling"), ("Low", f"{ai}*{low_term}")):
            a = pd.Series(0.0, index=b.index); a[ai] = 1.0
            if extra:
                a[extra] += 1.0
            est = float(a @ b)
            se = float(np.sqrt(a @ V @ a)) if V is not None else np.nan
            rows.append((ai, g, est, se))
    return pd.DataFrame(rows, columns=["ai", "group", "me", "se"])


def run(raw, S):
    d = recode(raw, S)
    items = item_names(S)
    regvars = ["ai_decisions", "ai_orders", "occ", "educ", "age", "industry", "w"]
    items_ok = d[items].notna().all(1)
    reg_ok = items_ok & d[regvars].notna().all(1)
    pca_rows = items_ok if S.PCA_SAMPLE == "items_complete" else reg_ok
    load, var, evals, mu, sd, scaled = pca_factors(d.loc[pca_rows, items].values, d.loc[pca_rows, "w"].values, S)
    dr = d.loc[reg_ok].reset_index(drop=True)
    F = scores(dr[items].values, load, mu, sd, S)
    X = design(dr, S)
    w = dr.w.values if S.REG_WEIGHTED else np.ones(len(dr))
    coefs, ses, mes, r2s, vcovs = {}, {}, [], {}, {}
    for f in S.FACTOR_ORDER:
        b, V, r2 = wls_robust(F[f].values, X, w)
        coefs[f], ses[f], r2s[f], vcovs[f] = b, np.sqrt(np.diag(V)), r2, V
        me = marginal_effects(b, V); me.insert(0, "factor", f); mes.append(me)
    table8 = pd.concat({f: pd.DataFrame({"coef": coefs[f], "se": ses[f]}) for f in S.FACTOR_ORDER}, axis=1)
    return {"recoded": d, "reg_sample": dr, "n_pca": int(pca_rows.sum()), "n_reg": int(reg_ok.sum()), "loadings": load,
            "rot_var": var, "evals": evals, "scaled_loadings": scaled, "scores": F, "X": X, "w": w, "table8": table8, "r2": pd.Series(r2s),
            "me": pd.concat(mes, ignore_index=True), "vcov": vcovs}
