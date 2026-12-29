"""Checks of the chain. Printed values of the paper live here only (T1 to T3), typed from the accepted manuscript.

python3 test/test_all.py <survey csv> <out folder>   -> writes <out>/checks.txt, exit 1 if any check fails.
T4 and T5 recompute from the raw file with code written apart from code/pipeline.py.
"""
import json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "code"))
import settings as S
import pipeline as P

FACT = ["Monotony", "Constraints", "HPWP1", "Autonomy", "HPWP2"]
# Table 8 (manuscript page 32): AI terms of the interaction regressions, columns in FACT order.
T8 = {"AI.decisions": [-0.289, 0.390, 0.400, 0.029, 0.327], "AI.orders": [0.011, 0.679, -0.204, -0.528, 0.258],
      "AI.decisions*middling": [0.276, -0.249, 0.530, 0.111, 0.063], "AI.decisions*low": [0.079, -0.502, 0.086, -0.247, -0.197],
      "AI.orders*middling": [0.596, 0.560, 0.006, 0.568, -0.276], "AI.orders*low": [-0.336, 0.097, 0.628, 0.769, 0.074]}
# Tables 5 and 6 (pages 26 and 27): marginal effects, rows High, Middling, Low.
T5 = {"High": [-0.289, 0.390, 0.340, 0.029, 0.327], "Middling": [-0.012, 0.141, 0.930, 0.140, 0.390],
      "Low": [-0.210, -0.112, 0.486, -0.218, 0.130]}
T6 = {"High": [0.011, 0.679, -0.204, -0.528, 0.258], "Middling": [0.607, 1.238, -0.197, 0.039, -0.018],
      "Low": [-0.326, 0.776, 0.424, 0.241, 0.332]}
# Table 3 (page 23): rows in the order printed, columns in FACT order.
T3 = [[-0.4362, 0.1127, 0.2475, 0.0253, 0.005], [-0.4471, 0.1323, 0.1168, -0.0013, 0.1854],
      [-0.1244, 0.0857, 0.0964, 0.5813, -0.0573], [0.0765, -0.0103, -0.0279, 0.7101, 0.0806],
      [0.0823, -0.0783, 0.5410, 0.1877, 0.0650], [-0.0229, -0.0823, 0.6130, -0.0732, -0.0987],
      [-0.0361, -0.0500, -0.0650, 0.0830, 0.7826], [0.0890, 0.1484, 0.1428, -0.2814, 0.4889],
      [-0.0505, -0.2904, 0.3293, -0.1481, 0.1926], [-0.0481, 0.5673, -0.1617, 0.0196, -0.1591],
      [-0.0478, 0.5139, 0.0790, 0.0060, 0.1412], [0.1894, 0.4877, -0.0890, 0.0874, 0.0350],
      [0.4925, 0.0338, 0.2659, 0.0238, 0.0815], [0.5352, 0.1248, 0.0509, 0.0080, -0.0158]]
# Table 9 (page 34): rotated variances and cumulative proportion.
T9_VAR = [1.70211, 1.66715, 1.62262, 1.44189, 1.13361]
T9_CUM = 0.5405


def printed_checks(me_fn=P.marginal_effects):
    res = []
    b = {f: pd.Series({k: v[i] for k, v in T8.items()}) for i, f in enumerate(FACT)}
    for i, f in enumerate(FACT):
        me = me_fn(b[f])
        for ai, tab, name in (("AI.decisions", T5, "Table 5"), ("AI.orders", T6, "Table 6")):
            for g in ("High", "Middling", "Low"):
                ours = float(me[(me.ai == ai) & (me.group == g)].me.iloc[0]); pr = tab[g][i]
                ok = abs(ours - pr) <= 0.001 + 1e-9
                res.append((f"T1 {name} {g} {f}", ok, f"ours from Table 8 {ours:.3f} vs printed {pr:.3f}"))
    L = np.array(T3)
    norms = (L ** 2).sum(0); offd = np.abs(L.T @ L - np.diag(np.diag(L.T @ L))).max()
    res.append(("T2 Table 3 columns unit length", bool(np.all(np.abs(norms - 1) < 0.01)), "sums of squares " + ", ".join(f"{x:.4f}" for x in norms)))
    res.append(("T2 Table 3 columns orthogonal", bool(offd < 0.01), f"largest cross product {offd:.4f}"))
    _, Tm = P.varimax(L * np.sqrt(np.array(T9_VAR)), kaiser=False)
    dist = float(np.abs(Tm - np.eye(5)).max())
    res.append(("T2b Table 3 x sqrt(Table 9) is a varimax optimum", dist < 0.03, f"rotation from it differs from identity by {dist:.4f}"))
    prop = np.array(T9_VAR) / 14
    res.append(("T3 Table 9 proportion = variance/14", abs(prop.sum() - T9_CUM) < 0.0001, f"sum {prop.sum():.4f} vs printed {T9_CUM}"))
    return res


def independent_sample(raw):
    """Written apart from pipeline.recode: the analysis sample and binary items straight from the raw codes."""
    it = raw[[c for c, _ in S.ITEMS]].apply(pd.to_numeric, errors="coerce")
    ok = it.isin([1, 2, 3, 4, 5]).all(1)
    for c in (S.AI_DECISIONS, S.AI_ORDERS):
        ok &= pd.to_numeric(raw[c], errors="coerce").isin([1, 2, 3, 4, 5, 6])
    # first digit of the four-digit ISCO-08 code by arithmetic, so that a code stored without its leading zero is digit 0
    dig = (pd.to_numeric(raw[S.ISCO], errors="coerce") // 1000).astype("Int64").astype(str)
    ok &= dig.isin(list("12345789"))
    ok &= pd.to_numeric(raw[S.EDUC], errors="coerce").between(0, 8)
    ok &= pd.to_numeric(raw[S.AGE], errors="coerce") >= 18
    ok &= pd.to_numeric(raw[S.INDUSTRY], errors="coerce").between(1, 10)
    ok &= pd.to_numeric(raw[S.WEIGHT], errors="coerce").notna()
    grp = dig[ok].map(lambda x: "High" if x in "123" else ("Middling" if x in "478" else "Low"))
    yes = (it[ok] <= 2).astype(float)
    w = pd.to_numeric(raw.loc[ok, S.WEIGHT])
    shares = (yes.mul(w, axis=0).sum() / w.sum())
    shares.index = [n for _, n in S.ITEMS]
    # regressors written apart from pipeline.design, with the frozen codes: daily = codes 1 or 2; education by ISCED level
    # 0-2 / 3-5 / 6-8; age 18-39 / 40-59 / 60+; industry 10 groups with 6 and 7 merged, 1 the reference
    reg = pd.DataFrame(index=raw.index[ok])
    for c, n in ((S.AI_DECISIONS, "AI.decisions"), (S.AI_ORDERS, "AI.orders")):
        reg[n] = (pd.to_numeric(raw.loc[ok, c]) <= 2).astype(float)
    e = pd.to_numeric(raw.loc[ok, S.EDUC])
    reg["educ_mid"] = e.between(3, 5).astype(float); reg["educ_high"] = (e >= 6).astype(float)
    a = pd.to_numeric(raw.loc[ok, S.AGE])
    reg["age_mid"] = a.between(40, 59).astype(float); reg["age_high"] = (a >= 60).astype(float)
    ind = pd.to_numeric(raw.loc[ok, S.INDUSTRY]).replace({7: 6})
    for v in (2, 3, 4, 5, 6, 8, 9, 10):
        reg[f"ind{v}"] = (ind == v).astype(float)
    rshares = reg.mul(w, axis=0).sum() / w.sum()
    return ok, grp, shares, w, rshares


def data_checks(raw, r, truth=None):
    res = []
    ok, grp, shares, w, rshares = independent_sample(raw)
    res.append(("T4 regression N", int(ok.sum()) == r["n_reg"], f"ours {r['n_reg']} vs independent {int(ok.sum())}"))
    gc = r["reg_sample"].occ.value_counts(); gi = grp.value_counts()
    res.append(("T4 occupation group counts", all(int(gc.get(g, 0)) == int(gi.get(g, 0)) for g in ("High", "Middling", "Low")),
                f"ours {dict(gc)} vs independent {dict(gi)}"))
    d = r["reg_sample"]; items = [n for _, n in S.ITEMS]
    ws = d[items].mul(d.w, axis=0).sum() / d.w.sum()
    dmax = float((ws - shares).abs().max())
    res.append(("T4 weighted item shares", dmax < 1e-9, f"largest gap {dmax:.2e}"))
    X = r["X"]; cols = [c for c in X.columns if c.startswith(("AI.decisions", "AI.orders", "Educ.", "Age.", "Ind.")) and "*" not in c]
    ours = X[cols].mul(d.w.values, axis=0).sum() / d.w.sum()
    # same order: AI.decisions, AI.orders, two education, two age, eight industry columns
    ok_r = len(ours) == len(rshares) and np.allclose(ours.values, rshares.values, rtol=0, atol=1e-12)
    res.append(("T4 weighted shares of AI use and controls", bool(ok_r),
                f"AI.decisions ours {ours[cols[0]]:.4f} vs independent {rshares['AI.decisions']:.4f}; {len(ours)} vs {len(rshares)} columns"))
    try:
        import statsmodels.api as sm
        F, X = r["scores"], r["X"]
        if len(w) != len(X):
            raise ValueError("independent sample and regression sample differ in size")
        worst_b = worst_se = 0.0
        for f in FACT:
            m = sm.WLS(F[f].values, X.values, weights=w.values).fit(cov_type="HC1")
            b8 = r["table8"][f]
            worst_b = max(worst_b, float(np.abs(m.params - b8["coef"].values).max()))
            worst_se = max(worst_se, float(np.abs(m.bse - b8["se"].values).max()))
        res.append(("T5 weighted OLS and HC1 SE vs statsmodels", worst_b < 1e-8 and worst_se < 1e-8,
                    f"largest gap coef {worst_b:.1e}, SE {worst_se:.1e}"))
    except ValueError as err:
        res.append(("T5 weighted OLS and HC1 SE vs statsmodels", False, str(err)))
    except ImportError:
        res.append(("T5 weighted OLS and HC1 SE vs statsmodels", False, "statsmodels not installed"))
    L = r["loadings"].values
    res.append(("T6 our Table 3 columns unit length", bool(np.abs((L ** 2).sum(0) - 1).max() < 1e-8),
                f"largest gap {np.abs((L ** 2).sum(0) - 1).max():.1e}"))
    A = r["scaled_loadings"]
    ev = np.sort(np.linalg.eigvalsh(A.T @ A))[::-1]
    res.append(("T6 rotated loadings keep the first five eigenvalues", bool(np.abs(ev - r["evals"][:5]).max() < 1e-8),
                f"largest gap {np.abs(ev - r['evals'][:5]).max():.1e}"))
    res.append(("T6 rotated variances sum to first five eigenvalues", abs(r["rot_var"].sum() - r["evals"][:5].sum()) < 1e-8,
                f"{r['rot_var'].sum():.6f} vs {r['evals'][:5].sum():.6f}"))
    if truth:
        me = r["me"]
        for kind, ai in (("decisions", "AI.decisions"), ("orders", "AI.orders")):
            for g, effs in truth["planted"][kind].items():
                for f, v in effs.items():
                    if abs(v) >= 0.7:
                        m = me[(me.ai == ai) & (me.group == g) & (me.factor == f)].iloc[0]
                        res.append((f"T7 planted {ai} {g} {f}", bool(np.sign(m.me) == np.sign(v)),
                                    f"planted {v:+.1f} (latent units), ours {m.me:+.3f} (SE {m.se:.3f})"))
    return res


def write(res, path):
    with open(path, "w") as fh:
        for name, ok, det in res:
            fh.write(f"{'PASS' if ok else 'FAIL'}\t{name}\t{det}\n")
        fh.write(f"\n{sum(o for _, o, _ in res)} passed, {sum(not o for _, o, _ in res)} failed\n")


if __name__ == "__main__":
    f, out = sys.argv[1], sys.argv[2]
    raw = pd.read_csv(f, dtype={S.ISCO: str})
    r = P.run(raw, S)
    tp = os.path.join(os.path.dirname(f), "fake_truth.json")
    truth = json.load(open(tp)) if os.path.exists(tp) else None
    res = printed_checks() + data_checks(raw, r, truth)
    write(res, os.path.join(out, "checks.txt"))
    print(open(os.path.join(out, "checks.txt")).read())
    # The one cell of Table 5 that differs from Table 8 is expected (frozen note); every other check must pass.
    # T2 orthogonality: a frozen expectation that failed on printed values (log/frozen.txt, addendum).
    EXPECTED_FAIL = {"T1 Table 5 High HPWP1", "T2 Table 3 columns orthogonal"}
    bad = [n for n, o, _ in res if not o and n not in EXPECTED_FAIL]
    sys.exit(1 if bad else 0)
