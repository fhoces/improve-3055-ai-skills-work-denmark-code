"""Write a MADE-UP file shaped like the TASK survey 2019 (one row per respondent), and the effects planted in it.

Nothing here is a result of the paper. Group shares are round numbers near Table 1 (shape only). The planted effects are our own
round numbers. Usage: python3 code/make_fake.py <out folder> [n_respondents] [seed]
"""
import json, os, sys
import numpy as np
import pandas as pd

LATENTS = ["Monotony", "Constraints", "HPWP1", "Autonomy", "HPWP2"]
# item -> (latent, loading sign, rough base rate of Always/Often)
ITEM_MODEL = {
    "q01": ("HPWP2", 1, 0.80), "q02": ("HPWP2", 1, 0.85), "q03": ("Monotony", 1, 0.25), "q04": ("Monotony", -1, 0.65),
    "q05": ("Monotony", -1, 0.60), "q06": ("Monotony", 1, 0.35), "q07": ("HPWP1", 1, 0.55), "q08": ("Autonomy", 1, 0.55),
    "q09": ("Autonomy", 1, 0.55), "q10": ("HPWP1", 1, 0.60), "q11": ("HPWP1", 1, 0.55), "q12": ("Constraints", 1, 0.40),
    "q13": ("Constraints", 1, 0.15), "q14": ("Constraints", 1, 0.15),
}
# Planted effects of daily AI use on the latent traits, by group (our own round numbers, in latent SD units).
PLANTED = {
    "decisions": {"High": {"Monotony": -0.5, "Constraints": 0.5, "HPWP1": 0.5, "Autonomy": 0.0, "HPWP2": 0.5},
                  "Middling": {"Monotony": 0.0, "Constraints": 0.0, "HPWP1": 1.0, "Autonomy": 0.0, "HPWP2": 0.0},
                  "Low": {"Monotony": 0.0, "Constraints": 0.0, "HPWP1": 0.0, "Autonomy": 0.0, "HPWP2": 0.0}},
    "orders": {"High": {"Monotony": 0.0, "Constraints": 1.0, "HPWP1": 0.0, "Autonomy": -0.7, "HPWP2": 0.0},
               "Middling": {"Monotony": 0.7, "Constraints": 1.0, "HPWP1": 0.0, "Autonomy": 0.0, "HPWP2": 0.0},
               "Low": {"Monotony": 0.0, "Constraints": 1.0, "HPWP1": 0.0, "Autonomy": 0.0, "HPWP2": 0.0}},
}
GROUP_OF_DIGIT = {1: "High", 2: "High", 3: "High", 4: "Middling", 7: "Middling", 8: "Middling", 5: "Low", 9: "Low",
                  0: "Middling", 6: "Middling"}


def make(n=1250, seed=20190401):
    rng = np.random.default_rng(seed)
    digits = np.array([1, 2, 3, 4, 5, 7, 8, 9, 6, 0])
    shares = np.array([6, 34, 17, 11, 11, 7, 7, 7, 0.6, 0.2]); shares = shares / shares.sum()
    d = rng.choice(digits, size=n, p=shares)
    grp = np.array([GROUP_OF_DIGIT[x] for x in d])
    isco = d * 1000 + rng.integers(100, 999, size=n)
    age = rng.integers(18, 67, size=n)
    # education ISCED level, higher for High group
    base = np.where(grp == "High", 6, np.where(grp == "Middling", 4, 3))
    educ = np.clip(base + rng.integers(-3, 3, size=n), 1, 8).astype(float)
    industry = rng.choice(np.arange(1, 11), size=n, p=np.array([2, 16, 8, 22, 7, 4, 2, 14, 18, 7]) / 100)
    weight = np.round(rng.lognormal(mean=np.log(1700), sigma=0.45, size=n) * np.where(industry == 4, 1.3, 1.0), 2)
    p_dec = np.where(grp == "Middling", 0.17, np.where(grp == "High", 0.13, 0.08))
    p_ord = np.where(grp == "Middling", 0.12, np.where(grp == "High", 0.05, 0.09))
    dec = rng.random(n) < p_dec
    orde = rng.random(n) < p_ord
    # latent traits
    L = {k: rng.normal(size=n) for k in LATENTS}
    L["Monotony"] += np.where(grp == "Middling", 0.6, np.where(grp == "Low", 0.4, 0)) - 0.3 * (age >= 40) - 0.15 * (educ >= 6)
    L["Constraints"] += -0.3 * (age >= 40) - 0.2 * (grp == "Low")
    L["HPWP1"] += -0.3 * (grp != "High") - 0.2 * (age >= 60)
    L["Autonomy"] += -0.2 * (grp != "High") + 0.1 * (industry == 2)
    L["HPWP2"] += 0.2 * (age >= 60) - 0.2 * (industry == 6)
    for kind, use in (("decisions", dec), ("orders", orde)):
        for g in ("High", "Middling", "Low"):
            for k in LATENTS:
                L[k] += PLANTED[kind][g][k] * (use & (grp == g))
    df = pd.DataFrame({"resp_id": np.arange(100001, 100001 + n), "pstrat_weight": weight, "isco08": isco.astype(str),
                       "educ_isced": educ, "age_years": age, "db07_10": industry})
    for q, (lat, sgn, rate) in ITEM_MODEL.items():
        star = 0.9 * sgn * L[lat] + rng.normal(size=n)
        cut = np.quantile(star, 1 - rate)
        yes = star > cut
        often = star > np.quantile(star, 1 - rate / 2)
        code = np.where(yes, np.where(often, 1, 2), rng.choice([3, 4, 5], size=n, p=[0.5, 0.3, 0.2])).astype(float)
        r = rng.random(n)
        code[r < 0.003] = np.nan          # blank
        code[(r >= 0.003) & (r < 0.006)] = 8  # don't know
        df[q] = code
    def freq(use):
        c = np.where(use, rng.choice([1, 2], size=n, p=[0.4, 0.6]), rng.choice([3, 4, 5, 6], size=n, p=[0.25, 0.15, 0.2, 0.4]))
        c = c.astype(float); r = rng.random(n); c[r < 0.01] = 8; c[(r >= 0.01) & (r < 0.013)] = np.nan
        return c
    df["ai_decisions_freq"] = freq(dec)
    df["ai_orders_freq"] = freq(orde)
    df.loc[rng.random(n) < 0.01, "educ_isced"] = np.nan
    return df


if __name__ == "__main__":
    out = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 1250
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 20190401
    os.makedirs(out, exist_ok=True)
    df = make(n, seed)
    df.to_csv(os.path.join(out, "task_fake.csv"), index=False, na_rep="")
    json.dump({"note": "made-up effects planted by code/make_fake.py; not results of the paper", "planted": PLANTED,
               "n": n, "seed": seed}, open(os.path.join(out, "fake_truth.json"), "w"), indent=1)
    print(f"wrote {len(df)} made-up respondents to {out}")
