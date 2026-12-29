"""One command: python3 code/run_all.py <inputs folder> [out folder]

Reads <inputs>/task_fake.csv (or task.csv, a file mapped to code/settings.py), runs the chain to Tables 5 and 6, writes the
outputs, then runs the checks in test/ (out/checks.txt) and the planted errors (out/planted.txt).
"""
import os, subprocess, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import settings as S
import pipeline as P


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python3 code/run_all.py <inputs folder> [out folder]")
    inp = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(HERE), "out")
    f = next((os.path.join(inp, n) for n in ("task.csv", "task_fake.csv") if os.path.exists(os.path.join(inp, n))), None)
    if f is None:
        raise SystemExit(f"STOP: no survey file (task.csv or task_fake.csv) in {inp}. Run code/make_fake.py <inputs> first.")
    os.makedirs(out, exist_ok=True)
    raw = pd.read_csv(f, dtype={S.ISCO: str})
    r = P.run(raw, S)
    r["loadings"].round(4).to_csv(os.path.join(out, "table3_loadings.csv"))
    pd.DataFrame({"variance": r["rot_var"], "proportion": r["rot_var"] / len(S.ITEMS),
                  "cumulative": (r["rot_var"] / len(S.ITEMS)).cumsum()}).round(5).to_csv(os.path.join(out, "table9_variances.csv"))
    r["table8"].round(4).to_csv(os.path.join(out, "table8_interactions.csv"))
    r["me"].round(4).to_csv(os.path.join(out, "tables5_6_marginal_effects.csv"), index=False)
    with open(os.path.join(out, "summary.txt"), "w") as fh:
        fh.write(f"input: {os.path.basename(f)}\nrespondents: {len(raw)}\nPCA sample: {r['n_pca']}\nregression sample: {r['n_reg']}\n")
        fh.write("occupation groups in regression sample: " + r["reg_sample"].occ.value_counts().to_dict().__repr__() + "\n")
        fh.write("R-squared: " + r["r2"].round(3).to_dict().__repr__() + "\n\n")
        for ai, t in (("AI.decisions", "Table 5"), ("AI.orders", "Table 6")):
            m = r["me"][r["me"].ai == ai]
            fh.write(f"{t} layout ({ai}), marginal effect (robust SE):\n")
            for g in ("High", "Middling", "Low"):
                mm = m[m.group == g].set_index("factor")
                fh.write(f"  {g:9s}" + "".join(f"{f}: {mm.loc[f,'me']:.3f} ({mm.loc[f,'se']:.3f})  " for f in S.FACTOR_ORDER) + "\n")
    print(open(os.path.join(out, "summary.txt")).read())
    test = os.path.join(os.path.dirname(HERE), "test", "test_all.py")
    rc = subprocess.call([sys.executable, test, f, out])
    rc2 = subprocess.call([sys.executable, os.path.join(os.path.dirname(test), "planted.py"), f, out])
    sys.exit(rc or rc2)


if __name__ == "__main__":
    main()
