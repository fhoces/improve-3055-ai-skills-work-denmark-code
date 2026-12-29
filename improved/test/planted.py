"""Planted errors: each must make at least one check of test_all.py fail. python3 test/planted.py <survey csv> <out folder>"""
import copy, functools, json, os, sys, types
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "code")]
import settings as S
import pipeline as P
import test_all as T

EXPECTED_FAIL = {"T1 Table 5 High HPWP1", "T2 Table 3 columns orthogonal"}


def settings_with(**kw):
    s = types.SimpleNamespace(**{k: copy.deepcopy(getattr(S, k)) for k in dir(S) if k.isupper()})
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def failures(raw, s, me_fn=P.marginal_effects, truth=None):
    r = P.run(raw, s)
    res = T.printed_checks(me_fn) + T.data_checks(raw, r, truth)
    return [n for n, o, _ in res if not o and n not in EXPECTED_FAIL]


if __name__ == "__main__":
    f, out = sys.argv[1], sys.argv[2]
    raw = pd.read_csv(f, dtype={S.ISCO: str})
    occ_bad = dict(S.OCC_GROUP); occ_bad[5] = "Middling"
    educ_bad = dict(S.EDUC_MAP); educ_bad[5] = "tertiary_long"
    cases = [
        ("(a) wrong filter: 'Sometimes' coded as yes", settings_with(ITEM_YES_CODES=(1, 2, 3)), P.marginal_effects),
        ("(b) wrong weight: unweighted regressions", settings_with(REG_WEIGHTED=False), P.marginal_effects),
        ("(c) wrong grouping: ISCO digit 5 in Middling", settings_with(OCC_GROUP=occ_bad), P.marginal_effects),
        ("(d) wrong aggregation: Low built with the Middling interaction", settings_with(),
         functools.partial(P.marginal_effects, low_term="middling")),
        # added by the second check (29 December 2026)
        ("(e) wrong filter: AI used weekly counted as daily", settings_with(AI_DAILY_CODES=(1, 2, 3)), P.marginal_effects),
        ("(f) wrong merge: ISCED 5 (short tertiary) put in >2 years tertiary", settings_with(EDUC_MAP=educ_bad), P.marginal_effects),
        ("(g) wrong occupation digit: leading zero of the code not restored", settings_with(ISCO_DIGITS=1), P.marginal_effects),
    ]
    lines, allcaught = [], True
    base = failures(raw, settings_with())
    lines.append(f"no planted error: {len(base)} unexpected failures {base}")
    allcaught &= not base
    for name, s, me in cases:
        fl = failures(raw, s, me)
        caught = bool(fl)
        allcaught &= caught
        lines.append(f"{'CAUGHT' if caught else 'MISSED'}\t{name}\tfailing: {', '.join(fl[:4])}{' ...' if len(fl) > 4 else ''}")
    open(os.path.join(out, "planted.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(0 if allcaught else 1)
