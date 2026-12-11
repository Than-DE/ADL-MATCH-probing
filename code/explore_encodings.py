"""POST HOC exploration of what the saved encodings contain -> ../results/explore/encodings.{json,md}.

Nothing here was planned; nothing is retrained or re-embedded. Reads results/features.npz,
results/emb/*.npz, results/probes.json, results/posture.json; recomputes the (post hoc) mean-posture
features from data/all.npz exactly as posture.py does (they are not saved anywhere) and caches
them in results/explore/posture_features.npz. Read-only on the MATCH repo (levels.csv, first line
of one raw take per session for the capture date).

    python explore_encodings.py            # all sections
    python explore_encodings.py q2 q5 md   # some sections (harness q1 q2 q3 q4 extra q5 md)
"""
import os
for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "3")
import csv, datetime, json, sys

import numpy as np

from probe import RES, LOPORidge, across, centre_by, fold_of, load_emb, partial_out, prepare, signflip_p, within_r, zscore_by
from features import BIN, strata

OUT = os.path.join(RES, "explore")
JS, MD = os.path.join(OUT, "encodings.json"), os.path.join(OUT, "encodings.md")
MATCH = os.environ["MATCH_DIR"]        # the MATCH repo (not public, see README)
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- setup (same as probe.main)
Fz = np.load(os.path.join(RES, "features.npz"))
nw = Fz["valid"].shape[1]
rep = lambda a: np.repeat(a, nw)
pid, ses, trial, take = rep(Fz["pid"]), rep(Fz["session"]), rep(Fz["trial"]), rep(np.arange(len(Fz["pid"])))
valid, prog, bounce = Fz["valid"].ravel(), Fz["progress"].ravel(), Fz["bounce"].ravel()
flat = lambda a: a.reshape(len(pid), -1).astype(float)
NF = fold_of(pid.max())
FOLDS = range(1, NF + 1)
ps = pid * 10 + ses
sc = flat(Fz["score"])[:, 0]
perf = np.stack([prog, sc], 1)
mid = (trial >= 5) & (trial <= 16)
two = np.isin(pid, np.unique(pid[ses == 2]))
PIDS = [int(p) for p in np.unique(pid)]
# analysis -> (target, rows, zgroup, strata, covariates), exactly the arguments probe.main passes
AN = dict(S=(np.where(ses == 2, 1., -1.), valid & two & mid, pid, strata(pid, 0, prog, bounce), perf),
          A=(trial.astype(float), valid & (ses == 1), ps, strata(pid, ses, prog, bounce), perf),
          D=(prog, valid, ps, take, None))
CONTROL = np.stack([sc, prog, bounce.astype(float), sc ** 2, prog ** 2, sc * prog], 1)


def posture_features():
    path = os.path.join(OUT, "posture_features.npz")
    if os.path.exists(path):
        return np.load(path)["F"].astype(float)
    import torch
    from mamp import DATA, WIN, body_frame
    X = np.load(DATA)["X"]
    F = np.concatenate([body_frame(torch.tensor(w)).mean(1).reshape(nw, 81).numpy()
                        for w in X[:, :nw * WIN].reshape(len(X), nw, WIN, 27, 3)])
    np.savez_compressed(path, F=F.astype(np.float32))
    return np.load(path)["F"].astype(float)


fd = lambda X: {f: X for f in FOLDS}                                # one array -> "per fold" dict
cat = lambda *Fs: {f: np.hstack([F[f] for F in Fs]) for f in FOLDS}
BASE = {"performance": fd(CONTROL), "speed": fd(flat(Fz["speed"])), "pca": {f: flat(Fz[f"pca_{f}"]) for f in FOLDS}}


def load_seed(seed):
    """{kind: {layer: {fold: (N,128) float32}}} for one seed, read once."""
    E = load_emb(seed)
    out = {}
    for kind in ("rand", "ssl"):
        A = {f: E[f][kind].reshape(len(pid), 5, 128) for f in E}
        out[kind] = {l: {f: A[f][:, l].astype(np.float32) for f in A} for l in range(5)}
    return out


def run(Zf, a, st=None, rows=None):
    """LOPO ridge on prepared features Zf {fold: (n,p)} or {participant: (n,p)} (by='pid').
    Returns ({participant: r}, predictions (n,), centred target (n,))."""
    y, rows0, _, st0, _ = AN[a]
    rows, st = rows0 if rows is None else rows, st0 if st is None else st
    g, s = pid[rows], st[rows]
    yc = centre_by(y[rows, None].astype(float), s)[:, 0]
    Z = Zf if set(Zf) == set(np.unique(g)) and len(Zf) > NF else {p: Zf[fold_of(p)] for p in np.unique(g)}
    pred = LOPORidge(Z, g).predict(yc)
    full = np.zeros(len(yc))
    for p in pred:
        full[g == p] = pred[p]
    return {int(p): within_r(pred[p], yc[g == p], s[g == p]) for p in pred}, full, yc


def prep(F, a, cov="default", st=None, rows=None):
    """probe.prepare per fold with the analysis' own arguments (cov/st/rows can be overridden)."""
    _, rows0, zg, st0, cov0 = AN[a]
    rows, st = rows0 if rows is None else rows, st0 if st is None else st
    cov = cov0 if isinstance(cov, str) else cov
    cache = {}
    for X in F.values():
        if id(X) not in cache:
            cache[id(X)] = prepare(X, rows, zg, st, cov)
    return {f: cache[id(X)] for f, X in F.items()}


def probe(F, a, **kw):
    return run(prep(F, a, **kw), a, st=kw.get("st"), rows=kw.get("rows"))


def summ(r):
    v = np.array([r[p] for p in sorted(r)])
    return dict(mean=float(v.mean()), p=signflip_p(v), pos=f"{(v > 0).sum()}/{len(v)}", r={int(p): float(r[p]) for p in sorted(r)})


def seedmean(rs):
    return {p: float(np.mean([r[p] for r in rs])) for p in rs[0]}


def diff(r1, r2):
    d = {p: r1[p] - r2[p] for p in r1}
    s = summ(d)
    s["p_two_sided"] = float(min(1, 2 * min(s["p"], signflip_p([-x for x in d.values()]))))
    del s["r"]
    return s


def save(key, val):
    J = json.load(open(JS)) if os.path.exists(JS) else {}
    J[key] = val
    json.dump(J, open(JS, "w"), indent=1)


f3 = lambda x: "nan" if x != x else (f"{x:+.3f}" if x < 0 else f"{x:.3f}").replace("0.", ".", 1)


# ---------------------------------------------------------------- harness check
def harness():
    R = json.load(open(os.path.join(RES, "probes.json")))
    out = {}
    for k in ("performance", "pca"):
        for a in "SAD":
            r = probe(BASE[k], a)[0]
            y, rows, zg, st, cov = AN[a]
            ref = across(BASE[k][1] if k != "pca" else BASE[k], y, rows, pid, zg, st, cov)
            assert all(abs(r[p] - ref[p]) < 1e-9 for p in r)                       # my wrapper == probe.across
            assert all(abs(r[p] - R["main"][k][a][str(p)]) < 1e-6 for p in r), (k, a)   # == saved
            out[f"{k} {a}"] = float(np.mean(list(r.values())))
    E = load_seed(0)
    for kind in ("rand", "ssl"):
        r = probe(E[kind][4], "S")[0]
        assert all(abs(r[p] - R["main"][kind][0]["S"][str(p)]) < 1e-4 for p in r), kind
        out[f"{kind} L4 seed0 S"] = float(np.mean(list(r.values())))
    P = json.load(open(os.path.join(RES, "posture.json")))
    for a in "SAD":
        r = probe(fd(posture_features()), a)[0]
        dev = max(abs(r[p] - P[a][str(p)]) for p in r)
        assert dev < 1e-3, (a, dev)
        out[f"posture {a}"] = float(np.mean(list(r.values())))
    print("harness reproduces probes.json / posture.json:", {k: round(v, 3) for k, v in out.items()})
    save("harness", out)


# ---------------------------------------------------------------- Q1 shared vs unique
def q1():
    post = fd(posture_features())
    pp = cat(BASE["pca"], post)
    res = {a: {} for a in "SAD"}
    preds = {a: {} for a in "SA"}
    for a in "SA":
        for k, F in (("speed", BASE["speed"]), ("pca", BASE["pca"]), ("posture", post), ("pca+posture", pp),
                     ("pca+posture+speed", cat(pp, BASE["speed"]))):
            r, pr, yc = probe(F, a)
            res[a][k], preds[a][k], preds[a]["target"] = r, [pr], yc
    sp = cat(BASE["pca"], BASE["speed"])
    for k, F in (("pca", BASE["pca"]), ("pca+speed", sp), ("pca+speed+posture", cat(sp, post))):
        res["D"][k] = probe(F, "D")[0]
    per_seed = {a: {} for a in "SAD"}
    for seed in range(3):
        E = load_seed(seed)
        R4, S4 = E["rand"][4], E["ssl"][4]
        for a in "SA":
            _, rows, zg, st, _ = AN[a]
            g = pid[rows]
            Zb = prep(pp, a)
            sets = {"rand": R4, "ssl": S4, "rand+ssl": cat(R4, S4), "pca+posture+rand": cat(pp, R4), "pca+posture+ssl": cat(pp, S4),
                    "pca+posture+speed+ssl": cat(pp, BASE["speed"], S4), "ssl L0": E["ssl"][0], "pca+posture+ssl L0": cat(pp, E["ssl"][0])}
            for k, F in sets.items():
                r, pr, _ = probe(F, a)
                per_seed[a].setdefault(k, []).append(r)
                if k in ("rand", "ssl"):
                    preds[a].setdefault(k, []).append(pr)
            for kind, F in (("rand", R4), ("ssl", S4)):
                Ze = prep(F, a)
                # (i) map simple -> encoder fit by OLS on the probe's training participants only
                Zp = {}
                for p in np.unique(g):
                    f, tr = fold_of(p), g != p
                    Zp[p] = Ze[f] - Zb[f] @ np.linalg.lstsq(Zb[f][tr], Ze[f][tr], rcond=None)[0]
                per_seed[a].setdefault(f"{kind} | pca+posture (fit on training participants)", []).append(run(Zp, a)[0])
                # (ii) like probe.partial_out: OLS within each participant (zgroup), incl. the held-out one
                Zw = {f: partial_out(Ze[f], Zb[f], zg[rows]) for f in FOLDS}
                per_seed[a].setdefault(f"{kind} | pca+posture (within participant)", []).append(run(Zw, a)[0])
                # reverse: simple features after removing what the encoder explains (within participant)
                Zr = {f: partial_out(Zb[f], Ze[f], zg[rows]) for f in FOLDS}
                per_seed[a].setdefault(f"pca+posture | {kind} (within participant)", []).append(run(Zr, a)[0])
        for k, F in (("rand", R4), ("ssl", S4), ("pca+speed+rand", cat(sp, R4)), ("pca+speed+ssl", cat(sp, S4))):
            per_seed["D"].setdefault(k, []).append(probe(F, "D")[0])
        del E
        print("q1 seed", seed, "done", flush=True)
    for a in "SAD":
        res[a].update({k: seedmean(v) for k, v in per_seed[a].items()})
    out = {a: {k: summ(r) for k, r in res[a].items()} for a in "SAD"}
    D = lambda a, k1, k2: diff(res[a][k1], res[a][k2])
    out["paired"] = {f"{a}: {k1} - {k2}": D(a, k1, k2) for a in "SA" for k1, k2 in (
        ("pca+posture", "pca"), ("pca+posture", "posture"), ("pca+posture+ssl", "pca+posture"), ("pca+posture+rand", "pca+posture"),
        ("pca+posture+ssl", "pca+posture+rand"), ("pca+posture+ssl", "ssl"), ("rand+ssl", "ssl"), ("rand+ssl", "rand"),
        ("pca+posture+ssl L0", "pca+posture"),
        ("ssl | pca+posture (fit on training participants)", "rand | pca+posture (fit on training participants)"),
        ("ssl | pca+posture (within participant)", "rand | pca+posture (within participant)"))}
    out["paired"].update({f"D: {k1} - {k2}": D("D", k1, k2) for k1, k2 in (
        ("pca+speed", "pca"), ("pca+speed+ssl", "pca+speed"), ("pca+speed+rand", "pca+speed"), ("pca+speed+ssl", "pca+speed+rand"),
        ("pca+speed+posture", "pca+speed"))})
    # correlation of held-out predictions between feature sets (per participant, within stratum)
    names = ["speed", "pca", "posture", "pca+posture", "rand", "ssl"]
    out["pred_corr"] = {}
    for a in "SA":
        _, rows, _, st, _ = AN[a]
        g, s = pid[rows], st[rows]
        C = np.full((len(names), len(names)), np.nan)
        for i, k1 in enumerate(names):
            for j, k2 in enumerate(names):
                pairs = [(x, y) for xi, x in enumerate(preds[a][k1]) for yi, y in enumerate(preds[a][k2])
                         if not (k1 == k2 and xi >= yi) and (len(preds[a][k1]) == 1 or len(preds[a][k2]) == 1 or xi == yi or k1 == k2)]
                if pairs:                                     # same seed across kinds; different seeds within a kind
                    C[i, j] = np.mean([within_r(x[g == p], y[g == p], s[g == p]) for x, y in pairs for p in np.unique(g)])
        out["pred_corr"][a] = dict(names=names, mean_r=C.tolist(),
                                   note="mean over held-out participants of r between the two probes' predictions; "
                                        "diagonal of rand/ssl = between seeds; NaN = single deterministic feature set")
    # are the per-participant r values of different rows on S/A correlated (is heterogeneity shared)?
    out["r_corr_across_participants"] = {a: {f"{k1} ~ {k2}": float(np.corrcoef([res[a][k1][p] for p in PIDS], [res[a][k2][p] for p in PIDS])[0, 1])
                                             for i, k1 in enumerate(names) for k2 in names[i + 1:]} for a in "SA"}
    save("q1", out)


# ---------------------------------------------------------------- Q2 layer profile
def q2():
    R = json.load(open(os.path.join(RES, "probes.json")))
    out = {}
    for a in "SAD":
        out[a] = []
        for l in range(5):
            s_, r_ = (seedmean([{int(p): v for p, v in x[a].items()} for x in R["layers"][f"{k} L{l}"]]) for k in ("ssl", "rand"))
            d = diff(s_, r_)
            out[a].append(dict(layer=l, ssl=float(np.mean(list(s_.values()))), rand=float(np.mean(list(r_.values()))),
                               ssl_p=signflip_p(list(s_.values())), rand_p=signflip_p(list(r_.values())), **{f"diff_{k}": v for k, v in d.items()}))
        for k in ("ssl", "rand"):                             # layer 4 minus layer 0, paired
            l4, l0 = (seedmean([{int(p): v for p, v in x[a].items()} for x in R["layers"][f"{k} L{l}"]]) for l in (4, 0))
            out[f"{a} {k} L4-L0"] = diff(l4, l0)
    save("q2", out)


# ---------------------------------------------------------------- Q3 linear CKA
def cka(X, Y):
    X, Y = X - X.mean(0), Y - Y.mean(0)
    return float(np.linalg.norm(X.T @ Y) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))


def q3():
    post = posture_features()
    held = {}                                                  # seed -> kind -> (N,5,128): each window from its own fold's model
    fold = np.array([fold_of(p) for p in pid])
    for seed in range(3):
        E = load_emb(seed)
        held[seed] = {}
        for kind in ("rand", "ssl"):
            H = np.zeros((len(pid), 5, 128), np.float32)
            for f in E:
                H[fold == f] = E[f][kind].reshape(len(pid), 5, 128)[fold == f]
            held[seed][kind] = H
    out = {}
    for space in ("raw", "within participant-session (z-scored)"):
        tf = (lambda X, m: X[m].astype(float)) if space == "raw" else (lambda X, m: zscore_by(X[m].astype(float), ps[m]))
        acc = {}
        add = lambda k, v: acc.setdefault(k, []).append(v)
        for f in FOLDS:
            m = valid & (fold == f)
            simple = {"posture": tf(post, m), "pca": tf(BASE["pca"][f], m), "speed": tf(BASE["speed"][f], m)}
            T = {(s, k, l): tf(held[s][k][:, l], m) for s in range(3) for k in ("rand", "ssl") for l in range(5)}
            for l in range(5):
                for s in range(3):
                    add(f"ssl~rand same layer|{l}", cka(T[s, "ssl", l], T[s, "rand", l]))
                    for k in ("rand", "ssl"):
                        add(f"{k}~{k} L0|{l}", cka(T[s, k, l], T[s, k, 0]))
                        add(f"{k}~{k} other seed|{l}", cka(T[s, k, l], T[(s + 1) % 3, k, l]))
                        for n, B in simple.items():
                            add(f"{k}~{n}|{l}", cka(T[s, k, l], B))
            for i, n1 in enumerate(simple):
                for n2 in list(simple)[i + 1:]:
                    add(f"{n1}~{n2}|-", cka(simple[n1], simple[n2]))
        out[space] = {k: dict(mean=float(np.mean(v)), sd_folds=float(np.std(np.mean(np.reshape(v, (NF, -1)), 1)))) for k, v in acc.items()}
        print("q3", space, "done", flush=True)
    out["note"] = ("linear CKA on the valid windows of each fold's held-out participants (embeddings from that fold's model), "
                   "mean over 8 folds x 3 seeds; sd_folds = sd over folds of the seed-mean")
    save("q3", out)


# ---------------------------------------------------------------- Q4 performance control on S
def q4():
    out = {}
    y, rows, zg, st, cov = AN["S"]
    g = pid[rows]
    names = ["score", "progress", "bounce", "score^2", "progress^2", "score*progress"]
    r0 = probe(BASE["performance"], "S")[0]
    out["control"] = summ(r0)
    out["control, no partial-out"] = summ(probe(BASE["performance"], "S", cov=None)[0])
    out["single columns (with partial-out)"] = {}
    Zc = prep(BASE["performance"], "S")[1]
    yc = centre_by(y[rows, None], st[rows])[:, 0]
    for i, n in enumerate(names):
        if Zc[:, i].std() < 1e-9:
            out["single columns (with partial-out)"][n] = "all zero after preparation"
            continue
        s = summ(probe(fd(CONTROL[:, [i]]), "S")[0])
        s["raw_within_r"] = summ({int(p): within_r(Zc[g == p, i], yc[g == p], st[rows][g == p]) for p in np.unique(g)})
        del s["r"], s["raw_within_r"]["r"]
        out["single columns (with partial-out)"][n] = s
    # label-flip null: flip each participant's session labels with prob 1/2, refit (same Gram matrices)
    Z = {p: Zc for p in np.unique(g)}
    M = LOPORidge(Z, g)
    rng, null = np.random.default_rng(0), []
    for _ in range(1000):
        sg = rng.choice([-1., 1.], len(PIDS))
        yp = yc * sg[np.searchsorted(PIDS, g)]
        pr = M.predict(yp)
        null.append(np.mean([within_r(pr[p], yp[g == p], st[rows][g == p]) for p in pr]))
    null = np.array(null)
    out["label-flip null of the control's mean r"] = dict(n=1000, mean=float(null.mean()), sd=float(null.std()), q95=float(np.quantile(null, .95)),
                                                          p=float((1 + (null >= out["control"]["mean"]).sum()) / 1001))
    # the "no filled" variant drops the control to about zero: effect of those windows, or of dropping any windows?
    filled = Fz["filled"].ravel() > .5
    rnf = probe(BASE["performance"], "S", rows=rows & ~filled)[0]
    out["control, no filled"] = summ(rnf)
    out["filled share in S rows"] = {f"session {s}": float(filled[rows & (ses == s)].mean()) for s in (1, 2)}
    sub = []
    for i in range(30):                                         # drop as many random windows per participant-session
        keep = rows.copy()
        for q in np.unique(ps[rows]):
            idx = np.flatnonzero(rows & (ps == q))
            keep[rng.choice(idx, int((filled & rows & (ps == q)).sum()), replace=False)] = False
        sub.append(np.mean(list(probe(BASE["performance"], "S", rows=keep)[0].values())))
    out["control, same number of random windows dropped (30 draws)"] = dict(mean=float(np.mean(sub)), sd=float(np.std(sub)), min=float(np.min(sub)))
    # more flexible performance covariates in the partial-out: do the other rows on S move?
    covs = {"planned (progress, score)": perf,
            "+ squares and product": np.c_[perf, sc ** 2, prog ** 2, sc * prog],
            "+ squares, product, cubes": np.c_[perf, sc ** 2, prog ** 2, sc * prog, sc ** 3, prog ** 3]}
    variants = {k: dict(cov=c) for k, c in covs.items()}
    variants["bin 0.2 rad, planned covariates"] = dict(st=strata(pid, 0, prog, bounce, BIN / 2))
    variants["bin 0.2 rad + squares and product"] = dict(st=strata(pid, 0, prog, bounce, BIN / 2), cov=covs["+ squares and product"])
    post = fd(posture_features())
    tab = {v: {} for v in variants}
    for v, kw in variants.items():
        for k, F in (("speed", BASE["speed"]), ("pca", BASE["pca"]), ("posture", post)):
            tab[v][k] = probe(F, "S", **kw)[0]
        if "cov" not in kw or kw["cov"].shape[1] == 2:
            tab[v]["performance"] = probe(BASE["performance"], "S", **kw)[0]
    enc = {v: {"rand": [], "ssl": []} for v in variants}
    for seed in range(3):
        E = load_seed(seed)
        for v, kw in variants.items():
            for kind in ("rand", "ssl"):
                enc[v][kind].append(probe(E[kind][4], "S", **kw)[0])
        del E
        print("q4 seed", seed, "done", flush=True)
    for v in variants:
        tab[v].update({k: seedmean(r) for k, r in enc[v].items()})
    out["covariate variants on S"] = {v: {k: {x: y for x, y in summ(r).items() if x != "r"} for k, r in t.items()} for v, t in tab.items()}
    base = "planned (progress, score)"
    out["covariate variants: paired change vs planned"] = {v: {k: diff(tab[v][k], tab[base][k]) for k in ("speed", "pca", "posture", "rand", "ssl")}
                                                           for v in variants if v != base}
    out["ssl - rand under each variant"] = {v: diff(tab[v]["ssl"], tab[v]["rand"]) for v in variants}
    save("q4", out)


def extra():
    """Two follow-ups: (q1) how much of the target the simple features explain inside a participant,
    which decides whether the 'within participant' residual probe can show anything; (q4) how the
    control row on S reacts to dropping random windows."""
    out = {}
    pp = cat(BASE["pca"], fd(posture_features()))
    for a in "SA":
        y, rows, zg, st, _ = AN[a]
        Zb, yc, g = prep(pp, a)[1], centre_by(y[rows, None].astype(float), st[rows])[:, 0], zg[rows]
        r2 = [1 - ((yc[g == v] - Zb[g == v] @ np.linalg.lstsq(Zb[g == v], yc[g == v], rcond=None)[0]) ** 2).sum() / (yc[g == v] ** 2).sum() for v in np.unique(g)]
        out[f"{a}: in-sample R2 of the target from pca+posture within participant"] = dict(mean=float(np.mean(r2)), min=float(np.min(r2)))
    y, rows, zg, st, _ = AN["S"]
    rng, sweep = np.random.default_rng(1), {}
    for frac in (.01, .05, .16, .5):
        v = []
        for i in range(20):
            keep = rows & (rng.random(len(rows)) >= frac)
            v.append(np.mean(list(probe(BASE["performance"], "S", rows=keep)[0].values())))
        sweep[str(frac)] = dict(mean=float(np.mean(v)), sd=float(np.std(v)), min=float(np.min(v)), max=float(np.max(v)), share_above_zero=float(np.mean(np.array(v) > 0)))
    out["control on S after dropping a random share of windows (20 draws each)"] = sweep
    filled = Fz["filled"].ravel() > .5
    out["participant-sessions with more than half of the S windows filled"] = {
        f"P{p} S{q}": float(filled[rows & (pid == p) & (ses == q)].mean()) for p in PIDS for q in (1, 2) if filled[rows & (pid == p) & (ses == q)].mean() > .5}
    R = json.load(open(os.path.join(RES, "probes.json")))
    out["'no filled' S in probes.json, P20 (no session-1 window left)"] = {k: (R["robust"][k]["no filled"]["S"]["20"] if isinstance(R["robust"][k], dict)
                                                                             else [x["no filled"]["S"]["20"] for x in R["robust"][k]]) for k in R["robust"]}
    out["'no filled' S mean over the other 22 participants"] = {
        k: float(np.mean([v for x in ([R["robust"][k]] if isinstance(R["robust"][k], dict) else R["robust"][k]) for p, v in x["no filled"]["S"].items() if p != "20"]))
        for k in R["robust"]}
    save("extra", out)


# ---------------------------------------------------------------- Q5 heterogeneity on S
def q5():
    from scipy import stats
    R = json.load(open(os.path.join(RES, "probes.json")))
    P = json.load(open(os.path.join(RES, "posture.json")))
    rS = {"ssl": seedmean([{int(p): v for p, v in x["S"].items()} for x in R["main"]["ssl"]]),
          "rand": seedmean([{int(p): v for p, v in x["S"].items()} for x in R["main"]["rand"]]),
          "pca": {int(p): v for p, v in R["main"]["pca"]["S"].items()}, "posture": {int(p): v for p, v in P["S"].items()}}
    rS["mean of the four"] = {p: float(np.mean([rS[k][p] for k in ("ssl", "rand", "pca", "posture")])) for p in PIDS}
    y, rows, zg, st, cov = AN["S"]
    cv = {}
    lev = {r["session"]: r for r in csv.DictReader(open(os.path.join(MATCH, "src/ballboard/levels.csv")))}
    tscore = Fz["score"].sum(1)
    for p in PIDS:
        m = rows & (pid == p)
        s1, s2 = np.unique(st[m & (ses == 1)]), np.unique(st[m & (ses == 2)])
        both = np.intersect1d(s1, s2)
        c = dict(n_windows=int(m.sum()), overlap_share=float(np.isin(st[m], both).mean()),
                 matched_pairs=int(sum(min((st[m & (ses == 1)] == k).sum(), (st[m & (ses == 2)] == k).sum()) for k in both)))
        tm = lambda s, lo=5, hi=16: tscore[(Fz["pid"] == p) & (Fz["session"] == s) & (Fz["trial"] >= lo) & (Fz["trial"] <= hi)].mean()
        c["score_gain_trials_5_16"] = float(tm(2) - tm(1))
        c["score_s1_trials_5_16"] = float(tm(1))
        c["progress_gain_matched_rows"] = float(prog[m & (ses == 2)].mean() - prog[m & (ses == 1)].mean())
        v1, v2 = (np.array([float(lev[f"BallBoard_P{p}_C_S{s}"][k]) for k in "xyz"]) for s in (1, 2))
        c["level_deg_s1"], c["level_deg_s2"] = (float(lev[f"BallBoard_P{p}_C_S{s}"]["deg_off"]) for s in (1, 2))
        c["level_deg_s2_minus_s1"] = c["level_deg_s2"] - c["level_deg_s1"]
        c["level_angle_between_sessions_deg"] = float(np.degrees(np.arccos(np.clip(v1 @ v2 / np.linalg.norm(v1) / np.linalg.norm(v2), -1, 1))))
        c["level_dx"], c["level_dy"] = float(v2[0] - v1[0]), float(v2[1] - v1[1])
        t = []
        for s in (1, 2):                                        # capture date from the first line of one raw take (read-only)
            try:
                fn = sorted(f for f in os.listdir(os.path.join(MATCH, "data/MATCH Control group")) if f.startswith(f"BallBoard_P{p}_C_S{s}_T"))[0]
                h = open(os.path.join(MATCH, "data/MATCH Control group", fn)).readline().split(",")
                t.append(datetime.datetime.strptime(h[h.index("Capture Start Time") + 1][:10], "%Y-%m-%d"))
            except Exception as e:
                print("no date for", p, s, e)
        c["days_between_sessions"] = float((t[1] - t[0]).days) if len(t) == 2 else float("nan")
        c["s1_date_ordinal"] = float(t[0].toordinal()) if t else float("nan")
        c["participant_id"] = float(p)
        cv[p] = c
    out = dict(per_participant={p: {**cv[p], **{f"r_S {k}": rS[k][p] for k in rS}} for p in PIDS}, correlations={},
               note="EXPLORATORY: N = 23, 15 covariates x 5 rows, p-values uncorrected (two-sided, scipy)")
    for k in rS:
        out["correlations"][k] = {}
        for c in cv[PIDS[0]]:
            x, yv = np.array([cv[p][c] for p in PIDS]), np.array([rS[k][p] for p in PIDS])
            ok = np.isfinite(x)
            pr, sr = stats.pearsonr(x[ok], yv[ok]), stats.spearmanr(x[ok], yv[ok])
            out["correlations"][k][c] = dict(n=int(ok.sum()), pearson=float(pr[0]), pearson_p=float(pr[1]), spearman=float(sr[0]), spearman_p=float(sr[1]))
    out["range r_S"] = {k: [float(min(v.values())), float(max(v.values()))] for k, v in rS.items()}
    # In probe.within_r the target is centred within stratum, so a window whose stratum holds only one
    # session has target 0: it adds to the prediction's variance but not to the covariance, which
    # shrinks r for participants with little overlap. r on the comparable windows only:
    g, s_ = pid[rows], st[rows]
    sh = lambda pr, yc: {p: within_r(pr[g == p][yc[g == p] != 0], yc[g == p][yc[g == p] != 0], s_[g == p][yc[g == p] != 0]) for p in PIDS}
    rc = {}
    for k, F in (("pca", BASE["pca"]), ("posture", fd(posture_features())), ("performance", BASE["performance"])):
        _, pr, yc = probe(F, "S")
        rc[k] = sh(pr, yc)
    enc = {"rand": [], "ssl": []}
    for seed in range(3):
        E = load_seed(seed)
        for kind in enc:
            _, pr, yc = probe(E[kind][4], "S")
            enc[kind].append(sh(pr, yc))
        del E
    rc.update({k: seedmean(v) for k, v in enc.items()})
    ov = np.array([cv[p]["overlap_share"] for p in PIDS])
    out["S on windows in strata shared by both sessions only"] = {
        k: dict(mean=summ(v)["mean"], p=summ(v)["p"], pos=summ(v)["pos"], r=summ(v)["r"],
                pearson_with_overlap=float(stats.pearsonr(ov, [v[p] for p in PIDS])[0]),
                pearson_with_overlap_p=float(stats.pearsonr(ov, [v[p] for p in PIDS])[1])) for k, v in rc.items()}
    out["S on windows in strata shared by both sessions only"]["ssl - rand"] = diff(rc["ssl"], rc["rand"])
    out["S on windows in strata shared by both sessions only"]["ssl - pca"] = diff(rc["ssl"], rc["pca"])
    save("q5", out)


# ---------------------------------------------------------------- markdown (tables from the json; readings written after looking)
READ = dict(                                                  # written by hand after the numbers were seen
    q1="""**Reading.** On S the simple sets and the encoders reach the same level (.12-.19) but not with the same signal: the predictions of
the posture probe and the PCA-amplitude probe are uncorrelated (-.02) and so are their per-participant r values (-.14), while both encoders
track the posture probe (.41-.43) more than the PCA probe (.12-.19) and each other (.56, against .67-.71 between seeds of one encoder).
Nothing is reliably unique to the pretrained encoder: added to PCA + posture it gives +.027 (two-sided p = .19), less than the untrained one
(+.039), and pretrained + untrained together (.199) are no better than either. Concatenating does not add the signals up (PCA + posture .132,
below PCA alone), so 'no gain from concatenation' is weak evidence on S; one ridge penalty over blocks of 20, 81 and 128 columns and the very
uneven posture row (-.84 to +.91 per participant) are the likely reasons. On A posture carries almost everything (.410; with PCA .417; with an
encoder .42), and posture keeps .16-.19 after the encoder is removed, so the mean-pooled encoders lose posture information that is linear in
the input. The residual probes are not usable as evidence: inside one participant PCA + posture explain 97% of the centred target, so the
'within participant' removal deletes the label itself (r = .000 for anything), and the 'training participants' version gives opposite signs
for the two encoders on S (-.071 vs +.073), which I cannot explain and would not report. The only place where pretraining adds information the
simple features lack is D: PCA + speed .612, + pretrained .652 (+.040, 22/23), + untrained .623.""",
    q2="""**Reading.** For session (S) and trial number (A) the two encoders are indistinguishable at every layer (|difference| <= .02, all
two-sided p > .4), and both are numerically highest at or near the input embedding (S: .24 at layer 0, .18-.19 afterwards; the drop is not
significant). For ball progress (D) the pretrained advantage is already there at layer 1 (+.068, 23/23) and grows to +.127 at layer 4, while
the untrained encoder is flat from layer 1 on (.44-.45). Pretraining adds information about movement dynamics with depth and none about practice
at any depth.""",
    q3="""**Reading.** Training changed the geometry a lot and reproducibly. Pretrained and untrained embeddings of the same windows are similar
at the input embedding (CKA .82 raw, .90 within participant-session) and drift apart with depth (.31 / .16 at layer 4), while two pretrained
models from different seeds agree at layer 4 (.94 / .92) more than two random initialisations do (.84 / .79). The untrained encoder stays close
to the amplitude and speed features at every layer (CKA with PCA amplitudes .65-.71 raw); the pretrained one moves away from them (.77 at layer
1 to .29 at layer 4) and from its own input embedding (.16), although it decodes ball progress better. Its input embedding is more posture-like
than the random one (.38 vs .09). So the unchanged session and trial results are not because training left the representation alone. Caveats:
linear CKA weights high-variance directions, and the raw-space values for PCA amplitudes and speed depend on their units (the z-scored table
does not).""",
    q4="""**Reading.** The .028 is real but tiny residual leakage through the nonlinear control columns: after stratifying and the linear
partial-out, score, progress and bounce are exactly zero, and what is left sits in score x progress (.022 alone) and progress^2 (.014 alone);
without the partial-out step the row is .107. A label-flip null puts the chance level of the mean at sd .015 (p = .006), and the value is stable
when random windows are dropped (.028 at 1-50%). It does not matter for the other rows: with squares and the product (and cubes) added to the
covariates, or with 0.2-rad bins, every other row moves by at most .008 (speed) and pretrained - untrained stays +.002 to +.003. The 'no filled'
value of -.007 is not about filled windows as such: dropping the same number of random windows per participant-session gives .004 (sd .014),
because that variant removes most of single sessions for a few participants. P20 has a marker more than half reconstructed in every session-1
window, so in 'no filled' P20 has no session-1 window and enters every S mean with r = 0.""",
    q5="""**Reading (exploratory, N = 23, uncorrected).** The session result is stronger for participants whose two sessions overlap more in
momentary performance: overlap share correlates .43-.50 with r for both encoders and PCA amplitudes (not for posture, .08), and the progress
gain between the matched sessions correlates -.44 to -.59. Part of this could be mechanical, because windows in strata with only one session
have a centred target of 0 and only dilute r; but on the comparable windows alone the means hardly change (pretrained .177, untrained .178, PCA
.212, posture .138) and the encoders' correlation with overlap stays (.53-.56). Participants who scored higher in session 1 tend to show less
(-.40 to -.47 for the encoders). No relation shows up with the level-correction angles (|r| <= .32, none below p = .05), the days between
sessions (7-16, median 7), the recording date or the size of the score gain (-.26, p = .23). The posture row's large spread (-.84 to +.91) is
related to none of the covariates and not to the PCA row.""",
    end="""## What could not be run / limits

- No ablation of the level correction itself (needs re-preprocessing and re-embedding).
- CKA and the residual probes use only the mean-pooled embeddings that were saved; nothing about token-level structure.
- All p-values are uncorrected and post hoc; the two residualisation variants turned out uninformative (see section 1).
""")


def md():
    J = json.load(open(JS))
    L = ["# Encodings: post hoc exploration", "",
         "Everything here is POST HOC (run 2026-12-06 after the planned results were seen), from the saved embeddings and features; "
         "nothing was retrained or re-embedded. Code: `code/explore_encodings.py`; all numbers: `encodings.json`. "
         "r = mean over the 23 held-out participants (encoders: layer 4, mean of 3 seeds); p = one-sided sign-flip over participants "
         "(`probe.signflip_p`) unless stated; no correction for the number of tests.", ""]
    if "harness" in J:
        L += ["Harness check (asserted equal to `probes.json` / `posture.json` per participant): " + ", ".join(f"{k} {f3(v)}" for k, v in J["harness"].items()), ""]
    if "q1" in J:
        q = J["q1"]
        L += ["## 1. Shared vs unique information", "", "| feature set | S r (p, pos) | A r (p, pos) |", "|---|---|---|"]
        for k in q["S"]:
            L.append(f"| {k} | " + " | ".join(f"{f3(q[a][k]['mean'])} ({q[a][k]['p']:.3f}, {q[a][k]['pos']})" for a in "SA") + " |")
        L += ["", "`x | pca+posture`: encoder layer-4 features after OLS removal of PCA amplitudes + mean posture (all after the probe's own preparation). "
              "'fit on training participants' = map fitted on the 22 probe-training participants and applied to all rows; "
              "'within participant' = fitted inside each participant like `probe.partial_out` (stricter, uses the held-out participant's own windows, no labels).", "",
              "| paired difference | mean | one-sided p | two-sided p | pos |", "|---|---|---|---|---|"]
        L += [f"| {k} | {f3(v['mean'])} | {v['p']:.3f} | {v['p_two_sided']:.3f} | {v['pos']} |" for k, v in q["paired"].items()]
        L += ["", "D (ball progress), for comparison:", "", "| feature set | D r |", "|---|---|"] + [f"| {k} | {f3(v['mean'])} |" for k, v in q["D"].items()]
        for a in "SA":
            n = q["pred_corr"][a]["names"]
            L += ["", f"Correlation of held-out predictions, analysis {a} (mean over participants; rand/ssl diagonal = between seeds):", "",
                  "| | " + " | ".join(n) + " |", "|---|" + "---|" * len(n)]
            L += [f"| {n[i]} | " + " | ".join("" if c is None or c != c else f3(c) for c in row) + " |" for i, row in enumerate(q["pred_corr"][a]["mean_r"])]
        L += ["", "Correlation over the 23 participants of the per-participant r of two rows: " +
              "; ".join(f"{a}: " + ", ".join(f"{k} {f3(v)}" for k, v in q["r_corr_across_participants"][a].items()) for a in "SA"), ""]
        if "extra" in J:
            L += ["In-sample R2 of the centred target from pca+posture inside one participant: " + ", ".join(
                f"{k[0]} mean {v['mean']:.2f} (min {v['min']:.2f})" for k, v in J["extra"].items() if "R2" in k), ""]
        L += [READ.get("q1", ""), ""]
    if "q2" in J:
        q = J["q2"]
        L += ["## 2. Layer profile (from `probes.json[\"layers\"]`)", ""]
        for a in "SAD":
            L += [f"Analysis {a}:", "", "| layer | pretrained | untrained | diff | one-sided p | two-sided p | pos |", "|---|---|---|---|---|---|---|"]
            L += [f"| {x['layer']} | {f3(x['ssl'])} | {f3(x['rand'])} | {f3(x['diff_mean'])} | {x['diff_p']:.3f} | {x['diff_p_two_sided']:.3f} | {x['diff_pos']} |" for x in q[a]]
            L += ["", "Layer 4 minus layer 0: " + ", ".join(f"{k} {f3(q[f'{a} {k} L4-L0']['mean'])} (two-sided p {q[f'{a} {k} L4-L0']['p_two_sided']:.3f})" for k in ("ssl", "rand")), ""]
        L += [READ.get("q2", ""), ""]
    if "q3" in J:
        q = J["q3"]
        L += ["## 3. Representation similarity (linear CKA, held-out participants' windows)", "", q["note"], ""]
        for space in [k for k in q if k != "note"]:
            cols = ["ssl~rand same layer", "ssl~ssl other seed", "rand~rand other seed", "ssl~ssl L0", "rand~rand L0",
                    "ssl~posture", "rand~posture", "ssl~pca", "rand~pca", "ssl~speed", "rand~speed"]
            L += [f"Space: {space}", "", "| layer | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
            L += [f"| {l} | " + " | ".join(f"{q[space][f'{c}|{l}']['mean']:.2f}" for c in cols) + " |" for l in range(5)]
            L += ["", "Simple sets with each other: " + ", ".join(f"{k[:-2]} {v['mean']:.2f}" for k, v in q[space].items() if k.endswith("|-")), ""]
        L += [READ.get("q3", ""), ""]
    if "q4" in J:
        q = J["q4"]
        g = lambda k: f"{f3(q[k]['mean'])} (p {q[k]['p']:.3f}, {q[k]['pos']})"
        L += ["## 4. The performance-control row on S", "",
              f"- control as planned: {g('control')}; without the partial-out step: {g('control, no partial-out')}; without filled windows: {g('control, no filled')}",
              "- label-flip null (each participant's session labels flipped with probability 1/2, 1000 draws): mean {mean:.3f}, sd {sd:.3f}, 95% quantile {q95:.3f}, p = {p:.3f}".format(**q["label-flip null of the control's mean r"]),
              "- same number of random windows dropped instead of the filled ones (30 draws): mean {mean:.3f}, sd {sd:.3f}, min {min:.3f}".format(**q["control, same number of random windows dropped (30 draws)"]),
              "- share of windows with a marker > 50% filled in the S rows: " + ", ".join(f"{k} {v:.1%}" for k, v in q["filled share in S rows"].items()), "",
              "| control column alone | probe r (p, pos) | raw within-stratum r with session (pos) |", "|---|---|---|"]
        for k, v in q["single columns (with partial-out)"].items():
            L.append(f"| {k} | {v} | |" if isinstance(v, str) else f"| {k} | {f3(v['mean'])} ({v['p']:.3f}, {v['pos']}) | {f3(v['raw_within_r']['mean'])} ({v['raw_within_r']['pos']}) |")
        T = q["covariate variants on S"]
        rowsk = ["performance", "speed", "pca", "posture", "rand", "ssl"]
        L += ["", "S under more flexible performance control (mean r; one-sided p):", "", "| variant | " + " | ".join(rowsk) + " | ssl - rand (two-sided p) |", "|---|" + "---|" * (len(rowsk) + 1)]
        for v, t in T.items():
            d = q["ssl - rand under each variant"][v]
            L.append(f"| {v} | " + " | ".join(f"{f3(t[k]['mean'])} ({t[k]['p']:.3f})" if k in t else "0 by construction" for k in rowsk) + f" | {f3(d['mean'])} ({d['p_two_sided']:.3f}) |")
        if "extra" in J:
            L += ["", "Control row after dropping a random share of the S windows (20 draws each): " + "; ".join(
                f"{float(k):.0%}: mean {f3(v['mean'])}, sd {v['sd']:.3f}, range {f3(v['min'])} to {f3(v['max'])}"
                for k, v in J["extra"]["control on S after dropping a random share of windows (20 draws each)"].items())]
        if "extra" in J:
            e = J["extra"]
            L += ["", "Participant-sessions with more than half of their S windows 'filled': " + ", ".join(f"{k} {v:.0%}" for k, v in e["participant-sessions with more than half of the S windows filled"].items())
                  + ". 'No filled' S without P20 (who has no session-1 window left and gets r = 0 in `probes.json`): "
                  + ", ".join(f"{k} {f3(v)}" for k, v in e["'no filled' S mean over the other 22 participants"].items())]
        L += ["", READ.get("q4", ""), ""]
    if "q5" in J:
        q = J["q5"]
        ks = list(q["correlations"])
        L += ["## 5. Heterogeneity of S over participants (EXPLORATORY)", "", q["note"], "",
              "Range of per-participant r on S: " + ", ".join(f"{k} {f3(a)} to {f3(b)}" for k, (a, b) in q["range r_S"].items()), "",
              "Pearson r (Spearman rho) of the per-participant S result with each covariate; * = uncorrected two-sided p < .05 for Pearson:", "",
              "| covariate | " + " | ".join(ks) + " |", "|---|" + "---|" * len(ks)]
        for c in q["correlations"][ks[0]]:
            L.append(f"| {c} | " + " | ".join("{}{} ({})".format(f3(q['correlations'][k][c]['pearson']), "*" if q['correlations'][k][c]['pearson_p'] < .05 else "", f3(q['correlations'][k][c]['spearman'])) for k in ks) + " |")
        dd = [v["days_between_sessions"] for v in q["per_participant"].values()]
        q2_ = q["S on windows in strata shared by both sessions only"]
        L += ["", "S recomputed on the comparable windows only (strata that hold both sessions; the planned metric keeps the other windows, "
              "which have a centred target of 0 and can only shrink r):", "", "| row | mean r (p, pos) | Pearson with overlap share (p) |", "|---|---|---|"]
        L += [f"| {k} | {f3(v['mean'])} ({v['p']:.3f}, {v['pos']}) | {f3(v['pearson_with_overlap'])} ({v['pearson_with_overlap_p']:.2f}) |" for k, v in q2_.items() if "r" in v]
        L += ["", "Paired on those windows: " + ", ".join(f"{k} {f3(v['mean'])} (two-sided p {v['p_two_sided']:.3f})" for k, v in q2_.items() if "r" not in v)]
        L += ["", f"Days between sessions (from the raw takes' capture dates): min {np.nanmin(dd):.0f}, median {np.nanmedian(dd):.0f}, max {np.nanmax(dd):.0f}.", "", READ.get("q5", ""), ""]
    L += [READ.get("end", "")]
    open(MD, "w").write("\n".join(L))
    print("wrote", MD)


if __name__ == "__main__":
    todo = sys.argv[1:] or ["harness", "q1", "q2", "q3", "q4", "extra", "q5", "md"]
    for name in todo:
        globals()[name]()
        print(name, "done", flush=True)
