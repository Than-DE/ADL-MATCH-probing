"""POST HOC exploration: do non-linear probes change the conclusions of probe.py?
-> ../results/explore/nonlinear.json and nonlinear.md. Nothing here was planned; probe.py is untouched.

Across-participant analyses S, A, D only. Rows, z-scoring, strata, partial-out and the metric are
probe.py's own functions (prepare, strata, partial_out, within_r); only the regressor changes:

  linear_exact   probe.across (ridge, alpha by inner leave-one-participant-out) = the planned probe
  linear_cv4     the same ridge in this harness, alpha by KIN-fold validation over training participants
  rff_c*         ridge on NRFF random Fourier features (Gaussian kernel), length scale = c x median
                 pairwise distance of the prepared rows; map centred within stratum like the features
  rff_sel        (c, alpha) chosen jointly by the inner validation
  mlp_wd*        one hidden layer; early stopping on validation participants (inner group 0)
  mlp_sel        weight decay chosen by that validation loss

Variants: "std" = preparation as in probe.py. "cov3" (S, A) = a cubic polynomial of (progress,
score) is partialled out instead of the two linear terms, and for the ridge probes it is also
partialled out of the mapped features, so no linear function of the map can follow it.

    python explore_nonlinear.py          # everything (resumes from nonlinear.json)
    python explore_nonlinear.py test     # self-check on synthetic data, with timing
    python explore_nonlinear.py report   # rebuild the tables in nonlinear.md from nonlinear.json
"""
import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "3")
import json, sys, time

import numpy as np
import torch

from features import strata
from probe import ALPHAS, RES, across, centre_by, fold_of, load_emb, partial_out, prepare, signflip_p, within_r

torch.set_num_threads(3)
OUT = os.path.join(RES, "explore")
# ---- the whole grid, fixed before any result was seen
KIN = 4                                     # inner validation groups of training participants
NRFF, LS = 1024, (.5, 1., 2.)               # random features; length scale / median distance
HID, WDS, LR, BATCH, EPOCHS, PATIENCE = 64, (1e-3, 1e-1), 1e-3, 1024, 40, 5
LAYERS = (4, 0)


def ridge_lopo(Phi, key, g, yc):
    """Phi {key: (n,D)}; -> {p: (pred (m, n_alpha), validation error (n_alpha,))}. Trains on all
    participants but p; the validation error sums over KIN held-out groups of those participants."""
    P, out = np.unique(g), {}
    for k in Phi:
        R = {h: Phi[k][g == h] for h in P}
        G, b = {h: r.T @ r for h, r in R.items()}, {h: r.T @ yc[g == h] for h, r in R.items()}
        path = lambda Gm, bm: (lambda w, V: V @ ((V.T @ bm)[:, None] / (w[:, None] + ALPHAS)))(*np.linalg.eigh(Gm))
        for p in P:
            if key(p) != k:
                continue
            T = P[P != p]
            Gt, bt = sum(G[h] for h in T), sum(b[h] for h in T)
            err = np.zeros(len(ALPHAS))
            for j in range(KIN):
                H = T[j::KIN]
                W = path(Gt - sum(G[h] for h in H), bt - sum(b[h] for h in H))
                err += sum(((R[h] @ W - yc[g == h][:, None]) ** 2).sum(0) for h in H)
            out[int(p)] = (R[p] @ path(Gt, bt), err)
    return out


def rff(Z, c, s, resid=None):
    """sqrt(2) cos(Z W / l + b), l = c x median pairwise distance of (a fixed subsample of) the rows
    (no labels used); centred within stratum; optionally covariates partialled out (resid = (C, zg))."""
    rng = np.random.default_rng(0)
    A = Z[rng.choice(len(Z), min(2000, len(Z)), replace=False)]
    d2 = (A ** 2).sum(1)[:, None] + (A ** 2).sum(1) - 2 * A @ A.T
    l = c * np.sqrt(np.median(d2[np.triu_indices(len(A), 1)]).clip(1e-12))
    W, b = rng.normal(size=(Z.shape[1], NRFF)), rng.uniform(0, 2 * np.pi, NRFF)
    F = centre_by(np.sqrt(2) * np.cos(Z @ W / l + b), s)
    return F if resid is None else partial_out(F, *resid)


def mlp_lopo(Zf, key, g, yc):
    """-> {p: [(validation mse, best epoch, test prediction) per weight decay]}."""
    P, out = np.unique(g), {}
    for p in P:
        Z = torch.tensor(Zf[key(p)], dtype=torch.float32)
        T = P[P != p]
        va, te = np.isin(g, T[::KIN]), g == p
        tr = ~va & ~te
        y = torch.tensor(yc / yc[tr].std(), dtype=torch.float32)[:, None]
        Xtr, ytr, res = Z[tr], y[tr], []
        for wd in WDS:
            torch.manual_seed(0)
            net = torch.nn.Sequential(torch.nn.Linear(Z.shape[1], HID), torch.nn.ReLU(), torch.nn.Linear(HID, 1))
            opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=wd)
            best, bad = (np.inf, -1, None), 0
            for ep in range(EPOCHS):
                perm = torch.randperm(len(Xtr))
                for i in range(0, len(perm), BATCH):
                    j = perm[i:i + BATCH]
                    opt.zero_grad()
                    ((net(Xtr[j]) - ytr[j]) ** 2).mean().backward()
                    opt.step()
                with torch.no_grad():
                    v = float(((net(Z[va]) - y[va]) ** 2).mean())
                    if v < best[0]:
                        best, bad = (v, ep, net(Z[te])[:, 0].numpy().astype(float)), 0
                    else:
                        bad += 1
                if bad >= PATIENCE:
                    break
            res.append(best)
        out[int(p)] = res
    return out


def probes(Zf, key, g, s, yc, resid=None):
    """All harness probes on prepared features -> ({probe: {p: r}}, {probe: diagnostics})."""
    P = [int(p) for p in np.unique(g)]
    r = lambda pred: {p: within_r(pred[p], yc[g == p], s[g == p]) for p in P}
    out, info = {}, {}
    lin = ridge_lopo(Zf, key, g, yc)
    out["linear_cv4"] = r({p: lin[p][0][:, lin[p][1].argmin()] for p in P})
    R = {c: ridge_lopo({k: rff(Z, c, s, resid) for k, Z in Zf.items()}, key, g, yc) for c in LS}
    for c in LS:
        out[f"rff_c{c}"] = r({p: R[c][p][0][:, R[c][p][1].argmin()] for p in P})
    cb = {p: LS[int(np.argmin([R[c][p][1].min() for c in LS]))] for p in P}
    out["rff_sel"] = r({p: R[cb[p]][p][0][:, R[cb[p]][p][1].argmin()] for p in P})
    info["rff_sel"] = dict(c=cb, alpha={p: float(ALPHAS[R[cb[p]][p][1].argmin()]) for p in P})
    M = mlp_lopo(Zf, key, g, yc)
    for i, wd in enumerate(WDS):
        out[f"mlp_wd{wd}"] = r({p: M[p][i][2] for p in P})
        info[f"mlp_wd{wd}"] = dict(epoch={p: M[p][i][1] for p in P})
    wb = {p: int(np.argmin([m[0] for m in M[p]])) for p in P}
    out["mlp_sel"] = r({p: M[p][wb[p]][2] for p in P})
    info["mlp_sel"] = dict(wd={p: WDS[wb[p]] for p in P})
    return out, info


def posture_features(Fz):
    """Mean body-frame position of each marker per window, as posture.py builds it."""
    path = os.path.join(OUT, "posture_feat.npy")
    if not os.path.exists(path):
        from mamp import body_frame, WIN, DATA
        X, nw = np.load(DATA)["X"], Fz["valid"].shape[1]
        np.save(path, np.concatenate([body_frame(torch.tensor(w)).mean(1).reshape(nw, 81).numpy()
                                      for w in X[:, :nw * WIN].reshape(len(X), nw, WIN, 27, 3)]))
    return np.load(path).astype(float)


def main():
    os.makedirs(OUT, exist_ok=True)
    Fz = np.load(os.path.join(RES, "features.npz"))
    nw = Fz["valid"].shape[1]
    rep = lambda a: np.repeat(a, nw)                            # same derived arrays as probe.main
    pid, ses, trial, take = rep(Fz["pid"]), rep(Fz["session"]), rep(Fz["trial"]), rep(np.arange(len(Fz["pid"])))
    valid, prog, bounce = Fz["valid"].ravel(), Fz["progress"].ravel(), Fz["bounce"].ravel()
    flat = lambda a: a.reshape(len(pid), -1).astype(float)
    NF, sc = fold_of(pid.max()), flat(Fz["score"])[:, 0]
    two, ps = np.isin(pid, np.unique(pid[ses == 2])), pid * 10 + ses
    perf = np.stack([prog, sc], 1)
    zp, zs = ((a - a[valid].mean()) / a[valid].std() for a in (prog, sc))
    perf3 = np.stack([zp ** i * zs ** j for i in range(4) for j in range(4 - i) if i + j], 1)   # 9 cubic terms
    st_s, st_t = strata(pid, 0, prog, bounce), strata(pid, ses, prog, bounce)
    spec = dict(S=(np.where(ses == 2, 1., -1.), valid & two & (trial >= 5) & (trial <= 16), pid, st_s, perf),
                A=(trial, valid & (ses == 1), ps, st_t, perf), D=(prog, valid, ps, take, None))

    def run(F, a, variant):
        y, rows, zg, st, cov = spec[a]
        cov = perf3 if variant == "cov3" else cov
        g, s = pid[rows], st[rows]
        yc = centre_by(y[rows, None].astype(float), s)[:, 0]
        Fd, key = (F, fold_of) if isinstance(F, dict) else ({0: F}, lambda p: 0)
        Zf = {k: prepare(X, rows, zg, st, cov) for k, X in Fd.items()}
        resid = (centre_by(cov[rows], s), zg[rows]) if variant == "cov3" else None
        out, info = probes(Zf, key, g, s, yc, resid)
        out["linear_exact"] = across(F, y, rows, pid, zg, st, cov)          # the planned probe itself
        return dict(r=out, info=info)

    path = os.path.join(OUT, "nonlinear.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    t0 = time.time()

    def do(name, F, layer4=True):
        for variant, a in [("std", a) for a in "SAD"] + ([("cov3", a) for a in "SA"] if layer4 else []):
            k = f"{variant}|{a}|{name}"
            if k not in res:
                t = time.time()
                res[k] = run(F, a, variant)
                json.dump(res, open(path, "w"))
                print(f"{k:32s} {time.time() - t:6.0f} s  " + "  ".join(
                    f"{q} {np.mean(list(v.values())):.3f}" for q, v in res[k]["r"].items()), flush=True)

    do("performance", np.stack([sc, prog, bounce.astype(float), sc ** 2, prog ** 2, sc * prog], 1))
    do("speed", flat(Fz["speed"]))
    do("pca", {f: flat(Fz[f"pca_{f}"]) for f in range(1, NF + 1)})
    do("posture", posture_features(Fz))
    for l in LAYERS:                                            # final layer for all seeds first
        for seed in range(3):
            E = load_emb(seed)                                  # one seed in memory at a time
            assert len(E) == NF
            for kind in ("rand", "ssl"):
                do(f"{kind} L{l} seed{seed}", {f: flat(E[f][kind][:, :, l]) for f in E}, layer4=l == 4)
            del E
    res["_runtime_s"] = res.get("_runtime_s", 0) + time.time() - t0
    json.dump(res, open(path, "w"))
    report()


ROWS = ["performance", "speed", "pca", "posture", "rand L4", "ssl L4", "rand L0", "ssl L0"]
PROBES = ["linear_exact", "linear_cv4", "rff_c0.5", "rff_c1.0", "rff_c2.0", "rff_sel", "mlp_wd0.001", "mlp_wd0.1", "mlp_sel"]


def table(res):
    """{(variant, analysis, row, probe): {participant: r}}, encoder seeds averaged per participant."""
    T = {}
    for k, v in res.items():
        if k.startswith("_"):
            continue
        variant, a, name = k.split("|")
        for q, r in v["r"].items():
            T.setdefault((variant, a, name.split(" seed")[0], q), []).append(r)
    return {k: {p: float(np.mean([x[p] for x in v])) for p in v[0]} for k, v in T.items() if len(v) in (1, 3)}


def report():
    T = table(json.load(open(os.path.join(OUT, "nonlinear.json"))))
    L = []
    for variant in ("std", "cov3"):
        for a in "SAD":
            if (variant, a, "performance", "linear_exact") not in T:
                continue
            L += [f"\n### {variant}, analysis {a}: mean r (participants with r > 0 / N)\n",
                  "| | " + " | ".join(PROBES) + " |", "|---|" + "---|" * len(PROBES)]
            for row in ROWS:
                if (variant, a, row, PROBES[0]) in T:
                    v = [np.array(list(T[variant, a, row, q].values())) for q in PROBES]
                    L.append(f"| {row} | " + " | ".join(f"{x.mean():.3f} ({(x > 0).sum()}/{len(x)})" for x in v) + " |")
            L += [f"\nPaired differences, {variant} {a}: mean (positive / N, one-sided sign-flip p)\n",
                  "| | " + " | ".join(PROBES) + " |", "|---|" + "---|" * len(PROBES)]
            for x, y in (("ssl L4", "rand L4"), ("ssl L4", "pca"), ("ssl L4", "posture"), ("ssl L0", "rand L0")):
                if (variant, a, x, PROBES[0]) in T and (variant, a, y, PROBES[0]) in T:
                    d = [np.array([T[variant, a, x, q][p] - T[variant, a, y, q][p] for p in T[variant, a, x, q]]) for q in PROBES]
                    L.append(f"| {x} - {y} | " + " | ".join(f"{e.mean():+.3f} ({(e > 0).sum()}/{len(e)}, {signflip_p(e):.3f})" for e in d) + " |")
    print("\n".join(L))
    return "\n".join(L)


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    if arg == "test":
        rng = np.random.default_rng(0)
        P, n = 8, 700
        g = np.repeat(np.arange(1, P + 1), n)
        s = g * 10 + rng.integers(0, 5, len(g))
        Z = centre_by(rng.normal(size=(len(g), 8)), s)
        m = lambda d: np.mean(list(d.values()))
        t = time.time()
        r, _ = probes({0: Z}, lambda p: 0, g, s, centre_by((Z[:, 0] * Z[:, 1])[:, None], s)[:, 0])   # purely non-linear target
        print({k: round(m(v), 3) for k, v in r.items()}, f"{time.time() - t:.0f} s")
        assert abs(m(r["linear_cv4"])) < .05 and m(r["mlp_sel"]) > .3 and m(r["rff_sel"]) > .3
        yl = centre_by((Z[:, :5].sum(1) + rng.normal(size=len(g)))[:, None], s)[:, 0]              # linear target
        r, _ = probes({0: Z}, lambda p: 0, g, s, yl)
        ex = across(Z, yl, np.ones(len(g), bool), g, g, s)       # Z is already centred; z-scoring only rescales
        print({k: round(m(v), 3) for k, v in r.items()}, "probe.across", round(m(ex), 3))
        assert m(r["linear_cv4"]) > .85 and abs(m(r["linear_cv4"]) - m(ex)) < .02
        r, _ = probes({0: Z}, lambda p: 0, g, s, centre_by(rng.normal(size=(len(g), 1)), s)[:, 0])   # noise target
        assert all(abs(m(v)) < .05 for v in r.values()), r
        print("ok")
    elif arg == "report":
        report()
    else:
        main()
