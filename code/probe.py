"""Linear probes for practice at matched momentary performance -> ../results/probes.json.

Sample = one valid 4-s window. Features are z-scored per participant (and session, unless the
target is the session), then features and target are centred within performance stratum
(participant x session group x ball-progress bin x edge bounce, features.strata), so a probe can
only use differences among windows of the same person with the same momentary performance. What
is left of performance inside a stratum (ball progress and window score vary a little within a
bin) is regressed out of the features per participant.
Score per participant: Pearson r between prediction and target, both centred within stratum.

  S       target = session (S1 -1, S2 +1), trials 5-16 of both sessions, across participants
  A       target = trial number, session 1, across participants
  B, C    target = trial number, within participant, leave-one-block-out, session 1 / session 2
  D       target = ball progress, centred within take, across participants (did the features
          pick up anything task-relevant?)
Across participants = ridge trained on the other participants (alpha by inner leave-one-
participant-out); a held-out participant's features come from the model of its own fold.

    python probe.py             # baselines, plus the encoders for every seed with all 7 folds
    python probe.py test        # self-check on synthetic data
"""
import glob, json, os, sys

import numpy as np

from features import BIN, strata

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "../results")


def zscore_by(F, g):
    """z-score the rows of F (n,p) separately within each group g (n,)."""
    Z = np.empty_like(F, dtype=float)
    for v in np.unique(g):
        A = F[g == v]
        Z[g == v] = (A - A.mean(0)) / (A.std(0) + 1e-8)
    return Z


def centre_by(F, g):
    out = np.empty_like(F, dtype=float)
    for v in np.unique(g):
        out[g == v] = F[g == v] - F[g == v].mean(0)
    return out


def within_r(p, y, g):
    """Pearson r between p and y after centring both within group g (pooled)."""
    p, y = centre_by(p[:, None], g)[:, 0], centre_by(y[:, None], g)[:, 0]
    return float(p @ y / np.sqrt((p @ p) * (y @ y) + 1e-12))


def partial_out(Z, C, g):
    """Remove from the columns of Z (n,p) their linear dependence on the covariates C (n,k),
    separately within each group g. Z and C are already centred."""
    out = Z.copy()
    for v in np.unique(g):
        m = g == v
        out[m] -= C[m] @ np.linalg.lstsq(C[m], Z[m], rcond=None)[0]
    return out


def signflip_p(d, n=100_000, seed=0):
    """One-sided Monte Carlo sign-flip test of mean(d) > 0 over participants."""
    d = np.asarray(d, float)
    null = (np.random.default_rng(seed).choice([-1., 1.], size=(n, len(d))) * d).mean(1)
    return float((1 + np.sum(null >= d.mean() - 1e-12)) / (1 + n))


# ---------------------------------------------------------------- shared ridge probe
ALPHAS = np.logspace(-1, 5, 13)


class LOPORidge:
    """Leave-one-participant-out ridge regression; alpha chosen per outer fold by an inner
    leave-one-participant-out loop on the training participants (squared error).

    Z: {fold: (n,p)} features (fold f's features are used for all participants when f is held
    out), g: (n,) participant of each row, test: {fold: (m,p)} rows to predict for the held-out
    participant (default: its own rows). The per-participant Gram matrices and the
    eigendecompositions of their sums do not depend on the targets, so they are computed once
    and refitting for permuted targets (permutation tests) costs a few matrix products.
    """
    def __init__(self, Z, g, test=None):
        self.g, self.folds = g, np.unique(g)
        self.rows = {f: {h: Z[f][g == h] for h in self.folds} for f in self.folds}
        self.test = test if test is not None else {f: Z[f][g == f] for f in self.folds}
        self.eig = {}
        for f in self.folds:
            G = {h: R.T @ R for h, R in self.rows[f].items()}
            tot = sum(G.values()) - G[f]
            self.eig[f, f] = np.linalg.eigh(tot)
            for h in self.folds:
                if h != f:
                    self.eig[f, h] = np.linalg.eigh(tot - G[h])

    def predict(self, y):
        """Out-of-participant predictions {fold: (m,)} for targets y (n,)."""
        ys = {h: y[self.g == h] for h in self.folds}
        out = {}
        for f in self.folds:
            b = {h: R.T @ ys[h] for h, R in self.rows[f].items()}
            tot = sum(b.values()) - b[f]
            err = np.zeros(len(ALPHAS))
            for h in self.folds:
                if h != f:
                    w, V = self.eig[f, h]
                    W = V @ ((V.T @ (tot - b[h]))[:, None] / (w[:, None] + ALPHAS))       # (p, n_alpha)
                    err += ((self.rows[f][h] @ W - ys[h][:, None]) ** 2).sum(0)
            w, V = self.eig[f, f]
            out[f] = self.test[f] @ (V @ ((V.T @ tot) / (w + ALPHAS[err.argmin()])))
        return out


# ---------------------------------------------------------------- probes
def fold_of(p):
    return (int(p) - 1) // 3 + 1


def prepare(X, rows, zgroup, st, cov):
    """Window features -> z-scored per zgroup, centred within stratum, covariates partialled out."""
    Z = centre_by(zscore_by(X[rows].reshape(rows.sum(), -1), zgroup[rows]), st[rows])
    return Z if cov is None else partial_out(Z, centre_by(cov[rows], st[rows]), zgroup[rows])


def across(F, y, rows, pid, zgroup, st, cov=None):
    """Across-participant probe. F: (N,p) window features or {fold: (N,p)}; y (N,) target;
    rows (N,) bool; pid, zgroup, st (N,); cov (N,k) covariates regressed out of the features
    within stratum, per zgroup. Returns {participant: r}."""
    g, s = pid[rows], st[rows]
    yc = centre_by(y[rows, None].astype(float), s)[:, 0]
    prep = lambda X: prepare(X, rows, zgroup, st, cov)
    if isinstance(F, dict):
        Zf = {f: prep(X) for f, X in F.items()}
        Z = {p: Zf[fold_of(p)] for p in np.unique(g)}
    else:
        Z = dict.fromkeys(np.unique(g), prep(F))
    pred = LOPORidge(Z, g).predict(yc)
    return {int(p): within_r(pred[p], yc[g == p], s[g == p]) for p in pred}


def within(F, y, rows, pid, block, zgroup, st, cov=None):
    """Within-participant probe: leave one block out, alpha by an inner leave-one-block-out loop
    on the other blocks. Returns {participant: r} over the held-out predictions; participants
    with fewer than three blocks in rows are left out."""
    out = {}
    for p in np.unique(pid[rows]):
        m = rows & (pid == p)
        X = F[fold_of(p)] if isinstance(F, dict) else F
        s, b = st[m], block[m]
        if len(np.unique(b)) < 3:                                # too few blocks left to cross-validate
            continue
        Z, yc = prepare(X, m, zgroup, st, cov), centre_by(y[m, None].astype(float), s)[:, 0]

        def fit(tr):                                             # (p, n_alpha) ridge path
            w, V = np.linalg.eigh(Z[tr].T @ Z[tr])
            return V @ ((V.T @ (Z[tr].T @ yc[tr]))[:, None] / (w[:, None] + ALPHAS))
        pred = np.zeros(len(yc))
        for k in np.unique(b):
            err = sum(((Z[b == j] @ fit((b != k) & (b != j)) - yc[b == j, None]) ** 2).sum(0) for j in np.unique(b) if j != k)
            pred[b == k] = Z[b == k] @ fit(b != k)[:, err.argmin()]
        out[int(p)] = within_r(pred, yc, s)
    return out


def load_emb(seed):
    """{fold: npz} for one seed."""
    return {int(os.path.basename(p)[4:].split("_")[0]): np.load(p) for p in sorted(glob.glob(os.path.join(RES, f"emb/fold*_seed{seed}.npz")))}


def main():
    Fz = np.load(os.path.join(RES, "features.npz"))
    nw = Fz["valid"].shape[1]
    rep = lambda a: np.repeat(a, nw)
    pid, ses, trial, take = rep(Fz["pid"]), rep(Fz["session"]), rep(Fz["trial"]), rep(np.arange(len(Fz["pid"])))
    valid, prog, bounce = Fz["valid"].ravel(), Fz["progress"].ravel(), Fz["bounce"].ravel()
    flat = lambda a: a.reshape(len(pid), -1).astype(float)
    NF = fold_of(pid.max())
    two = np.isin(pid, np.unique(pid[ses == 2]))                # participants with both sessions
    block, ps = (trial - 1) // 4, pid * 10 + ses

    perf = np.stack([prog, flat(Fz["score"])[:, 0]], 1)         # regressed out within stratum

    def analyses(F, st_width=BIN, ok=valid, stratify=True):
        cov = perf if stratify else None
        st_s = strata(pid, 0, prog, bounce, st_width) if stratify else pid
        st_t = strata(pid, ses, prog, bounce, st_width) if stratify else ps
        mid = (trial >= 5) & (trial <= 16)
        return dict(
            S=across(F, np.where(ses == 2, 1., -1.), ok & two & mid, pid, pid, st_s, cov),
            A=across(F, trial, ok & (ses == 1), pid, ps, st_t, cov),
            B=within(F, trial, ok & (ses == 1), pid, block, ps, st_t, cov),
            C=within(F, trial, ok & (ses == 2), pid, block, ps, st_t, cov),
            D=across(F, prog, ok, pid, ps, take))

    sc = flat(Fz["score"])[:, 0]                                # control: performance incl. nonlinear terms
    feats = {"performance": np.stack([sc, prog, bounce.astype(float), sc ** 2, prog ** 2, sc * prog], 1),
             "speed": flat(Fz["speed"]), "pca": {f: flat(Fz[f"pca_{f}"]) for f in range(1, NF + 1)}}
    seeds = [s for s in range(10) if len(load_emb(s)) == NF]
    print("seeds with all folds:", seeds, flush=True)
    out = dict(seeds=seeds, main={}, layers={}, robust={})
    for k, F in feats.items():
        out["main"][k] = analyses(F)
        out["robust"][k] = {"no filled": analyses(F, ok=valid & (Fz["filled"].ravel() <= .5)),
                            "bin 0.8": analyses(F, st_width=2 * BIN), "unstratified": analyses(F, stratify=False)}
        print(k, "done", flush=True)
    for seed in seeds:
        E = load_emb(seed)
        L = E[1]["ssl"].shape[2]
        for kind in ("rand", "ssl"):
            for l in range(L):
                F = {f: flat(E[f][kind][:, :, l]) for f in E}
                res = analyses(F)
                out["layers"].setdefault(f"{kind} L{l}", []).append({k: res[k] for k in "SAD"})
                if l == L - 1:                                  # headline layer, fixed in advance
                    out["main"].setdefault(kind, []).append(res)
                    out["robust"].setdefault(kind, []).append(
                        {"no filled": analyses(F, ok=valid & (Fz["filled"].ravel() <= .5)),
                         "bin 0.8": analyses(F, st_width=2 * BIN), "unstratified": analyses(F, stratify=False)})
            print(f"seed {seed} {kind} done", flush=True)
    json.dump(out, open(os.path.join(RES, "probes.json"), "w"))
    mean = lambda r: np.mean(list(r.values()))
    for name, table in (("main", out["main"]), *((f"robust: {v}", {k: (r[v] if isinstance(r, dict) else [x[v] for x in r]) for k, r in out["robust"].items()})
                                                 for v in ("no filled", "bin 0.8", "unstratified"))):
        print(f"\n{name}: mean r over participants (one-sided sign-flip p)\n{'':14s}" + "".join(f"{a:>16s}" for a in "SABCD"))
        for k, r in table.items():
            per = r if isinstance(r, dict) else {a: {p: np.mean([x[a][p] for x in r]) for p in r[0][a]} for a in "SABCD"}
            print(f"{k:14s}" + "".join(f"{mean(per[a]):9.3f} ({signflip_p(list(per[a].values())):.3f})" for a in "SABCD"))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        rng = np.random.default_rng(0)
        P, T, W = 6, 20, 29
        pid, trial = np.repeat(np.arange(1, P + 1), T * W), np.tile(np.repeat(np.arange(1, T + 1), W), P)
        N = len(pid)
        perf = rng.normal(size=N) + .15 * trial                       # performance rises with practice
        st = strata(pid, 0, perf - perf.min(), False, .4)
        rows, block = np.ones(N, bool), (trial - 1) // 4
        noise = lambda: rng.normal(size=(N, 4))
        only_perf = np.c_[perf, noise()]                              # encodes performance only
        practice = np.c_[trial + 3 * rng.normal(size=N), noise()]     # encodes practice, shared direction
        d = rng.normal(size=(P, 5)); d -= d.mean(0)
        individual = rng.normal(size=(N, 5)) + .3 * trial[:, None] * d[pid - 1]   # individual directions
        m = lambda r: np.mean(list(r.values()))
        assert m(across(only_perf, trial, rows, pid, pid, pid)) > .3              # unstratified: decodable
        assert abs(m(across(only_perf, trial, rows, pid, pid, st))) < .08         # stratified: gone
        nl = np.c_[perf, perf ** 2]
        assert abs(m(across(nl, trial, rows, pid, pid, st, perf[:, None]))) < .05  # + partialled out
        assert m(across(practice, trial, rows, pid, pid, st, perf[:, None])) > .5
        assert m(across(practice, trial, rows, pid, pid, st)) > .5
        assert m(across(individual, trial, rows, pid, pid, st)) < .2
        assert m(within(individual, trial, rows, pid, block, pid, st)) > .5
        assert abs(m(within(only_perf, trial, rows, pid, block, pid, st))) < .1
        assert signflip_p([1] * 7) < .01 and signflip_p([1, -1, 1, -1, .1, -.1]) > .3
        print("ok")
    else:
        main()
