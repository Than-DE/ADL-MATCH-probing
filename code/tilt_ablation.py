"""Post hoc: how much of the session signal is the tilt of the recording frame?

The MATCH loader rotates every take onto its session's measured vertical (levels.csv). That
rotation is rigid and constant per session, so the unlevelled recording is recovered exactly from
data/all.npz by rotating back. Posture, PCA amplitudes and the embeddings of the SAME 24 models are
recomputed on the unlevelled markers and sent through the planned probes S and A. Everything else
(windows, strata, labels, probe) is identical; marker speed is invariant to the rotation.

    python tilt_ablation.py      # -> ../results/tilt.json (unlevelled; the levelled values are in probes.json)
"""
import json, os, sys

import numpy as np
import pandas as pd
import torch

from features import strata
from mamp import CFG, DATA, FPS, MAMP, OUT as EMB, WIN, body_frame, embed, held_out, n_folds
from probe import RES, across

MATCH = os.environ["MATCH_DIR"]        # the MATCH repo (not public, see README)
sys.path.insert(0, os.path.join(MATCH, "src"))
from ballboard.board import level_rotation          # noqa: E402

if __name__ == "__main__":
    torch.set_num_threads(3)
    D, Fz = np.load(DATA), np.load(os.path.join(RES, "features.npz"))
    X, pid, session, trial = D["X"].copy(), D["pid"], D["session"], D["trial"]
    lev = pd.read_csv(os.path.join(MATCH, "src/ballboard/levels.csv"), index_col="session")
    for p, s in set(zip(pid, session)):
        R = level_rotation(lev.loc[f"BallBoard_P{p}_C_S{s}", ["x", "y", "z"]].to_numpy(float)).astype(np.float32)
        i = (pid == p) & (session == s)
        X[i] = X[i] @ R                              # levelled = raw @ R.T, so raw = levelled @ R

    n, nw = len(X), Fz["valid"].shape[1]
    rep = lambda a: np.repeat(a, nw)
    P, ses, tr = rep(pid), rep(session), rep(trial)
    ok, prog, bounce = Fz["valid"].ravel(), Fz["progress"].ravel(), Fz["bounce"].ravel()
    cov = np.stack([prog, Fz["score"].ravel()], 1)
    two, ps = np.isin(P, np.unique(P[ses == 2])), P * 10 + ses
    st_s, st_t = strata(P, 0, prog, bounce), strata(P, ses, prog, bounce)

    def SA(F):                                       # same calls as probe.main.analyses
        r = dict(S=across(F, np.where(ses == 2, 1., -1.), ok & two & (tr >= 5) & (tr <= 16), P, P, st_s, cov),
                 A=across(F, tr, ok & (ses == 1), P, ps, st_t, cov))
        return {a: {str(p): float(v) for p, v in d.items()} for a, d in r.items()}

    flat = lambda a: a.reshape(len(P), -1).astype(float)
    win = X.reshape(n, nw, WIN, 27, 3)
    Bw = np.concatenate([body_frame(torch.tensor(w)).numpy().reshape(nw, WIN, 81) for w in win]).reshape(n, nw, WIN, 81)
    out = {"posture": SA(flat(Bw.mean(2)))}
    Bw -= Bw.mean(2, keepdims=True)
    gram = np.stack([b.reshape(-1, 81).T.astype(float) @ b.reshape(-1, 81) for b in Bw])
    pca = {}
    for fold in range(1, n_folds(pid) + 1):          # as in features.py
        V = np.linalg.eigh(gram[~held_out(pid, fold)].sum(0))[1][:, ::-1][:, :10].astype(np.float32)
        W = Bw @ V
        pca[fold] = flat(np.concatenate([W.std(2), np.diff(W, axis=2).std(2) * FPS], -1))
    out["pca"] = SA(pca)
    del Bw, gram, pca
    mean = lambda r, a: np.mean(list(r[a].values()))
    print("posture", {a: round(mean(out["posture"], a), 3) for a in "SA"}, "pca", {a: round(mean(out["pca"], a), 3) for a in "SA"}, flush=True)

    dev = torch.device("cpu")
    for seed in range(3):
        E = {"ssl": {}, "rand": {}}
        for fold in range(1, n_folds(pid) + 1):
            vel_std = json.load(open(os.path.join(EMB, f"fold{fold}_seed{seed}.json")))["vel_std"]
            torch.manual_seed(seed)
            rand, model = MAMP(**CFG), MAMP(**CFG)   # as in mamp.reembed
            model.load_state_dict(torch.load(os.path.join(EMB, f"fold{fold}_seed{seed}.pt"), map_location=dev))
            for k, m in (("ssl", model), ("rand", rand)):
                E[k][fold] = embed(m, X, vel_std, dev)[:, :, [0, -1]]      # layer 0 and the final layer
            print(f"seed {seed} fold {fold} embedded", flush=True)
        for k in E:
            for j, l in enumerate(("L0", "L4")):
                out.setdefault(f"{k} {l}", []).append(SA({f: flat(e[:, :, j]) for f, e in E[k].items()}))
        json.dump(out, open(os.path.join(RES, "tilt.json"), "w"))
        print(f"seed {seed}:", {k: {a: round(mean(v[-1], a), 3) for a in "SA"} for k, v in out.items() if isinstance(v, list)}, flush=True)
