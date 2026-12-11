"""Post hoc mean-posture baseline: the mean body-frame position of each marker in a window (27 markers,
81 values) through the same probes as probe.main. Added after the planned results were seen.
Needs data/all.npz, results/features.npz -> ../results/posture.json (cached; delete it to recompute).

    python posture.py
"""
import json, os
import numpy as np
from probe import across, within, RES
from features import strata


def posture():
    """Mean posture of a window (27 markers relative to the pelvis, 81 values) through the same
    probes as probe.main. Post hoc: added after the planned results were seen."""
    path = os.path.join(RES, "posture.json")
    if os.path.exists(path):
        return json.load(open(path))
    import torch
    from mamp import body_frame, WIN, DATA
    Fz, X = np.load(os.path.join(RES, "features.npz")), np.load(DATA)["X"]
    nw = Fz["valid"].shape[1]
    F = np.concatenate([body_frame(torch.tensor(w)).mean(1).reshape(nw, 81).numpy()
                        for w in X[:, :nw * WIN].reshape(len(X), nw, WIN, 27, 3)]).astype(float)
    rep = lambda a: np.repeat(a, nw)
    pid, ses, trial, take = rep(Fz["pid"]), rep(Fz["session"]), rep(Fz["trial"]), rep(np.arange(len(X)))
    ok, prog, bounce = Fz["valid"].ravel(), Fz["progress"].ravel(), Fz["bounce"].ravel()
    cov = np.stack([prog, Fz["score"].ravel()], 1)
    two, block, ps = np.isin(pid, np.unique(pid[ses == 2])), (trial - 1) // 4, pid * 10 + ses
    st_s, st_t = strata(pid, 0, prog, bounce), strata(pid, ses, prog, bounce)
    res = dict(                                                 # same calls as probe.main.analyses
        S=across(F, np.where(ses == 2, 1., -1.), ok & two & (trial >= 5) & (trial <= 16), pid, pid, st_s, cov),
        A=across(F, trial, ok & (ses == 1), pid, ps, st_t, cov),
        B=within(F, trial, ok & (ses == 1), pid, block, ps, st_t, cov),
        C=within(F, trial, ok & (ses == 2), pid, block, ps, st_t, cov),
        D=across(F, prog, ok, pid, ps, take))
    res = {a: {str(p): float(r) for p, r in v.items()} for a, v in res.items()}
    json.dump(res, open(path, "w"))
    return res


if __name__ == "__main__":
    R = posture()
    print({a: round(float(np.mean(list(v.values()))), 3) for a, v in R.items()})
