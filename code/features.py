"""Labels and baseline features per 4-s window -> ../results/features.npz (reads only all.npz).

Per window (take, 30 non-overlapping windows):
  progress   |net angle the ball travels around the board centre| (rad)
  bounce     any edge bounce in the window
  score      gate hits - 0.5 * edge bounces
  valid      usable for probes: not the first window of a take (the ball starts on the centre
             marker) and the ball tracked in at least 95% of the window's frames
  filled     largest fraction of reconstructed frames over the 27 markers
  speed      mean speed of each of the 27 markers (m/s)
  pca_F      std of the scores of the 10 leading principal movements and of their rates; PCA fit
             on window-centred body-frame positions of fold F's training participants

    python features.py          # all takes; also prints the performance overlap for analysis S
    python features.py test     # self-check of progress on a synthetic ball track
"""
import os, sys

import numpy as np
import torch

from mamp import DATA, FPS, WIN, body_frame, held_out, n_folds

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "../results/features.npz")
BIN = 0.4                                   # rad, width of a progress bin (performance stratum)


def progress(ball, nw):
    """ball (n,T,2) board-frame cm with NaN gaps -> (n,nw) |net angle travelled| per window (rad).
    Gaps are bridged linearly; the direction of travel does not matter."""
    xy, t = ball.astype(float).copy(), np.arange(ball.shape[1])
    for a in xy:
        g = np.isnan(a[:, 0])
        if g.any() and not g.all():
            for c in range(2):
                a[g, c] = np.interp(t[g], t[~g], a[~g, c])
    ang = np.unwrap(np.arctan2(xy[..., 0], xy[..., 1]), axis=1)
    step = np.diff(ang, axis=1, prepend=ang[:, :1])
    return np.abs(step.reshape(len(xy), nw, -1).sum(-1))


def strata(pid, group, prog, bounce, width=BIN):
    """Integer performance stratum per window: same participant, same group (e.g. session, or 0
    to pool), same progress bin, same bounce flag. All arguments broadcast to one shape."""
    pid, group, prog, bounce = np.broadcast_arrays(pid, group, prog, bounce)
    return ((pid * 10 + group) * 1000 + np.floor(prog / width).astype(int)) * 2 + bounce


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        t = np.linspace(0, 4 * np.pi, 3600)                 # two laps in one take, then reversed
        ball = 25 * np.stack([np.sin(t), np.cos(t)], -1)[None]
        ball = np.concatenate([ball, ball[:, ::-1]])
        ball[0, 500:530] = np.nan                           # a gap must not change the total
        p = progress(ball, 30)
        assert np.allclose(p.sum(1), 4 * np.pi, atol=.02) and np.allclose(p[0], p[1][::-1], atol=.02), p.sum(1)
        s = strata(np.array([1, 1, 2]), 0, np.array([.1, .5, .1]), np.array([False, False, False]))
        assert len(set(s)) == 3
        print("ok")
        sys.exit()

    D = np.load(DATA)
    X, pid, session, trial = D["X"], D["pid"], D["session"], D["trial"]
    n, nw = len(X), X.shape[1] // WIN
    hits, bounces = (D[k].reshape(n, nw, WIN).sum(-1) for k in ("hits", "bounces"))
    tracked = 1 - np.isnan(D["ball"][..., 0]).reshape(n, nw, WIN).mean(-1)
    out = dict(pid=pid, session=session, trial=trial, progress=progress(D["ball"], nw), bounce=bounces > 0,
               score=hits - .5 * bounces, valid=(np.arange(nw) > 0) & (tracked >= .95), filled=D["filled"].max(-1))
    win = X.reshape(n, nw, WIN, 27, 3)
    out["speed"] = (np.linalg.norm(np.diff(win, axis=2), axis=-1).mean(2) * FPS / 1000).astype(np.float32)
    Bw = np.concatenate([body_frame(torch.tensor(w)).numpy().reshape(nw, WIN, 81) for w in win]).reshape(n, nw, WIN, 81)
    Bw -= Bw.mean(2, keepdims=True)                                             # window-centred
    gram = np.stack([b.reshape(-1, 81).T.astype(float) @ b.reshape(-1, 81) for b in Bw])   # per take
    for fold in range(1, n_folds(pid) + 1):
        V = np.linalg.eigh(gram[~held_out(pid, fold)].sum(0))[1][:, ::-1][:, :10].astype(np.float32)
        W = Bw @ V                                                              # (n,nw,WIN,10)
        out[f"pca_{fold}"] = np.concatenate([W.std(2), np.diff(W, axis=2).std(2) * FPS], -1)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, **out)
    v = out["valid"]
    print(f"saved {OUT}: {n} takes, valid windows {v.mean():.1%}, with a marker > 50% filled {(out['filled'][v] > .5).mean():.1%}")

    # overlap check for analysis S: trials 5-16 of both sessions, strata pooled over sessions.
    # A window can be compared only if its stratum holds windows of both sessions.
    P, S, T = (np.repeat(a[:, None], nw, 1) for a in (pid, session, trial))
    both = [p for p in np.unique(pid) if (session[pid == p] == 2).any()]
    for width in (BIN, 2 * BIN):
        st = strata(P, 0, out["progress"], out["bounce"], width)
        rows = []
        for p in both:
            m = v & (P == p) & (T >= 5) & (T <= 16)
            s1, s2 = np.unique(st[m & (S == 1)]), np.unique(st[m & (S == 2)])
            ok = np.isin(st[m], np.intersect1d(s1, s2))
            pairs = sum(min((st[m & (S == 1)] == k).sum(), (st[m & (S == 2)] == k).sum()) for k in np.intersect1d(s1, s2))
            rows.append((p, m.sum(), ok.mean(), pairs))
        print(f"bin {width} rad: windows in a stratum shared by both sessions, per participant "
              f"(participant: share, matched pairs)")
        print("  " + "  ".join(f"P{p}: {o:.0%}, {k}" for p, _, o, k in rows))
        print(f"  median share {np.median([r[2] for r in rows]):.0%}, minimum {min(r[2] for r in rows):.0%}, "
              f"fewest matched pairs {min(r[3] for r in rows)}")
