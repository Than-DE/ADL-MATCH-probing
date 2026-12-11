"""All takes of the MATCH control-group participants who did both sessions -> ../data/all.npz.

Per take: the 27 skeleton markers (mm, world frame) downsampled 60 -> 30 Hz, the ball in the
board frame (cm) and its score events (gate hits, edge bounces) on the 30 Hz clock. Board and
ball tracks and the scoring come from the MATCH repo's `ballboard` package; marker gaps are
filled here. The MATCH repo (code + raw data) is found via $MATCH_DIR.

    python preprocess.py            # writes ../data/all.npz, prints QC, checks ball_scores.csv
    python preprocess.py test       # self-check of the gap filling on synthetic data
"""
import glob, os, re, sys
from multiprocessing import Pool

import numpy as np
from scipy.signal import decimate

HERE = os.path.dirname(os.path.abspath(__file__))
MATCH = os.environ["MATCH_DIR"]        # the MATCH repo (not public, see README)
sys.path.insert(0, os.path.join(MATCH, "src"))
from ballboard.ball import edge_bounces, gate_hits          # noqa: E402
from ballboard.board import board_axes, to_board            # noqa: E402
from ballboard.board import R_BOARD                          # noqa: E402
from ballboard.load import START_CUT, fill_ball_start, load_take   # noqa: E402

DATA = os.path.join(MATCH, "data/MATCH Control group")
OUT = os.path.join(HERE, "../data/all.npz")
MARKERS = ["LFHD", "RFHD", "LBHD", "RBHD",                    # head
           "C7", "T10", "CLAV", "STRN", "RBAK",               # trunk
           "LASI", "RASI", "LPSI", "RPSI",                    # pelvis
           "LSHO", "LUPA", "LELB", "LFRM", "LWRA", "LWRB", "LFIN",   # left arm
           "RSHO", "RUPA", "RELB", "RFRM", "RWRA", "RWRB", "RFIN"]   # right arm
T60, FPS60 = 7200, 60                       # 120 s at 60 Hz (exports have 7201 frames)
CUT = int(START_CUT * FPS60)                # ball is scored from 2 s on, as in ball_scores.csv
WIN60 = 240                                 # 4-s window at 60 Hz
MIN_SEEN = 600                              # frames a marker must be seen to trust its own shape


def process(path):
    """One take -> skeleton (7200,27,3) mm with NaN gaps, ball xy (3600,2) cm, hits and bounces
    per 30 Hz frame (3600,), fraction of frames with the ball tracked after the start cut."""
    t, P, B, roles = load_take(path, t_start=0)
    B["ball"] = ball_track(t, P, B, roles)
    skel = next(n.split(":")[0] for n in P if n.endswith(":C7"))
    nan = np.full((len(t), 3), np.nan)                                       # marker absent in take
    X = np.stack([P.get(f"{skel}:{m}", nan) for m in MARKERS], axis=1)[:T60]
    u, v, _ = board_axes(B["centre"], B["nw"], B["ne"])
    xy = to_board(B["ball"], B["centre"], u, v)[:T60]
    hits, bounces = np.zeros(T60 // 2, int), np.zeros(T60 // 2, int)
    np.add.at(hits, (gate_hits(xy[CUT:])[:, 0] + CUT) // 2, 1)
    np.add.at(bounces, (edge_bounces(xy[CUT:]) + CUT) // 2, 1)
    return X.astype(np.float32), xy[::2].astype(np.float32), hits, bounces, 1 - np.isnan(xy[CUT:, 0]).mean()


def ball_track(t, P, B, roles):
    """The ball's world track (N,3) mm, rebuilt from the unlabeled markers load_take left over.

    load_take takes every leftover marker on the board as ball, longest first with ties in
    arbitrary order. Some takes contain a second unlabeled copy of a rim marker (P11 S1 T09: seen
    in all frames, 389 +- 0.3 mm from the centre), which then replaces the ball in some runs.
    Here leftovers that keep a constant distance to the centre marker (SD < 5 mm; the ball's is
    ~50 mm) are dropped first, and ties are broken by name.
    """
    board = {n for k in ("centre", "nw", "north", "ne") for n in roles[k]}
    dist = {n: np.linalg.norm(P[n] - B["centre"], axis=1) for n in P if ":" not in n and n not in board}
    cand = [n for n, d in dist.items() if np.isfinite(d).sum() and not (np.isfinite(d).sum() >= 60 and np.nanstd(d) < 5)]
    ball = np.full_like(B["centre"], np.nan)
    for n in sorted(cand, key=lambda n: (-np.isfinite(dist[n]).sum(), n)):
        use = (dist[n] < R_BOARD * 10) & np.isnan(ball[:, 0])
        ball[use] = P[n][use]
    B = dict(B, ball=ball)
    fill_ball_start(t, B)
    return B["ball"]


def fill_marker(X, k, ref):
    """Fill the NaN frames of marker k in X (N,27,3) in place; returns the reconstruction error.

    The three markers whose distance to k is most constant in ref (a take where k is seen; X
    itself unless k is (nearly) absent) act as a rigid body, and k's coordinates in their frame
    (board_axes) are taken from ref. Frames where a neighbour is hidden too are linearly
    interpolated. The error is the median distance (mm) between the rebuilt and the seen marker
    over ref's frames: how rigid the cluster really is.
    """
    ok = ~np.isnan(ref[:, :, 0])
    dot = lambda a, c: np.einsum("ij,ij->i", a, c)
    others = [j for j in range(X.shape[1]) if j != k and np.isnan(X[:, j, 0]).mean() < .01
              and (ok[:, k] & ok[:, j]).sum() >= MIN_SEEN]
    spread = [np.std(np.linalg.norm(ref[ok[:, k] & ok[:, j], k] - ref[ok[:, k] & ok[:, j], j], axis=1))
              for j in others]
    o, a, b = (others[i] for i in np.argsort(spread)[:3])
    full = ok[:, [k, o, a, b]].all(1)
    local = [np.mean(dot(ref[full, k] - ref[full, o], e)) for e in board_axes(ref[full, o], ref[full, a], ref[full, b])]
    rebuild = lambda Y: Y[:, o] + sum(c * e for c, e in zip(local, board_axes(Y[:, o], Y[:, a], Y[:, b])))
    err = np.median(np.linalg.norm(rebuild(ref[full]) - ref[full, k], axis=1))
    gap = np.isnan(X[:, k, 0])
    X[gap, k] = rebuild(X)[gap]
    gap, t = np.isnan(X[:, k, 0]), np.arange(len(X))
    for c in range(3):
        X[gap, k, c] = np.interp(t[gap], t[~gap], X[~gap, k, c])
    return err


def fill_all(X, group, log=print):
    """Fill every gap of every take in the list X (in place). group[i] identifies the participant
    and session of take i: a marker (nearly) absent from a take borrows its position relative to
    its neighbours from the take of the same group where it is seen most, never from another
    session (markers are re-applied between sessions). Returns the worst reconstruction error."""
    X0 = [x.copy() for x in X]
    seen = np.array([(~np.isnan(x[:, :, 0])).sum(0) for x in X0])           # (takes, 27)
    worst = 0
    for i, x in enumerate(X):
        for k in np.flatnonzero(np.isnan(x[:, :, 0]).any(0)):
            own = seen[i, k] >= MIN_SEEN
            if not own:                         # the few frames seen may be a mislabel: rebuild all
                x[:, k] = np.nan
            j = i if own else max(np.flatnonzero(np.array(group) == group[i]), key=lambda j: seen[j, k])
            assert seen[j, k] >= MIN_SEEN, f"marker {MARKERS[k]} never seen in group {group[i]}"
            err = fill_marker(x, k, X0[j])
            worst = max(worst, err)
            if not own or err > 20:
                log(f"take {i} {group[i]} {MARKERS[k]:5s} {'shape from another take, ' if not own else ''}rebuild error {err:.1f} mm")
    return worst


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        rng = np.random.default_rng(0)
        # a rigid cluster moving through space: every marker = rotation(t) @ offset + translation(t)
        T, t = 2000, np.linspace(0, 6, 2000)
        off = rng.normal(size=(27, 3)) * 100
        c, s = np.cos(t), np.sin(t)
        R = np.stack([np.stack([c, -s, 0 * t], -1), np.stack([s, c, 0 * t], -1), np.stack([0 * t, 0 * t, 1 + 0 * t], -1)], 1)
        truth = np.einsum("tij,kj->tki", R, off) + np.stack([100 * t, 50 * np.sin(3 * t), 0 * t], -1)[:, None]
        a, b = truth.copy(), truth.copy()
        a[300:900, 5] = np.nan                 # a gap, filled from the take's own frames
        b[:, 7] = np.nan                       # an absent marker, shape borrowed from take a
        X = [a, b]
        assert fill_all(X, ["g", "g"], log=lambda *_: None) < 1e-6
        assert np.abs(X[0] - truth).max() < 1e-6 and np.abs(X[1] - truth).max() < 1e-6
        print("ok")
        sys.exit()

    files = sorted(glob.glob(os.path.join(DATA, "BallBoard_P*_C_S*_T*.csv")),
                   key=lambda f: [int(v) for v in re.search(r"_P(\d+)_C_S(\d)_T(\d+)", f).groups()])
    ids = lambda fs: (np.array(v) for v in zip(*[[int(v) for v in re.search(r"_P(\d+)_C_S(\d)_T(\d+)", f).groups()] for f in fs]))
    pid, session, trial = ids(files)
    keep = np.isin(pid, np.unique(pid[session == 2]))            # only participants with a second session
    print(f"{len(files)} takes found; dropped (no session 2): P{sorted(set(pid[~keep]))}", flush=True)
    files = [f for f, k in zip(files, keep) if k]
    pid, session, trial = ids(files)
    print(f"{len(files)} takes, {len(np.unique(pid))} participants", flush=True)
    with Pool(int(os.environ.get("WORKERS", 8))) as pool:      # (ProcessPoolExecutor hung on 917 takes, Python 3.12)
        res = []
        for r in pool.imap(process, files, chunksize=4):
            res.append(r)
            if len(res) % 100 == 0:
                print(f"  {len(res)} takes read", flush=True)
    X = [r[0].astype(float) for r in res]
    miss = np.stack([np.isnan(x[:, :, 0]) for x in X])                       # (takes, 7200, 27)
    filled = miss.reshape(len(X), T60 // WIN60, WIN60, 27).mean(2).astype(np.float32)
    print(f"marker-frames missing before filling: {miss.mean():.3%}", flush=True)
    worst = fill_all(X, [f"P{p} S{s}" for p, s in zip(pid, session)])
    print(f"worst rebuild error {worst:.1f} mm")
    X30 = np.stack([decimate(x, 2, axis=0, zero_phase=True) for x in X]).astype(np.float32)
    assert not np.isnan(X30).any()
    hits, bounces = np.stack([r[2] for r in res]), np.stack([r[3] for r in res])
    for f, r in zip(files, res):
        if r[4] < .98:
            print(f"{os.path.basename(f)}: ball tracked {r[4]:.1%}")

    # sanity check against the MATCH repo's score table. That table predates the repo's
    # board-marker-height correction, so counts differ by a few events per take; scoring here
    # is the current ballboard code (identical to ballboard.load.load_ball + ball.score).
    import pandas as pd
    ref = pd.read_csv(os.path.join(MATCH, "analysis/ball-board/ball_scores.csv")).set_index("file")
    names = [os.path.basename(f) for f in files]
    both = [i for i, n in enumerate(names) if n in ref.index]
    d = np.array([(hits[i].sum(), bounces[i].sum()) for i in both]) - ref.loc[[names[i] for i in both], ["hits", "bounces"]].to_numpy()
    print(f"against ball_scores.csv ({len(both)} takes): identical {np.mean((d == 0).all(1)):.0%}, "
          f"max |difference| hits {np.abs(d[:, 0]).max()}, bounces {np.abs(d[:, 1]).max()}")
    assert np.abs(d).max() <= 5, [names[both[i]] for i in np.flatnonzero(np.abs(d).max(1) > 5)]

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez(OUT, X=X30, ball=np.stack([r[1] for r in res]), hits=hits, bounces=bounces, filled=filled,
             pid=pid, session=session, trial=trial, markers=np.array(MARKERS))
    print("saved", OUT, X30.shape)
