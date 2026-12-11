"""Masked-motion pretraining (after MAMP, Mao et al. 2023) on 4-s windows of 27 upper-body markers.

One token per marker per 0.5-s patch (27 x 8 = 216 tokens per window). The encoder sees the
10% unmasked tokens; a light decoder predicts the frame-to-frame motion of the masked ones.
Masking is motion-aware: tokens that move more are more likely to be masked.

    python mamp.py FOLD SEED     # pretrain without the participants of FOLD (1..8), embed
                                 # every take -> ../results/emb/fold{FOLD}_seed{SEED}.npz (+ log)
    python mamp.py reembed FOLD SEED   # recompute embeddings on CPU from the saved weights
    python mamp.py test          # shape/masking self-check on random data

Fold f holds out participants 3f-2, 3f-1, 3f (both sessions); all others are the training set.
With ids up to 24 that is 8 folds (id 23 has no second session and is not in the data).
"""
import json, math, os, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "../results/emb")
DATA = os.path.join(HERE, "../data/all.npz")
FPS, WIN, PATCH = 30, 120, 15                     # 30 Hz, 4-s windows, 0.5-s patches
N_MARK, N_PATCH = 27, WIN // PATCH
PELVIS = slice(9, 13)                             # LASI RASI LPSI RPSI (preprocess.MARKERS order)
CFG = dict(d=128, layers=4, heads=4, dec_layers=2, mask=0.9, tau=0.75,
           steps=6000, batch=256, lr=1e-3, wd=0.05, warmup=300)


def body_frame(W):
    """(B,T,27,3) mm -> metres, window-mean pelvis centre at the origin, mean heading along +x.

    Heading = horizontal direction from the posterior to the anterior pelvis markers, so
    where a participant stands and which way they face drop out; all motion within the
    window (including pelvis sway and trunk rotation) stays.
    """
    pel = W[:, :, PELVIS]
    c = pel.mean((1, 2), keepdim=True)
    fwd = (pel[:, :, :2].mean(2) - pel[:, :, 2:].mean(2)).mean(1)               # (B,3)
    th = torch.atan2(fwd[:, 1], fwd[:, 0])
    cos, sin = torch.cos(th)[:, None, None], torch.sin(th)[:, None, None]
    Y = (W - c) / 1000
    x, y = Y[..., 0], Y[..., 1]
    return torch.stack([cos * x + sin * y, -sin * x + cos * y, Y[..., 2]], -1)


def tokenise(W, vel_std):
    """(B,T+1,27,3) mm -> tokens (B,216,90) [positions m, motion / vel_std] and motion targets
    (B,216,45). Token index = marker * 8 + patch."""
    Y = body_frame(W)
    V = (Y[:, 1:] - Y[:, :-1]) / vel_std                                         # (B,T,27,3)
    Y = Y[:, 1:]
    B = len(W)
    tok = lambda A: A.reshape(B, N_PATCH, PATCH, N_MARK, 3).permute(0, 3, 1, 2, 4).reshape(B, N_MARK * N_PATCH, -1)
    return torch.cat([tok(Y), tok(V)], -1), tok(V)


def motion_mask(V, ratio, tau, gen=None):
    """Motion-aware masking (MAMP): sample masked tokens without replacement with probability
    softmax(I / tau), I = per-sample z-scored mean motion magnitude of a token. True = masked."""
    I = V.reshape(*V.shape[:2], PATCH, 3).norm(dim=-1).mean(-1)
    I = (I - I.mean(1, keepdim=True)) / (I.std(1, keepdim=True) + 1e-6)
    g = -torch.log(-torch.log(torch.rand(I.shape, generator=gen, device=I.device).clamp_min(1e-9)))
    keys = I / tau + g                                                           # Gumbel top-k
    n = int(round(ratio * I.shape[1]))
    idx = keys.topk(n, dim=1).indices
    return torch.zeros_like(I, dtype=torch.bool).scatter_(1, idx, True)


class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__()
        s.n1, s.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.att = nn.MultiheadAttention(d, h, batch_first=True)
        s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(s, x):
        h = s.n1(x)
        x = x + s.att(h, h, h, need_weights=False)[0]
        return x + s.mlp(s.n2(x))


class MAMP(nn.Module):
    def __init__(s, d, layers, heads, dec_layers, **_):
        super().__init__()
        s.embed = nn.Linear(2 * PATCH * 3, d)
        s.pos = nn.Parameter(torch.randn(N_MARK, 1, d) * .02)                 # which marker
        s.time = nn.Parameter(torch.randn(1, N_PATCH, d) * .02)               # which patch
        s.enc = nn.ModuleList(Block(d, heads) for _ in range(layers))
        s.norm = nn.LayerNorm(d)
        s.dec_in = nn.Linear(d, d)
        s.mask_tok = nn.Parameter(torch.zeros(1, 1, d))
        s.dpos = nn.Parameter(torch.randn(N_MARK, 1, d) * .02)
        s.dtime = nn.Parameter(torch.randn(1, N_PATCH, d) * .02)
        s.dec = nn.ModuleList(Block(d, heads) for _ in range(dec_layers))
        s.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, PATCH * 3))

    def pe(s, a, b):
        return (a + b).reshape(1, N_MARK * N_PATCH, -1)

    def encode(s, x, keep=None):
        """x (B,216,90); keep (B,216) bool of visible tokens (same count per row) or None.
        Returns the list of layer outputs (layer 0 = embedding), each (B,n_visible,d)."""
        h = s.embed(x) + s.pe(s.pos, s.time)
        if keep is not None:
            h = h[keep].reshape(len(x), -1, h.shape[-1])
        hs = [h]
        for blk in s.enc:
            hs.append(blk(hs[-1]))
        hs[-1] = s.norm(hs[-1])
        return hs

    def forward(s, x, mask):
        h = s.dec_in(s.encode(x, ~mask)[-1])
        full = s.mask_tok.expand(len(x), mask.shape[1], -1).clone()
        full[~mask] = h.reshape(-1, h.shape[-1])
        full = full + s.pe(s.dpos, s.dtime)
        for blk in s.dec:
            full = blk(full)
        return s.head(full)


def windows(X, rng, n, start=None):
    """n random 121-frame crops (or the fixed starts given) from X (trials,3600,27,3)."""
    i = rng.integers(len(X), size=n) if start is None else start[0]
    t = rng.integers(X.shape[1] - WIN, size=n) if start is None else start[1]
    return np.stack([X[a, b:b + WIN + 1] for a, b in zip(i, t)])


def held_out(pid, fold):
    """Mask of the takes of fold's held-out participants (ids 3f-2..3f; fewer if an id is absent)."""
    return (pid - 1) // 3 + 1 == fold


def n_folds(pid):
    return int((np.max(pid) - 1) // 3 + 1)


@torch.no_grad()
def embed(model, X, vel_std, dev):
    """Mean-pooled per-layer embeddings of the 30 non-overlapping windows of every trial:
    (trials, 30, layers+1, d)."""
    model.eval()
    out = []
    for x in X:
        # window w covers frames 120w..120w+119; its first motion sample needs frame 120w-1,
        # so the first window repeats frame 0 (zero motion at t=0)
        W = np.stack([x[max(s - 1, 0):s + WIN] if s else np.concatenate([x[:1], x[:WIN]]) for s in range(0, x.shape[0] - WIN + 1, WIN)])
        tok, _ = tokenise(torch.tensor(W, device=dev), vel_std)
        hs = model.encode(tok)
        out.append(torch.stack([h.mean(1) for h in hs], 1).cpu().numpy())
    return np.stack(out)


def run(fold, seed):
    torch.manual_seed(seed)
    dev = torch.device(os.environ.get("MAMP_DEVICE", "mps" if torch.backends.mps.is_available() else "cpu"))
    torch.set_num_threads(int(os.environ.get("MAMP_THREADS", 4)))
    D = np.load(DATA)
    X, pid = D["X"], D["pid"]
    tr, te = X[~held_out(pid, fold)], X[held_out(pid, fold)]
    vel_std = tokenise(torch.tensor(windows(tr, np.random.default_rng(1), 4000)), 1.0)[1].std().item()  # m/frame
    model = MAMP(**CFG).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["wd"], betas=(.9, .95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / CFG["warmup"]) *
                                              .5 * (1 + math.cos(math.pi * min(s / CFG["steps"], 1))))
    rng = np.random.default_rng(seed)
    vrng = np.random.default_rng(0)                     # fixed held-out windows + masks for validation
    vW = torch.tensor(windows(te, vrng, 512), device=dev)
    vtok, vV = tokenise(vW, vel_std)
    vgen = torch.Generator(device=dev).manual_seed(0)
    vmask = motion_mask(vV, CFG["mask"], CFG["tau"], vgen)
    log, t0 = [], time.time()
    for step in range(CFG["steps"] + 1):
        if step % 250 == 0:
            model.eval()
            with torch.no_grad():
                pred = model(vtok, vmask)
                val = F.mse_loss(pred[vmask], vV[vmask]).item()
                base = vV[vmask].pow(2).mean().item()                            # predict zero motion
            log.append(dict(step=step, val=val, val_zero=base, train=float(np.mean(tl)) if step else None,
                            sec=round(time.time() - t0)))
            print(f"fold {fold} seed {seed} step {step:5d} train {log[-1]['train']} val {val:.4f} "
                  f"(zero-motion {base:.4f}) {time.time() - t0:.0f}s", flush=True)
            tl = []
            model.train()
        if step == CFG["steps"]:
            break
        tok, V = tokenise(torch.tensor(windows(tr, rng, CFG["batch"]), device=dev), vel_std)
        mask = motion_mask(V, CFG["mask"], CFG["tau"])
        loss = F.mse_loss(model(tok, mask)[mask], V[mask])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        tl.append(loss.item())
    os.makedirs(OUT, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(OUT, f"fold{fold}_seed{seed}.pt"))
    json.dump(dict(cfg=CFG, vel_std=vel_std, log=log), open(os.path.join(OUT, f"fold{fold}_seed{seed}.json"), "w"), indent=1)
    reembed(fold, seed)


def masked_mse(model, X, vel_std):
    """Masked-motion MSE of model on 512 fixed windows of the takes X, and of predicting zero motion."""
    vtok, vV = tokenise(torch.tensor(windows(X, np.random.default_rng(0), 512)), vel_std)
    vmask = motion_mask(vV, CFG["mask"], CFG["tau"], torch.Generator().manual_seed(0))
    with torch.no_grad():
        return F.mse_loss(model(vtok, vmask)[vmask], vV[vmask]).item(), vV[vmask].pow(2).mean().item()


def reembed(fold, seed):
    """Embeddings and final masked-motion error (held-out and training participants) on CPU from
    the saved weights.

    MPS evaluation occasionally glitched (a held-out error spike at a learning rate of ~1e-6
    that the saved weights do not reproduce), so everything downstream is computed on CPU,
    which is deterministic. The untrained control is rebuilt from the same seed.
    """
    dev = torch.device("cpu")
    D = np.load(DATA)
    X, pid = D["X"], D["pid"]
    meta = json.load(open(os.path.join(OUT, f"fold{fold}_seed{seed}.json")))
    vel_std = meta["vel_std"]
    torch.manual_seed(seed)
    rand = MAMP(**CFG)                                                # same init as the trained model
    model = MAMP(**CFG)
    model.load_state_dict(torch.load(os.path.join(OUT, f"fold{fold}_seed{seed}.pt"), map_location=dev))
    model.eval()
    meta["val_final_cpu"], meta["val_zero_cpu"] = masked_mse(model, X[held_out(pid, fold)], vel_std)
    meta["train_final_cpu"], meta["train_zero_cpu"] = masked_mse(model, X[~held_out(pid, fold)], vel_std)
    res = dict(ssl=embed(model, X, vel_std, dev), rand=embed(rand, X, vel_std, dev))
    np.savez_compressed(os.path.join(OUT, f"fold{fold}_seed{seed}.npz"), **{k: v.astype(np.float16) for k, v in res.items()})
    json.dump(meta, open(os.path.join(OUT, f"fold{fold}_seed{seed}.json"), "w"), indent=1)
    print(f"fold {fold} seed {seed}: masked-motion MSE held-out {meta['val_final_cpu']:.4f} (zero motion {meta['val_zero_cpu']:.4f}), "
          f"training participants {meta['train_final_cpu']:.4f} (zero motion {meta['train_zero_cpu']:.4f})")


if __name__ == "__main__":
    if sys.argv[1] == "test":
        W = torch.randn(4, WIN + 1, N_MARK, 3) * 50 + 1000
        tok, V = tokenise(W, 1.0)
        assert tok.shape == (4, 216, 90) and V.shape == (4, 216, 45)
        # token (marker m, patch p) holds frames 15p..15p+14 of marker m
        Y = body_frame(W)
        assert torch.allclose(tok[1, 5 * 8 + 3, :45].reshape(15, 3), Y[1, 1 + 45:1 + 60, 5])
        m = motion_mask(V, .9, .75)
        assert (m.sum(1) == round(.9 * 216)).all()
        net = MAMP(**CFG)
        assert net(tok, m).shape == (4, 216, 45)
        assert len(net.encode(tok)) == CFG["layers"] + 1
        E = embed(net, W[:2, :WIN].repeat(1, 2, 1, 1).numpy(), 1.0, torch.device("cpu"))
        assert E.shape == (2, 2, CFG["layers"] + 1, CFG["d"]), E.shape
        pid = np.repeat(np.arange(1, 22), 2)
        assert [sorted(set(pid[held_out(pid, f)])) for f in (1, 7)] == [[1, 2, 3], [19, 20, 21]]
        assert n_folds(pid) == 7 and sum(held_out(pid, f).sum() for f in range(1, 8)) == len(pid)
        print("ok")
    elif sys.argv[1] == "reembed":
        reembed(int(sys.argv[2]), int(sys.argv[3]))
    else:
        run(int(sys.argv[1]), int(sys.argv[2]))
