# practice-probe

Course project, Advanced Deep Learning (Tilburg): does a transformer pretrained by masked-motion
prediction on upper-body motion capture encode how far into practice a movement is, at matched
task performance? This repository holds the code for the pretraining, the probes and the post hoc
analyses that the paper reports.

## Availability of code and data

The MATCH code (`src/ballboard`, which loads and scores the takes and applies the level correction) and the
recordings (`data/MATCH Control group`) are not publicly available. Both can be shared on request via
m.s.kohler@tilburguniversity.edu. `code/preprocess.py` and `code/tilt_ablation.py` read them through `MATCH_DIR`
(see Setup), so the pipeline cannot be started from the raw data without them.

## Setup

```sh
pip install -r requirements.txt
# macOS 14: torch 2.15 crashes on MPS (unrecognized selector MPSNDArray initWithBuffer);
# torch 2.9.1 works there:  pip install torch==2.9.1
export MATCH_DIR=/path/to/MATCH     # the MATCH repo: src/ballboard and data/MATCH Control group (not public, see above)
```

## Steps

```sh
cd code
python preprocess.py       # 917 raw takes of the 23 participants with two sessions -> ../data/all.npz
sh ../run_all.sh           # 24 pretraining runs (8 folds x 3 seeds) -> ../results/emb/ (one run: python mamp.py FOLD SEED)
python features.py         # labels and baseline features -> ../results/features.npz
python probe.py            # planned probes (analyses S, A-D, layers, robustness) -> ../results/probes.json
```

Post hoc analyses (they need the steps above):

```sh
python posture.py          # mean-posture baseline -> ../results/posture.json
python tilt_ablation.py    # the same probes on the unlevelled markers -> ../results/tilt.json (needs MATCH_DIR)
python explore_nonlinear.py   # random-Fourier-feature and MLP probes -> ../results/explore/nonlinear.{json,md}
python explore_encodings.py   # CKA, layer profile, feature combinations -> ../results/explore/encodings.{json,md} (after posture.py)
```

Self-checks: `python preprocess.py test`, `python mamp.py test`, `python features.py test`, `python probe.py test`.
