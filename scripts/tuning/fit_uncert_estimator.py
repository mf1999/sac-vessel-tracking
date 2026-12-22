"""
fit_uncert_estimator.py
-----------------------
Fits the model that gives the uncertainty of the ``uncert`` modification: it predicts the IoU of a detection with the GT
box of its vessel from the features of ``detector_uncertainty_lib`` (uncertainty = 1 - predicted IoU).

Rows of the fit: the detections of the train sequences. The history features come from a replay of the tracks of
TrackTrack without a modification (``LABELS``). The val sequences are only reported, and no test sequence is read.

Model selection: cross-validation on the train sequences, grouped by the source video
(``results/dataset_splits/source_clips.csv``). The candidates are the detector score (as it is, and after an isotonic
calibration), a logistic model, gradient-boosted trees and a small neural network. The selected model is fitted again on
all train detections. It is stored as numpy arrays, so the tracker needs no sklearn, and the script checks that the arrays
give the predictions of the fitted model.

The committed model, ``results/uncert/models/estimator_reid.npz``, belongs to the committed ``uncert`` tracks. It was fitted on
the tracks of an earlier configuration of TrackTrack, so a new fit gives another model. With a new model in the default
folder, each ``uncert`` configuration needs a new search and new tracks: use ``--out`` to keep the committed one.

    python scripts/tuning/fit_uncert_estimator.py --out local_data/uncert_fit

Outputs (in ``--out``, default results/uncert/models/):
    estimator_reid.npz
    estimator_reid_report.md, estimator_reid_reliability.png
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

from detector_uncertainty_lib import FEATURES  # noqa: E402
from uncert_features import MANIFEST, load_features  # noqa: E402

OUT = ROOT / "results" / "uncert" / "models"
LABELS = ("tracktrack__RFDETRLargeVesselMega__clipreid_sibenikreid418__unlocked",)
N_FOLDS = 8
SEED = 0


def clip_groups() -> dict[str, str]:
    """{seq: source clip}; a clip is (session, original clip), from results/dataset_splits/source_clips.csv."""
    with (ROOT / "results" / "dataset_splits" / "source_clips.csv").open(newline="") as fh:
        return {r["seq_name"]: f"{r['session']}/{r['source_clip']}" for r in csv.DictReader(fh)}


def load(role: str):
    groups = clip_groups()
    X, y, grp, lab = [], [], [], []
    for li, label in enumerate(LABELS):
        for seq, d in load_features(label, (role,)).items():
            X.append(d["X"])
            y.append(d["y"])
            grp += [groups[seq]] * len(d["y"])
            lab += [li] * len(d["y"])
    return (np.concatenate(X).astype(np.float64), np.concatenate(y), np.array(grp),
            np.array(lab), list(FEATURES))


# ── models (fit on X, y in [0, 1]; predict in [0, 1]) ─────────────────────────

class RawScore:
    name = "raw score"

    def fit(self, X, y, names):
        self.i = names.index("score")
        return self

    def predict(self, X):
        return np.clip(X[:, self.i], 0, 1)


class IsoScore(RawScore):
    name = "raw score, isotonic"

    def fit(self, X, y, names):
        from sklearn.isotonic import IsotonicRegression
        super().fit(X, y, names)
        self.iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(X[:, self.i], y)
        return self

    def predict(self, X):
        return self.iso.predict(X[:, self.i])


class Logistic:
    def __init__(self, C):
        self.C = C
        self.name = f"logistic C={C}"

    def fit(self, X, y, names):
        from sklearn.linear_model import LogisticRegression
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu) / self.sd
        # Soft labels: each row twice, as class 1 with weight y and class 0 with 1 - y.
        m = LogisticRegression(C=self.C, max_iter=2000)
        m.fit(np.vstack([Z, Z]), np.r_[np.ones(len(y)), np.zeros(len(y))], sample_weight=np.r_[y, 1 - y])
        self.w, self.b = m.coef_[0], float(m.intercept_[0])
        return self

    def predict(self, X):
        return 1 / (1 + np.exp(-(((X - self.mu) / self.sd) @ self.w + self.b)))

    def export(self):
        return dict(kind="logistic", mu=self.mu, sd=self.sd, W1=self.w[:, None], b1=np.array([self.b]))


class Trees:
    def __init__(self, depth, n):
        self.depth, self.n = depth, n
        self.name = f"boosted trees depth={depth} n={n}"

    def fit(self, X, y, names):
        from sklearn.ensemble import HistGradientBoostingRegressor
        self.m = HistGradientBoostingRegressor(max_depth=self.depth, max_iter=self.n, learning_rate=0.05,
                                               random_state=SEED).fit(X, y)
        return self

    def predict(self, X):
        return np.clip(self.m.predict(X), 0, 1)

    def export(self):
        """All trees as padded node arrays, for detector_uncertainty_lib.Estimator."""
        trees = [pred[0].nodes for pred in self.m._predictors]
        n = max(len(t) for t in trees)
        feat = np.zeros((len(trees), n), dtype=np.int64)
        thr = np.zeros((len(trees), n))
        left = np.zeros((len(trees), n), dtype=np.int64)
        right = np.zeros((len(trees), n), dtype=np.int64)
        leaf = np.ones((len(trees), n), dtype=bool)
        value = np.zeros((len(trees), n))
        for i, t in enumerate(trees):
            k = len(t)
            feat[i, :k], thr[i, :k] = t["feature_idx"], t["num_threshold"]
            left[i, :k], right[i, :k] = t["left"], t["right"]
            leaf[i, :k], value[i, :k] = t["is_leaf"].astype(bool), t["value"]
        return dict(kind="trees", feat=feat, thr=thr, left=left, right=right, leaf=leaf,
                    value=value, base=np.array([float(np.ravel(self.m._baseline_prediction)[0])]),
                    depth=np.array([self.depth]))


class MLP:
    def __init__(self, hidden, epochs=40):
        self.h, self.epochs = hidden, epochs
        self.name = f"MLP hidden={hidden}"

    def fit(self, X, y, names):
        import torch
        torch.manual_seed(SEED)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        t = torch.tensor(y, dtype=torch.float32)
        net = torch.nn.Sequential(torch.nn.Linear(Z.shape[1], self.h), torch.nn.ReLU(),
                                  torch.nn.Linear(self.h, 1))
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
        g = torch.Generator().manual_seed(SEED)
        for _ in range(self.epochs):
            for idx in torch.randperm(len(t), generator=g).split(512):
                opt.zero_grad()
                loss = torch.nn.functional.binary_cross_entropy_with_logits(net(Z[idx])[:, 0], t[idx])
                loss.backward()
                opt.step()
        self.W1 = net[0].weight.detach().numpy().T.astype(np.float64)
        self.b1 = net[0].bias.detach().numpy().astype(np.float64)
        self.W2 = net[2].weight.detach().numpy().T.astype(np.float64)
        self.b2 = net[2].bias.detach().numpy().astype(np.float64)
        return self

    def predict(self, X):
        h = np.maximum(((X - self.mu) / self.sd) @ self.W1 + self.b1, 0)
        return 1 / (1 + np.exp(-(h @ self.W2 + self.b2)[:, 0]))

    def export(self):
        return dict(kind="mlp", mu=self.mu, sd=self.sd, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)


def candidates():
    return ([RawScore(), IsoScore()] + [Logistic(C) for C in (0.01, 0.1, 1.0)]
            + [Trees(d, n) for d, n in ((2, 100), (3, 200), (4, 300))]
            + [MLP(h) for h in (16, 32, 64)])


# ── metrics ─────────────────────────────────────────────────────────────────

def metrics(p, y) -> dict:
    from sklearn.metrics import roc_auc_score
    bad = y < 0.5
    out = dict(brier=float(np.mean((p - y) ** 2)), mae=float(np.mean(np.abs(p - y))),
               brier_bad=float(np.mean((p[bad] - y[bad]) ** 2)) if bad.any() else np.nan,
               auc_bad=float(roc_auc_score(bad, -p)) if 0 < bad.sum() < len(y) else np.nan)
    return out


def reliability(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for lo, hi in zip(edges, edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.sum():
            rows.append((lo, hi, int(m.sum()), float(p[m].mean()), float(y[m].mean())))
    return rows


def cross_validate(model_factory, X, y, grp, names):
    from sklearn.model_selection import GroupKFold
    oof = np.zeros(len(y))
    fold_brier = []
    for tr, te in GroupKFold(n_splits=N_FOLDS).split(X, y, grp):
        m = model_factory().fit(X[tr], y[tr], names)
        oof[te] = m.predict(X[te])
        fold_brier.append(np.mean((oof[te] - y[te]) ** 2))
    return oof, np.array(fold_brier)


def run(out_dir: Path = OUT) -> list[str]:
    out: list[str] = []
    p = out.append
    X, y, grp, lab, names = load("train")
    Xv, yv, _, labv, _ = load("val")
    p("## Reliability estimator, variant `reid`\n")
    p(f"Train: {len(y)} detection rows from {', '.join(LABELS)}, "
      f"{len(set(grp))} source clips, {N_FOLDS}-fold grouped CV. Val: {len(yv)} rows. "
      f"Target: IoU with the best-IoU GT box; {np.mean(y < 0.5):.3f} of the train rows are below 0.5.\n")
    p("| model | CV Brier | fold Brier (min-max) | CV MAE | CV Brier on IoU<0.5 | CV AUC (IoU<0.5) | fit s |")
    p("|---|---|---|---|---|---|---|")
    results = []
    for proto in candidates():
        t0 = time.time()
        oof, fb = cross_validate(lambda: type(proto)(*proto_args(proto)), X, y, grp, names)
        m = metrics(oof, y)
        results.append((proto, oof, m, fb))
        p(f"| {proto.name} | {m['brier']:.4f} | {fb.min():.4f}-{fb.max():.4f} | {m['mae']:.4f} | "
          f"{m['brier_bad']:.4f} | {m['auc_bad']:.3f} | {time.time() - t0:.0f} |")
        print(out[-1], flush=True)
    # Select: best CV Brier among the fitted models (all of them export to numpy).
    exportable = [r for r in results if hasattr(r[0], "export")]
    best = min(exportable, key=lambda r: r[2]["brier"])
    raw = next(r for r in results if isinstance(r[0], RawScore) and not isinstance(r[0], IsoScore))
    iso = next(r for r in results if isinstance(r[0], IsoScore))
    p(f"\nSelected: **{best[0].name}** (lowest CV Brier).\n")
    final = type(best[0])(*proto_args(best[0])).fit(X, y, names)
    raw_fit = RawScore().fit(X, y, names)
    iso_fit = IsoScore().fit(X, y, names)
    pv = final.predict(Xv)
    p("| on val | Brier | MAE | Brier on IoU<0.5 | AUC (IoU<0.5) |")
    p("|---|---|---|---|---|")
    for nm, pr in (("raw score", raw_fit.predict(Xv)), ("raw score, isotonic", iso_fit.predict(Xv)),
                   (best[0].name, pv)):
        m = metrics(pr, yv)
        p(f"| {nm} | {m['brier']:.4f} | {m['mae']:.4f} | {m['brier_bad']:.4f} | {m['auc_bad']:.3f} |")
    p("\nReliability (mean predicted vs mean true IoU per bin of predicted IoU):\n")
    p("| bin | train CV: n | pred | true | raw score CV: n | pred | true | val: n | pred | true |")
    p("|---|---|---|---|---|---|---|---|---|---|")
    rel = {k: {(r[0], r[1]): r[2:] for r in reliability(pp, yy)}
           for k, pp, yy in (("cv", best[1], y), ("raw", raw[1], y), ("val", pv, yv))}
    for lo in np.linspace(0, 0.9, 10):
        key = (lo, lo + 0.1)
        cells = []
        for k in ("cv", "raw", "val"):
            v = next((vv for kk, vv in rel[k].items() if abs(kk[0] - lo) < 1e-9), None)
            cells += ["0", "-", "-"] if v is None else [str(v[0]), f"{v[1]:.3f}", f"{v[2]:.3f}"]
        p(f"| {key[0]:.1f}-{key[1]:.1f} | " + " | ".join(cells) + " |")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "estimator_reid.npz", names=np.array(names), **final.export())
    # The tracker runs the numpy export, not sklearn/torch: verify they agree.
    from detector_uncertainty_lib import Estimator
    diff = np.abs(Estimator(out_dir).predict(Xv) - pv).max()
    assert diff < 1e-6, f"numpy export differs from the fitted model by {diff}"
    _plot(out_dir, [("train CV " + best[0].name, best[1], y), ("train CV raw score", raw[1], y),
                    ("train CV raw score, isotonic", iso[1], y), ("val " + best[0].name, pv, yv)])
    p(f"\nSplit: `{MANIFEST.name}`. Model: `estimator_reid.npz`; plot: "
      "`estimator_reid_reliability.png`.")
    return out


def proto_args(m):
    if isinstance(m, Logistic):
        return (m.C,)
    if isinstance(m, Trees):
        return (m.depth, m.n)
    if isinstance(m, MLP):
        return (m.h,)
    return ()


def _plot(out_dir, series):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], color="#999", lw=1, ls="--")
    for nm, pp, yy in series:
        r = reliability(pp, yy)
        ax.plot([x[3] for x in r], [x[4] for x in r], marker="o", label=nm)
    ax.set_xlabel("mean predicted IoU (bin)")
    ax.set_ylabel("mean true IoU")
    ax.set_title("Reliability, variant reid")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "estimator_reid_reliability.png", dpi=120)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT,
                    help="output folder (default results/uncert/models: replaces the model of the committed tracks)")
    args = ap.parse_args()
    text = "\n".join(run(args.out))
    (args.out / "estimator_reid_report.md").write_text(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
