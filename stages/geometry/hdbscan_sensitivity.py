"""Sensitivity of the pooled-material HDBSCAN clusters to minimum cluster size and minimum samples.

health_qc_*.py clusters every representation with min_cluster_size = 20 and min_samples = 10 (what
common.adaptive_hdbscan_params gives for all of them). This stage re-runs HDBSCAN on the same principal
components and the same materials at coarser settings and scores every clustering against the nine targets.

Representations (--groups), six layers each:
  orb_pooled   ORB-v3 node read-out, mean-pooled per material
  uma_ang      UMA-S node read-out, ang-norm view, mean-pooled per material

Settings (--settings, min_cluster_size/min_samples): 20/10 100/5 100/50 500/5 500/250 2000/5.
The 20/10 labels must equal the labels cached by health_qc_*.py; this is asserted.

Two steps, both resume-safe (--stage cluster|score|both):
  cluster  <out>/labels/<group>__<layer>__<mcs>_<ms>.npy
  score    <out>/hdbscan_sensitivity.csv, one row per (group, layer, setting, target): number of clusters,
           share of materials left as noise, largest cluster as a share of all materials, and ARI and
           within-cluster homogeneity (common.ari_homogeneity_for_row_property; noise excluded).
           ari_noise_as_cluster is ARI on all materials with the noise points counted as one cluster.

Run after organisation_*.py and health_qc_*.py. --max-points N clusters a random subsample of N materials
(a quick end-to-end check; the comparison with the cached 20/10 labels is skipped).
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
from mlipprobes import paths as P  # noqa: E402  (one root for every input and output)

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from mlipprobes import common as qc

ORB_LAYERS = ["encoder"] + [f"gnn_stacks_{i}" for i in range(5)]
UMA_LAYERS = ["embed"] + [f"block_{i}" for i in range(4)] + ["backbone"]
GROUPS = {"orb_pooled": ("orb", "{layer}_nodes_pooled", ORB_LAYERS),
          "uma_ang": ("fairchem", "{layer}_nodes_pooled_ang_norm", UMA_LAYERS)}
TARGETS = [(t, False) for t in qc.CAT_PROPS] + [(t, True) for t in
           ["formation_energy/atom", "energy_above_hull", "band_gap", "density", "bulk_modulus", "mag_density"]]
COLS = ["group", "layer", "n_points", "pca_dims", "min_cluster_size", "min_samples", "n_clusters", "noise_share",
        "largest_cluster_share", "target", "ari", "homogeneity", "ari_noise_as_cluster"]


def load_cell(results: Path, group: str, layer: str, max_points: int, seed: int):
    model, pat, _ = GROUPS[group]; key = pat.format(layer=layer)
    u = np.load(results / model / "plots/nodes" / f"{key}_umap_cache.npz", allow_pickle=True)
    h = np.load(results / model / "plots/qc/_cache" / f"{key}_hdbscan.npz", allow_pickle=True)
    rows = np.asarray(h["slice_idx"])
    if max_points and max_points < len(rows):
        rows = np.sort(np.random.default_rng(seed).choice(rows, max_points, replace=False))
    return u["X_pca"][rows], u["mp_ids"].astype(str)[rows], h


def cluster(args, out: Path) -> None:
    (out / "labels").mkdir(parents=True, exist_ok=True)
    for g in args.groups:
        for layer in GROUPS[g][2]:
            todo = [(m, s) for m, s in args.settings if not (out / "labels" / f"{g}__{layer}__{m}_{s}.npy").exists()]
            if not todo:
                continue
            X, _, h = load_cell(args.results, g, layer, args.max_points, args.seed)
            for mcs, ms in todo:
                t0 = time.time(); lab = qc.run_hdbscan(X, mcs, ms)
                if not args.max_points and (mcs, ms) == (int(h["mcs"]), int(h["ms"])):
                    assert np.array_equal(lab, h["labels"]), f"{g} {layer}: labels differ from the health_qc cache"
                np.save(out / "labels" / f"{g}__{layer}__{mcs}_{ms}.npy", lab)
                print(f"clustered {g} {layer} {mcs}/{ms}: {int(lab.max()) + 1} clusters, "
                      f"{100 * np.mean(lab < 0):.0f} % noise, {time.time() - t0:.0f} s", flush=True)


def score(args, out: Path) -> None:
    from sklearn.metrics import adjusted_rand_score
    structs, _ = qc.load_manifest(args.structures / "index.jsonl")
    rows = []
    for g in args.groups:
        for layer in GROUPS[g][2]:
            X, mids, _ = load_cell(args.results, g, layer, args.max_points, args.seed)
            vals = {t: (qc.cont_array(structs, mids, t) if cont else qc.cat_array(structs, mids, t)) for t, cont in TARGETS}
            for mcs, ms in args.settings:
                p = out / "labels" / f"{g}__{layer}__{mcs}_{ms}.npy"
                if not p.exists():
                    continue
                lab = np.load(p); ok = lab >= 0
                assert len(lab) == len(mids), f"{p.name}: {len(lab)} labels for {len(mids)} materials (was --max-points changed?)"
                head = dict(group=g, layer=layer, n_points=len(lab), pca_dims=X.shape[1], min_cluster_size=mcs, min_samples=ms,
                            n_clusters=int(lab.max()) + 1, noise_share=f"{np.mean(~ok):.4f}",
                            largest_cluster_share=f"{(np.bincount(lab[ok]).max() / len(lab)) if ok.any() else 0:.4f}")
                for t, cont in TARGETS:
                    a, hmg = qc.ari_homogeneity_for_row_property(lab, vals[t], cont)
                    if cont:
                        cls = qc.property_classes(vals[t]); m = cls >= 0
                    else:
                        raw = np.asarray(vals[t], dtype=object); m = np.array([v not in (None, "", "None") for v in raw])
                        cls = raw.astype(str)
                    rows.append(dict(head, target=t, ari=f"{a:.4f}", homogeneity=f"{hmg:.4f}",
                                     ari_noise_as_cluster=f"{adjusted_rand_score(cls[m], lab[m]):.4f}"))
            print(f"scored {g} {layer}", flush=True)
    csv_p = out / "hdbscan_sensitivity.csv"
    keep = [r for r in csv.DictReader(csv_p.open()) if r["group"] not in args.groups] if csv_p.exists() else []
    with csv_p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS); w.writeheader(); w.writerows(keep + rows)
    print(f"wrote {csv_p}: {len(keep) + len(rows)} rows")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=P.RESULTS)
    ap.add_argument("--structures", type=Path, default=P.STRUCTURES)
    ap.add_argument("--output-dir", type=Path, default=None, help="default: <results>/hdbscan_sensitivity")
    ap.add_argument("--groups", nargs="+", default=list(GROUPS), choices=list(GROUPS))
    ap.add_argument("--settings", nargs="+", default=["20/10", "100/5", "100/50", "500/5", "500/250", "2000/5"],
                    help="min_cluster_size/min_samples pairs")
    ap.add_argument("--stage", choices=["cluster", "score", "both"], default="both")
    ap.add_argument("--max-points", type=int, default=0, help="cluster a random subsample of N materials (quick check)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.settings = [tuple(int(x) for x in s.split("/")) for s in args.settings]
    out = args.output_dir or args.results / "hdbscan_sensitivity"
    if args.stage in ("cluster", "both"):
        cluster(args, out)
    if args.stage in ("score", "both"):
        score(args, out)


if __name__ == "__main__":
    main()
