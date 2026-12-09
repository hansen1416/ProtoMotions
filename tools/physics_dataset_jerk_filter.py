# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""Score and flag the jerkiest variants of the physics-recorded dataset. CPU only.

Decided 2026-12-09 (morph_gen context/physics-pipeline-plan.md Section 1.7):
flag, never drop or smooth. The primary score is the recorded/reference jerk
ratio with a floor on the reference jerk, so near-static clips (tiny reference
jerk) don't inflate it; it is computed on joint rotations and on body
positions, and a variant is flagged when either is above its cut-off. Other
scores are written alongside for comparison:
  ratio_rot / ratio_pos              plain ratios (as stored in the rows)
  ratio_floor_rot_maxjoint           worst joint instead of the joint mean
  clipz_rot / clipz_pos              robust z-score among the same clip's bodies

Only variants that passed tracking (success_0p5m) are scored. Reads the
`*_60hz_rollouts.jsonl` files (local folders; sync them from Drive first, e.g.
`rclone copy gdrive:.../physics_dataset_v1/clips rollouts/ --include "*_rollouts.jsonl"`).

Outputs in --out-dir:
  jerk_flags_<version>.jsonl   one row per variant: scores, flagged, reasons
  jerk_summary.json            floors, quantiles of every score, cut-offs, clustering
  review_candidates.jsonl      variants just above/below each candidate cut-off, to watch as videos
  hist_*.png                   score histograms (unless --no-plots)
"""
import argparse
import json
from pathlib import Path

import numpy as np

PRIMARY = ("ratio_floor_rot", "ratio_floor_pos")
QUANTILES = (50, 90, 95, 98, 99, 99.5, 99.9)


def load_rows(paths):
    rows = []
    for p in paths:
        p = Path(p)
        files = [p] if p.is_file() else sorted(p.rglob("*_60hz_rollouts.jsonl"))
        for f in files:
            rows += [json.loads(x) for x in open(f) if x.strip()]
    return rows


def _robust_z(x):
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826
    return (x - med) / max(mad, 1e-9 * max(abs(med), 1.0))


def score(rows, floor_quantile=0.10):
    ok = [r for r in rows if r.get("success_0p5m") and r.get("jerk_rot_rec") is not None]
    if not ok:
        raise ValueError("No successful variants with jerk numbers")
    col = lambda k: np.array([r[k] for r in ok], dtype=np.float64)  # noqa: E731
    floors = {
        "rot": float(np.quantile(col("jerk_rot_ref"), floor_quantile)),
        "pos": float(np.quantile(col("jerk_pos_ref"), floor_quantile)),
        "rot_maxjoint": float(np.quantile(col("jerk_rot_ref_maxjoint"), floor_quantile)),
    }
    s = {
        "ratio_floor_rot": col("jerk_rot_rec") / np.maximum(col("jerk_rot_ref"), floors["rot"]),
        "ratio_floor_pos": col("jerk_pos_rec") / np.maximum(col("jerk_pos_ref"), floors["pos"]),
        "ratio_floor_rot_maxjoint": col("jerk_rot_rec_maxjoint") / np.maximum(col("jerk_rot_ref_maxjoint"), floors["rot_maxjoint"]),
        "ratio_rot": col("jerk_ratio_rot"),
        "ratio_pos": col("jerk_ratio_pos"),
        "clipz_rot": np.zeros(len(ok)),
        "clipz_pos": np.zeros(len(ok)),
    }
    by_clip = {}
    for i, r in enumerate(ok):
        by_clip.setdefault(r["clip_id"], []).append(i)
    for idx in by_clip.values():
        idx = np.array(idx)
        if len(idx) >= 4:
            s["clipz_rot"][idx] = _robust_z(col("jerk_rot_rec")[idx])
            s["clipz_pos"][idx] = _robust_z(col("jerk_pos_rec")[idx])
    scored = []
    for i, r in enumerate(ok):
        out = {k: r[k] for k in ("clip_id", "asset_id", "split", "gender", "mirrored", "mass_kg")}
        out.update({k: float(v[i]) for k, v in s.items()})
        scored.append(out)
    summary = dict(
        num_rows=len(rows), num_scored=len(ok), floor_quantile=floor_quantile, floors=floors,
        quantiles={k: {str(q): float(np.percentile(v, q)) for q in QUANTILES} for k, v in s.items()},
    )
    return scored, summary


def flag(scored, summary, cutoff_percentile=98.0):
    cut = {k: float(np.percentile([r[k] for r in scored], cutoff_percentile)) for k in PRIMARY}
    summary["cutoff_percentile"] = cutoff_percentile
    summary["cutoffs"] = cut
    out = []
    for r in scored:
        reasons = [k for k in PRIMARY if r[k] > cut[k]]
        out.append(dict(r, flagged=bool(reasons), reasons=reasons))
    return out


def clustering(flags):
    """Flag rate by body, gender, split and mirroring, with an overdispersion index:
    variance of per-body flag rates over the binomial variance expected if flags
    were spread evenly (about 1 = no clustering on bodies)."""
    def group(key):
        g = {}
        for r in flags:
            n, f = g.get(r[key], (0, 0))
            g[r[key]] = (n + 1, f + r["flagged"])
        return {str(k): dict(n=n, flagged=f, rate=f / n) for k, (n, f) in sorted(g.items(), key=lambda x: str(x[0]))}

    out = {k: group(k) for k in ("gender", "split", "mirrored")}
    bodies = group("asset_id")
    clips = group("clip_id")
    p = sum(r["flagged"] for r in flags) / max(len(flags), 1)

    def dispersion(g):
        rates = np.array([v["rate"] for v in g.values()])
        n = np.mean([v["n"] for v in g.values()])
        expected = p * (1 - p) / max(n, 1)
        return float(rates.var() / expected) if expected > 0 else None

    out["overall_rate"] = p
    out["body_dispersion_index"] = dispersion(bodies)
    out["clip_dispersion_index"] = dispersion(clips)
    out["top_bodies"] = sorted(({"asset_id": k, **v} for k, v in bodies.items()), key=lambda x: -x["rate"])[:15]
    out["top_clips"] = sorted(({"clip_id": k, **v} for k, v in clips.items()), key=lambda x: -x["rate"])[:15]
    return out


def review_candidates(scored, percentiles, k=5, key="ratio_floor_rot"):
    vals = np.array([r[key] for r in scored])
    order = np.argsort(vals)
    out = []
    for q in percentiles:
        c = np.percentile(vals, q)
        pos = int(np.searchsorted(vals[order], c))
        for side, sel in (("below", order[max(pos - k, 0):pos]), ("above", order[pos:pos + k])):
            for i in sel:
                out.append(dict(percentile=q, cutoff=float(c), side=side, score_key=key, **scored[int(i)]))
    return out


def plots(scored, summary, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    for k in ("ratio_floor_rot", "ratio_floor_pos", "ratio_floor_rot_maxjoint", "ratio_rot", "clipz_rot"):
        v = np.array([r[k] for r in scored])
        fig, ax = plt.subplots(figsize=(6, 3.5))
        pos = v[v > 0]
        if k.startswith("clipz"):
            ax.hist(v, bins=100)
        else:
            ax.hist(pos, bins=np.logspace(np.log10(pos.min()), np.log10(pos.max()), 100))
            ax.set_xscale("log")
        for q in (95, 98, 99):
            ax.axvline(np.percentile(v, q), color="r", lw=0.8, ls="--")
        ax.set_yscale("log")
        ax.set_title("%s (n=%d; red: 95/98/99th pct)" % (k, len(v)), fontsize=9)
        fig.tight_layout()
        fig.savefig(Path(out_dir) / ("hist_%s.png" % k), dpi=120)
        plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", nargs="+", required=True, help="Folders (searched recursively) or rollout files.")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--floor-quantile", type=float, default=0.10)
    ap.add_argument("--percentiles", default="95,98,99", help="Candidate cut-offs to review.")
    ap.add_argument("--cutoff-percentile", type=float, default=98.0,
                    help="Cut-off for the flags file. Provisional until chosen by watching videos.")
    ap.add_argument("--version", default="v1")
    ap.add_argument("--review-k", type=int, default=5)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.clips)
    scored, summary = score(rows, args.floor_quantile)
    flags = flag(scored, summary, args.cutoff_percentile)
    summary["clustering"] = clustering(flags)
    percentiles = [float(x) for x in args.percentiles.split(",")]
    with open(args.out_dir / ("jerk_flags_%s.jsonl" % args.version), "w") as f:
        for r in flags:
            f.write(json.dumps(r) + "\n")
    with open(args.out_dir / "review_candidates.jsonl", "w") as f:
        for r in review_candidates(scored, percentiles, args.review_k):
            f.write(json.dumps(r) + "\n")
    (args.out_dir / "jerk_summary.json").write_text(json.dumps(summary, indent=2))
    if not args.no_plots:
        plots(scored, summary, args.out_dir)
    n = sum(r["flagged"] for r in flags)
    print("scored %d of %d variants; flagged %d (%.2f%%) at the %gth percentile; cut-offs %s" % (
        len(scored), len(rows), n, 100.0 * n / len(flags), args.cutoff_percentile, summary["cutoffs"]))


if __name__ == "__main__":
    main()
