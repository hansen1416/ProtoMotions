# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""Tracking-failure report for the physics-recorded dataset. CPU only.

Reads the `*_60hz_rollouts.jsonl` rows (local folders) and writes
failure_report.json and failure_report.md to --out-dir: success at each
threshold, failure reasons, rates by split, gender and mirroring, per-body and
per-clip rates, whether failures cluster on bodies or clips (dispersion index:
about 1 means spread evenly, well above 1 means clustered), and the correlation
of a body's failure rate with its mass. Also lists the worst bodies and clips to
watch as videos. Plan: morph_gen context/physics-pipeline-plan.md Section 1.6.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from physics_dataset_jerk_filter import load_rows

THRESHOLDS = ("0p5", "0p3", "0p2", "0p1")


def _rate(rows):
    return sum(not r["success_0p5m"] for r in rows) / max(len(rows), 1)


def _group(rows, key):
    g = {}
    for r in rows:
        g.setdefault(str(r.get(key)), []).append(r)
    return {k: dict(n=len(v), failed=sum(not r["success_0p5m"] for r in v), failure_rate=_rate(v))
            for k, v in sorted(g.items())}


def _dispersion(groups, p):
    rates = np.array([v["failure_rate"] for v in groups.values()])
    n = np.mean([v["n"] for v in groups.values()])
    expected = p * (1 - p) / max(n, 1)
    return float(rates.var() / expected) if expected > 0 else None


def report(rows):
    p = _rate(rows)
    bodies, clips = _group(rows, "asset_id"), _group(rows, "clip_id")
    mass = {}
    for r in rows:
        mass[r["asset_id"]] = r["mass_kg"]
    m = np.array([mass[a] for a in bodies])
    fr = np.array([v["failure_rate"] for v in bodies.values()])
    reasons = {}
    for r in rows:
        reasons[r.get("failure_reason", "unknown")] = reasons.get(r.get("failure_reason", "unknown"), 0) + 1
    return dict(
        num_variants=len(rows), num_clips=len(clips), num_bodies=len(bodies),
        success_rate={t: sum(bool(r.get("success_%sm" % t)) for r in rows) / len(rows) for t in THRESHOLDS},
        failure_reasons=reasons,
        per_split=_group(rows, "split"), per_gender=_group(rows, "gender"), per_mirrored=_group(rows, "mirrored"),
        body_dispersion_index=_dispersion(bodies, p), clip_dispersion_index=_dispersion(clips, p),
        mass_vs_failure_r=float(np.corrcoef(m, fr)[0, 1]) if len(m) > 2 and fr.std() > 0 and m.std() > 0 else None,
        per_body=[dict(asset_id=a, mass_kg=mass[a], **v) for a, v in sorted(bodies.items(), key=lambda x: -x[1]["failure_rate"])],
        worst_clips=[dict(clip_id=c, **v) for c, v in sorted(clips.items(), key=lambda x: -x[1]["failure_rate"])[:50]],
        clips_all_failed=sorted(c for c, v in clips.items() if v["failed"] == v["n"]),
    )


def markdown(rep):
    s = ["# Physics dataset: tracking failures", "",
         "%d variants (%d clips x %d bodies)." % (rep["num_variants"], rep["num_clips"], rep["num_bodies"]), "",
         "| Threshold | Success |", "|---|---|"]
    s += ["| %s m | %.2f%% |" % (t.replace("p", "."), 100 * v) for t, v in rep["success_rate"].items()]
    s += ["", "Failure reasons: %s" % rep["failure_reasons"],
          "", "Dispersion index (1 = evenly spread): bodies %s, clips %s. Mass vs body failure rate: r = %s." % (
              _fmt(rep["body_dispersion_index"]), _fmt(rep["clip_dispersion_index"]), _fmt(rep["mass_vs_failure_r"])),
          "", "| Group | n | Failure rate |", "|---|---|---|"]
    for name in ("per_split", "per_gender", "per_mirrored"):
        for k, v in rep[name].items():
            s.append("| %s = %s | %d | %.2f%% |" % (name[4:], k, v["n"], 100 * v["failure_rate"]))
    s += ["", "## Worst bodies", "", "| Body | Mass (kg) | Failure rate |", "|---|---|---|"]
    s += ["| %s | %.0f | %.2f%% |" % (b["asset_id"], b["mass_kg"], 100 * b["failure_rate"]) for b in rep["per_body"][:15]]
    s += ["", "## Worst clips", "", "| Clip | Failed / bodies |", "|---|---|"]
    s += ["| %s | %d / %d |" % (c["clip_id"], c["failed"], c["n"]) for c in rep["worst_clips"][:20]]
    return "\n".join(s) + "\n"


def _fmt(x):
    return "n/a" if x is None else "%.2f" % x


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rep = report(load_rows(args.clips))
    (args.out_dir / "failure_report.json").write_text(json.dumps(rep, indent=2))
    (args.out_dir / "failure_report.md").write_text(markdown(rep))
    print("%d variants, success at 0.5 m %.2f%%" % (rep["num_variants"], 100 * rep["success_rate"]["0p5"]))


if __name__ == "__main__":
    main()
