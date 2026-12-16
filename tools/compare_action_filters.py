# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Compare recordings of the same clips made with different action filters (CPU).

Each run is a folder written by record_physics_dataset.py (<run>/<clip>/...).
The first run is the baseline (normally --action-filter none, recorded the same
way as the others so process-order effects cancel). Rollouts are paired on
(clip, body); only pairs present in every run are compared.

Per run it reports: success at 0.5/0.3/0.2/0.1 m, successes lost and gained
against the baseline, mean tracking error, jerk ratios at 30 Hz (recorded /
reference, rotations and positions; the reference is native 30 Hz there),
recorded rotational jerk relative to the baseline, mean |PD torque|, and the
share of joint angular-velocity power above --hf-hz (the reference corpus has
92-99% of its power below 6 Hz). Writes JSON and Markdown.

    python tools/compare_action_filters.py --run none=/w/af/none --run ema6=/w/af/ema6 ... \\
        --out /w/af/report
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physics_dataset_io as IO  # noqa: E402
import physics_dataset_utils as U  # noqa: E402

THRESHOLDS = ("0p5m", "0p3m", "0p2m", "0p1m")


def load_rows(run_dir):
    rows = {}
    for f in sorted(Path(run_dir).glob("*/*_60hz_rollouts.jsonl")):
        for line in open(f):
            r = json.loads(line)
            rows[(r["clip_id"], r["asset_id"])] = r
    return rows


def high_freq_share(run_dir, clips, keep, hf_hz):
    """Power share above hf_hz of joint angular velocity (60 Hz), over the kept (clip, body) pairs."""
    hi = total = 0.0
    for clip in clips:
        path = Path(run_dir) / clip / ("%s_60hz.pt" % clip)
        if not path.is_file():
            continue
        d = torch.load(path, map_location="cpu", weights_only=False)
        sel = [i for i, a in enumerate(d["asset_ids"]) if (clip, a) in keep]
        if not sel:
            continue
        loc = IO.local_rot_from_dof(d["dof_pos_rad"][sel])
        rel = U.quat_mul(U.quat_conj(loc[:, :-1]), loc[:, 1:])
        dt = float(d["time_s"][1] - d["time_s"][0])
        w = (U.quat_to_rotvec(rel) / dt).double().numpy()
        w = w - w.mean(axis=1, keepdims=True)
        p = (np.abs(np.fft.rfft(w, axis=1)) ** 2).sum(axis=(0, 2, 3))
        f = np.fft.rfftfreq(w.shape[1], dt)
        hi += float(p[f > hf_hz].sum())
        total += float(p.sum())
    return hi / total if total > 0 else float("nan")


def pct(values, q):
    return float(np.percentile(np.asarray(values, dtype=float), q)) if len(values) else float("nan")


def summarize(name, rows, base, pairs, hf):
    n = len(pairs)
    out = dict(run=name, pairs=n)
    for th in THRESHOLDS:
        out["success_%s_pct" % th] = 100.0 * sum(rows[k]["success_%s" % th] for k in pairs) / n
    out["lost_vs_baseline"] = sum(base[k]["success_0p5m"] and not rows[k]["success_0p5m"] for k in pairs)
    out["gained_vs_baseline"] = sum(rows[k]["success_0p5m"] and not base[k]["success_0p5m"] for k in pairs)
    both = [k for k in pairs if rows[k]["success_0p5m"] and base[k]["success_0p5m"]]
    out["pairs_both_successful"] = len(both)
    out["mean_error_cm"] = 100.0 * float(np.mean([rows[k]["mean_error_m"] for k in both])) if both else float("nan")
    for col in ("jerk_ratio_rot_30hz", "jerk_ratio_pos_30hz"):
        vals = [rows[k][col] for k in both]
        out[col + "_p50"], out[col + "_p90"] = pct(vals, 50), pct(vals, 90)
    rel = [rows[k]["jerk_rot_rec_30hz"] / base[k]["jerk_rot_rec_30hz"] for k in both if base[k]["jerk_rot_rec_30hz"]]
    out["rot_jerk_vs_baseline_p50"] = pct(rel, 50)
    out["torque_mean_abs_legs_Nm"] = float(np.mean([rows[k]["torque_mean_abs_legs_Nm"] for k in both])) if both else float("nan")
    out["hf_share"] = hf
    return out


def markdown(results, hf_hz):
    cols = [("run", "Run"), ("success_0p5m_pct", "Success 0.5 m %"), ("success_0p2m_pct", "0.2 m %"),
            ("success_0p1m_pct", "0.1 m %"), ("lost_vs_baseline", "Lost"), ("gained_vs_baseline", "Gained"),
            ("mean_error_cm", "Mean err cm"), ("jerk_ratio_rot_30hz_p50", "Rot jerk/ref p50"),
            ("jerk_ratio_rot_30hz_p90", "p90"), ("jerk_ratio_pos_30hz_p50", "Pos jerk/ref p50"),
            ("rot_jerk_vs_baseline_p50", "Rot jerk vs base"), ("hf_share", "Power > %g Hz" % hf_hz),
            ("torque_mean_abs_legs_Nm", "Leg torque Nm")]
    lines = ["| " + " | ".join(c[1] for c in cols) + " |", "|" + "---|" * len(cols)]
    for r in results:
        cells = []
        for key, _ in cols:
            v = r[key]
            cells.append(v if isinstance(v, str) else ("%d" % v if isinstance(v, int) else "%.3g" % v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def compare(runs, hf_hz=6.0, with_spectrum=True):
    """runs: list of (name, dir); the first is the baseline. Returns the list of summaries."""
    loaded = [(name, load_rows(d), d) for name, d in runs]
    common = set(loaded[0][1])
    for _, rows, _ in loaded[1:]:
        common &= set(rows)
    if not common:
        raise ValueError("No (clip, body) pairs are present in every run.")
    pairs = sorted(common)
    clips = sorted({c for c, _ in pairs})
    base = loaded[0][1]
    ok_everywhere = {k for k in pairs if all(rows[k]["success_0p5m"] for _, rows, _ in loaded)}
    results = []
    for name, rows, d in loaded:
        hf = high_freq_share(d, clips, ok_everywhere, hf_hz) if with_spectrum else float("nan")
        results.append(summarize(name, rows, base, pairs, hf))
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True, help="NAME=DIR; the first is the baseline.")
    p.add_argument("--out", type=Path, required=True, help="Writes <out>.json and <out>.md.")
    p.add_argument("--hf-hz", type=float, default=6.0)
    p.add_argument("--no-spectrum", action="store_true", help="Skip the .pt files (rollout rows only).")
    args = p.parse_args(argv)
    runs = [tuple(r.split("=", 1)) for r in args.run]
    results = compare(runs, args.hf_hz, not args.no_spectrum)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Path(str(args.out) + ".json").write_text(json.dumps(results, indent=2))
    md = markdown(results, args.hf_hz)
    Path(str(args.out) + ".md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
