# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""Check a physics-dataset clip file (slim schema 3) and its rollout rows. CPU only.

Usage:
    python tools/validate_physics_clip.py out/M004501/M004501_60hz.pt [more.pt ...]
Exit code 1 if any file has problems. The driver calls `validate_clip_dir`
after writing each clip and before uploading it.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physics_dataset_io as IO  # noqa: E402

FOOTISH = ("L_Ankle", "L_Toe", "R_Ankle", "R_Toe", "L_Hand", "R_Hand", "L_Wrist", "R_Wrist",
           "L_Knee", "R_Knee", "Pelvis", "Head", "L_Elbow", "R_Elbow")


def validate(d, rows=None, max_world_offset_dev_m=1e-4, max_fk_rot_err_rad=1e-3):
    """Return a list of problems (empty = fine)."""
    p = []
    need = set(IO.SLIM_PER_FRAME) | set(IO.SLIM_PER_VARIANT) | {"time_s", "metadata"}
    missing = sorted(need - set(d))
    if missing:
        return ["missing keys: %s" % missing]
    meta = d["metadata"]
    if meta.get("schema_version") not in (IO.SLIM_SCHEMA_VERSION, IO.SLIM_SCHEMA_VERSION + 100):
        p.append("schema_version %r" % meta.get("schema_version"))
    names = meta.get("body_names", [])
    B, D = len(names), 3 * (len(names) - 1)
    V, T = d["dof_pos_rad"].shape[:2]
    shapes = dict(dof_pos_rad=(V, T, D), body_pos_m=(V, T, B, 3), root_rot_xyzw=(V, T, 4),
                  ground_contact_bits=(V, T), time_s=(T,), success_0p5m=(V,), betas=(V, 10),
                  gender_ids=(V,), body_mass_kg=(V, B), initial_root_pos_world_m=(V, 3),
                  initial_root_rot_xyzw=(V, 4), initial_dof_pos_rad=(V, D), world_offset_m=(V, 3))
    for k, s in shapes.items():
        if tuple(d[k].shape) != s:
            p.append("%s shape %s, expected %s" % (k, tuple(d[k].shape), s))
    if p:
        return p
    for k in ("dof_pos_rad", "body_pos_m", "root_rot_xyzw", "time_s", "betas", "body_mass_kg", "world_offset_m"):
        if d[k].dtype != torch.float32:
            p.append("%s dtype %s" % (k, d[k].dtype))
        if not torch.isfinite(d[k]).all():
            p.append("%s has NaN/inf" % k)
    if d["ground_contact_bits"].dtype != torch.int32:
        p.append("ground_contact_bits dtype %s" % d["ground_contact_bits"].dtype)
    elif ((d["ground_contact_bits"].to(torch.int64) >> B) != 0).any() or (d["ground_contact_bits"] < 0).any():
        p.append("ground_contact_bits uses bits beyond body count")
    if d["success_0p5m"].dtype != torch.bool:
        p.append("success_0p5m dtype %s" % d["success_0p5m"].dtype)
    norm = d["root_rot_xyzw"].norm(dim=-1)
    if (norm - 1).abs().max() > 1e-4:
        p.append("root_rot_xyzw not unit (max dev %.2e)" % float((norm - 1).abs().max()))
    dt = 1.0 / meta.get("rate_hz", IO.RATE_HZ)
    expect_t = torch.arange(1, T + 1, dtype=torch.float64) * dt
    if (d["time_s"].double() - expect_t).abs().max() > 1e-4:
        p.append("time_s is not t = dt, 2dt, ...")
    ids = d["asset_ids"]
    if len(ids) != V or len(set(ids)) != V:
        p.append("asset_ids: %d entries, %d unique, V=%d" % (len(ids), len(set(ids)), V))
    if meta.get("num_variants") != V or meta.get("num_frames") != T:
        p.append("metadata num_variants/num_frames disagree with tensors")
    if meta.get("num_success_0p5m") != int(d["success_0p5m"].sum()):
        p.append("metadata num_success_0p5m disagrees with mask")
    dev = meta.get("world_offset_max_dev_m")
    if dev is None or dev > max_world_offset_dev_m:
        p.append("world offset not constant over time (max dev %r m)" % dev)
    fk = meta.get("fk_rot_check_max_rad")
    if fk is not None and fk > max_fk_rot_err_rad:
        p.append("global rotations not reproducible from local rotations (max %.2e rad)" % fk)
    for k in ("checkpoint_sha256", "recorder_sha256", "motion_sha256"):
        if k in ("checkpoint_sha256", "motion_sha256") and meta.get("recorder") == "synthetic":
            continue
        if not meta.get(k):
            p.append("metadata lacks %s" % k)
    if rows is not None:
        if len(rows) != V:
            p.append("rollouts: %d rows for %d variants" % (len(rows), V))
        else:
            if [r["asset_id"] for r in rows] != list(ids):
                p.append("rollouts: asset order differs from the clip file")
            if [bool(r["success_0p5m"]) for r in rows] != d["success_0p5m"].tolist():
                p.append("rollouts: success differs from the mask")
            if any(r["clip_id"] != meta.get("clip_id") for r in rows):
                p.append("rollouts: clip_id differs")
    return p


def contact_warnings(d):
    """Ground contact on bodies other than feet/hands/knees/... in more than 5% of frames.

    A warning, not a problem: real floor motions (lying down, crawling, push-ups, e.g.
    001975 "lays in a push-up position") put the torso on the ground. It can also mean
    the contact classification is broken, so the driver logs it in the ledger row."""
    names = d["metadata"]["body_names"]
    flags = IO.unpack_bits(d["ground_contact_bits"], len(names))
    w = []
    for j, n in enumerate(names):
        frac = float(flags[..., j].float().mean())
        if n not in FOOTISH and frac > 0.05:
            w.append("ground contact on %s in %.0f%% of frames" % (n, 100 * frac))
    return w


def clip_dir_warnings(clip_dir, clip_id):
    pt = Path(clip_dir) / IO.clip_file_names(clip_id)[0]
    return contact_warnings(torch.load(pt, map_location="cpu", weights_only=False))


def validate_clip_dir(clip_dir, clip_id):
    pt, rows_name, meta_name = IO.clip_file_names(clip_id)
    clip_dir = Path(clip_dir)
    for n in (pt, rows_name, meta_name):
        if not (clip_dir / n).is_file():
            return ["missing file %s" % n]
    d = torch.load(clip_dir / pt, map_location="cpu", weights_only=False)
    rows = [json.loads(line) for line in open(clip_dir / rows_name) if line.strip()]
    p = validate(d, rows)
    if json.loads((clip_dir / meta_name).read_text()).get("clip_id") != clip_id:
        p.append("metadata.json clip_id differs")
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    args = ap.parse_args()
    bad = 0
    for f in args.files:
        d = torch.load(f, map_location="cpu", weights_only=False)
        rows_path = f.with_name(f.name.replace("_60hz.pt", "_60hz_rollouts.jsonl"))
        rows = [json.loads(x) for x in open(rows_path) if x.strip()] if rows_path.is_file() else None
        p = validate(d, rows)
        w = contact_warnings(d) if not p else []
        print("%s: %s%s" % (f, "ok" if not p else "; ".join(p), (" (warning: %s)" % "; ".join(w)) if w else ""))
        bad += bool(p)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
