# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the physics-dataset pipeline: slim clip files, validator, driver
(fake recorder, local folders as source/destination), jerk filter and report.
No simulator needed."""
import hashlib
import json
import sys
from pathlib import Path

import pytest
import torch

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))
import physics_dataset_io as IO  # noqa: E402
import physics_dataset_jerk_filter as JF  # noqa: E402
import physics_dataset_report as REP  # noqa: E402
import run_physics_dataset as RUN  # noqa: E402
import validate_physics_clip as VC  # noqa: E402


# ---- clip files ----------------------------------------------------------------------
def test_bit_packing_roundtrip():
    flags = torch.rand(5, 7, 24) > 0.6
    assert torch.equal(IO.unpack_bits(IO.pack_bits(flags), 24), flags)


def test_finalize_slim_file_and_loader(tmp_path):
    F, C, ctx = IO.synthetic_recording("000123", num_variants=6, num_substeps=80, jerky=(2,), fail=(3,))
    rows, files = IO.finalize_clip(F, C, ctx, tmp_path / "000123")
    assert [f.name for f in files] == list(IO.clip_file_names("000123"))
    assert VC.validate_clip_dir(tmp_path / "000123", "000123") == []
    d = torch.load(files[0], weights_only=False)
    assert set(d) == set(IO.SLIM_PER_FRAME) | set(IO.SLIM_PER_VARIANT) | {"time_s", "metadata"}
    assert d["success_0p5m"].tolist() == [True, True, True, False, True, True]
    assert rows[3]["failure_reason"] == "error_over_threshold"
    # The slim file reproduces what it dropped: local rotations, 30 Hz frames, contact flags.
    full = IO.load_clip(files[0], rate=60, successful_only=False)
    assert torch.allclose(full["local_rot_xyzw"], F["local_rot_xyzw"], atol=1e-6)
    assert torch.equal(full["ground_contact_flag"], IO.U.split_contacts(F["contact_force_N"], F["ground_clearance_m"])["ground_contact_flag"])
    half = IO.load_clip(files[0], rate=30, successful_only=True)
    assert half["body_pos_m"].shape == (5, 40, 24, 3)
    assert torch.equal(half["body_pos_m"], d["body_pos_m"][d["success_0p5m"]][:, 1::2])
    assert torch.allclose(half["time_s"][:2], torch.tensor([2 / 60, 4 / 60]))
    assert half["asset_ids"] == [a for i, a in enumerate(d["asset_ids"]) if i != 3]
    # Jerk: the noisy body stands out on every score.
    assert rows[2]["jerk_ratio_rot"] > 10 * rows[0]["jerk_ratio_rot"]
    assert rows[2]["jerk_rot_rec_maxjoint"] > rows[0]["jerk_rot_rec_maxjoint"]
    assert {"torque_mean_abs_legs_Nm", "mech_work_J", "grf_z_over_weight_mean", "self_contact_frac"} <= set(rows[0])


def test_global_rotation_rebuild():
    F, C, ctx = IO.synthetic_recording("x", num_variants=2, num_substeps=20)
    g = IO.global_rot_from_local(F["body_rot_xyzw"][..., 0, :], F["local_rot_xyzw"], IO.BODY_NAMES)
    assert float(IO.quat_angle(g, F["body_rot_xyzw"]).max()) < 1e-5


def test_nonfinite_variant_is_failed_not_fatal(tmp_path):
    F, C, ctx = IO.synthetic_recording("000124", num_variants=6, num_substeps=40, nonfinite=(1,))
    rows, files = IO.finalize_clip(F, C, ctx, tmp_path / "c")
    assert rows[1]["failure_reason"] == "nonfinite" and not rows[1]["success_0p5m"]
    assert VC.validate_clip_dir(tmp_path / "c", "000124") == []
    F, C, ctx = IO.synthetic_recording("000125", num_variants=8, num_substeps=40, nonfinite=(0, 1, 2, 3, 4))
    with pytest.raises(RuntimeError):
        IO.finalize_clip(F, C, ctx, tmp_path / "d")


def test_validator_catches_problems(tmp_path):
    F, C, ctx = IO.synthetic_recording("000126", num_variants=4, num_substeps=40)
    rows, files = IO.finalize_clip(F, C, ctx, tmp_path)
    d = torch.load(files[0], weights_only=False)
    bad = dict(d)
    bad["body_pos_m"] = d["body_pos_m"].clone()
    bad["body_pos_m"][0, 3, 2, 1] = float("nan")
    assert any("NaN" in p for p in VC.validate(bad, rows))
    bad = dict(d)
    bad["success_0p5m"] = ~d["success_0p5m"]
    assert any("mask" in p or "success" in p for p in VC.validate(bad, rows))
    bad = dict(d)
    bits = d["ground_contact_bits"].clone()
    bits[:] |= 1 << 11  # Chest on the ground all the time
    bad["ground_contact_bits"] = bits
    assert not any("Chest" in p for p in VC.validate(bad, rows))  # floor motions are allowed ...
    assert any("Chest" in w for w in VC.contact_warnings(bad))  # ... but flagged
    bad = dict(d)
    bad["dof_pos_rad"] = d["dof_pos_rad"][:, :-1]
    assert VC.validate(bad, rows)


# ---- driver ---------------------------------------------------------------------------
def make_corpus(root, n=12):
    split_dir, src = root / "splits", root / "corpus"
    split_dir.mkdir(parents=True)
    src.mkdir()
    ids = ["%06d" % i for i in range(n)]
    splits = {"test": ids[:2], "validation": ids[2:4], "train": ids[4:]}
    meta = {"manifests": {}}
    for s, cids in splits.items():
        lines = "".join(json.dumps({"clip_id": c, "file": c + ".pt"}) + "\n" for c in cids)
        (split_dir / ("%s_manifest.jsonl" % s)).write_bytes(lines.encode())  # bytes: same hash on Windows
        (split_dir / ("%s_ids.txt" % s)).write_text("\n".join(cids) + "\n")
        meta["manifests"][s] = {"sha256": hashlib.sha256(lines.encode()).hexdigest(), "clip_count": len(cids)}
    (split_dir / "split_metadata.json").write_text(json.dumps(meta))
    for c in ids:
        (src / (c + ".pt")).write_bytes(b"placeholder " + c.encode())
    return split_dir, src, ids


def run(root, split_dir, src, *extra, disk_free=None, work="work"):
    args = RUN.parser().parse_args([
        "--recorder", "fake", "--split-dir", str(split_dir), "--source", str(src),
        "--dest", str(root / "dest"), "--work-dir", str(root / work), "--poll-s", "0.01",
        "--sync-every-s", "0", "--restart-every", "0", "--pause-free-gb", "0", "--min-free-gb", "0",
        "--clip-output-gb", "0", "--fake-variants", "4"] + list(extra))
    args.work_dir.mkdir(parents=True, exist_ok=True)
    fails = [c for c in args.fake_fail_clips.split(",") if c]
    drv = RUN.Driver(args, RUN.make_store(args.source), RUN.make_store(args.dest),
                     lambda first: RUN.FakeRecorder(args.fake_variants, fails), disk_free=disk_free)
    return drv.run(), drv


def remote_clips(root):
    d = root / "dest" / "clips"
    return sorted(p.name for p in d.iterdir()) if d.is_dir() else []


def test_worklist_checks_and_sharding(tmp_path):
    split_dir, src, ids = make_corpus(tmp_path)
    work = RUN.build_worklist(split_dir)
    assert [w["split"] for w in work[:4]] == ["test", "test", "validation", "validation"]
    shards = [RUN.shard(work, i, 3) for i in range(3)]
    flat = [w["clip_id"] for s in shards for w in s]
    assert sorted(flat) == sorted(ids) and len(flat) == len(set(flat))
    (split_dir / "test_manifest.jsonl").write_text('{"clip_id": "000000", "file": "x.pt"}\n')
    with pytest.raises(ValueError):
        RUN.build_worklist(split_dir)


def test_driver_records_uploads_and_resumes(tmp_path):
    split_dir, src, ids = make_corpus(tmp_path)
    code, drv = run(tmp_path, split_dir, src, "--limit", "5")
    assert code == 0 and drv.counts["uploaded"] == 5
    assert len(remote_clips(tmp_path)) == 5
    for c in remote_clips(tmp_path):
        assert VC.validate_clip_dir(tmp_path / "dest" / "clips" / c, c) == []
    assert not any((tmp_path / "work" / "out").iterdir()) and not any((tmp_path / "work" / "cache").iterdir())
    # Resume: a second run does only the rest, even from a fresh work dir (pod disk lost).
    code, drv = run(tmp_path, split_dir, src, work="work2")
    assert code == 0 and drv.counts["skipped_done"] == 5 and drv.counts["recorded"] == 7
    assert remote_clips(tmp_path) == ids
    ledger = RUN.read_jsonl(tmp_path / "dest" / "ledger" / "shard_000_of_001.jsonl")
    assert len(ledger) == 7 and all(r["status"] == "done" and r["files"] for r in ledger)


def test_driver_sharded_runs_cover_everything_once(tmp_path):
    split_dir, src, ids = make_corpus(tmp_path)
    for i in range(3):
        code, drv = run(tmp_path, split_dir, src, "--shard", str(i), "--num-shards", "3", work="w%d" % i)
        assert code == 0
    assert remote_clips(tmp_path) == ids


def test_driver_logs_failures_and_skips_after_max_attempts(tmp_path):
    split_dir, src, ids = make_corpus(tmp_path)
    (src / "000005.pt").unlink()  # download error
    code, drv = run(tmp_path, split_dir, src, "--fake-fail-clips", "000007")
    assert code == 0 and drv.counts["errors"] == 2 and len(remote_clips(tmp_path)) == 10
    errs = RUN.read_jsonl(tmp_path / "work" / "logs" / "errors_shard_000_of_001.jsonl")
    assert {(e["clip_id"], e["stage"]) for e in errs} == {("000005", "download"), ("000007", "record")}
    code, drv = run(tmp_path, split_dir, src, "--fake-fail-clips", "000007")  # second attempt
    code, drv = run(tmp_path, split_dir, src, "--fake-fail-clips", "000007")  # now skipped
    assert drv.counts["skipped_errors"] == 2 and drv.counts["recorded"] == 0
    code, drv = run(tmp_path, split_dir, src, "--retry-errors")
    assert drv.counts["recorded"] == 1  # 000007 works now; 000005 is still missing


def test_driver_detects_bad_upload(tmp_path, monkeypatch):
    split_dir, src, ids = make_corpus(tmp_path)
    real = RUN.LocalStore.upload_file

    def corrupt(self, local, rel):
        real(self, local, rel)
        if rel.endswith("_60hz.pt") and "000004" in rel:
            (self.root / rel).write_bytes(b"truncated")

    monkeypatch.setattr(RUN.LocalStore, "upload_file", corrupt)
    code, drv = run(tmp_path, split_dir, src, "--clips", "000004,000006")
    errs = RUN.read_jsonl(tmp_path / "work" / "logs" / "errors_shard_000_of_001.jsonl")
    assert [(e["clip_id"], e["stage"]) for e in errs] == [("000004", "upload")]
    ledger = RUN.read_jsonl(tmp_path / "work" / "ledger" / "shard_000_of_001.jsonl")
    assert [r["clip_id"] for r in ledger] == ["000006"]


def test_driver_stops_on_low_disk(tmp_path):
    split_dir, src, ids = make_corpus(tmp_path)
    free = {"n": 0}

    def disk_free():
        free["n"] += 1
        return (50 if free["n"] < 6 else 5) * RUN.GB

    args = ["--min-free-gb", "10", "--pause-free-gb", "15", "--prefetch", "1"]
    code, drv = run(tmp_path, split_dir, src, *args, disk_free=disk_free)
    assert code == RUN.EXIT_LOW_DISK and 0 < drv.counts["uploaded"] < len(ids)
    assert not any((tmp_path / "work" / "cache").iterdir())


def test_driver_restart_every(tmp_path):
    split_dir, src, ids = make_corpus(tmp_path)
    code, drv = run(tmp_path, split_dir, src, "--restart-every", "4")
    assert code == RUN.EXIT_RESTART and drv.counts["uploaded"] == 4


# ---- jerk filter and failure report --------------------------------------------------------
def test_jerk_filter_and_report(tmp_path):
    split_dir, src, ids = make_corpus(tmp_path, n=30)
    run(tmp_path, split_dir, src, "--fake-variants", "8")
    clips = tmp_path / "dest" / "clips"
    rows = JF.load_rows([clips])
    assert len(rows) == 30 * 8
    scored, summary = JF.score(rows, floor_quantile=0.1)
    # The fake recorder makes one body per clip noisy; the floor ratio must find them.
    flags = JF.flag(scored, summary, cutoff_percentile=85)
    flagged = {(r["clip_id"], r["asset_id"]) for r in flags if r["flagged"]}
    noisy = {(r["clip_id"], r["asset_id"]) for r in rows if r["jerk_ratio_rot"] > 5}
    assert noisy and noisy <= flagged
    out = tmp_path / "jerk"
    JF.main(["--clips", str(clips), "--out-dir", str(out), "--cutoff-percentile", "98", "--no-plots"])
    assert (out / "jerk_flags_v1.jsonl").is_file() and (out / "jerk_summary.json").is_file()
    rep = tmp_path / "report"
    REP.main(["--clips", str(clips), "--out-dir", str(rep)])
    report = json.loads((rep / "failure_report.json").read_text())
    assert report["num_variants"] == 240 and "per_body" in report
