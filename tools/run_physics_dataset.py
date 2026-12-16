# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""Drive the MorphGen physics-dataset recording over the corpus, resumably.

For each clip of this shard: download the per-clip corpus file, record it on
all bodies (tools/record_physics_dataset.PhysicsRecorder, one persistent env),
validate the output, upload it, verify the upload, append a ledger row, delete
the local copies. Downloads and uploads run in background threads with bounded
queues so a ~50 GB pod never holds more than a few GB.

Plan: morph_gen context/physics-pipeline-plan.md Section 1.

Layout at --dest (an rclone remote such as gdrive:r2-proto-data/physics_dataset_v1,
or a local folder):
    clips/<clip_id>/<clip_id>_60hz.pt, _60hz_rollouts.jsonl, _metadata.json
    ledger/shard_<i>_of_<n>.jsonl     one row per uploaded-and-verified clip
    logs/errors_shard_<i>_of_<n>.jsonl, logs/summary_shard_<i>_of_<n>.json

Resume: a clip is skipped when a ledger row says done or all three files exist
at --dest; anything else is redone from scratch. Exit codes: 0 finished,
75 restart requested (--restart-every), 3 stopped on low disk, 1 error.
Run in a loop so a restart continues where it stopped:

    while true; do
      python tools/run_physics_dataset.py --recorder isaacgym \\
        --checkpoint results/<run>/last.ckpt \\
        --split-dir /workspace/splits/hhi_stage2_v1 \\
        --source gdrive:r2-proto-data/hhi_stage2_per_clip_refined \\
        --dest gdrive:r2-proto-data/physics_dataset_v1 \\
        --work-dir /workspace/physds --shard 0 --num-shards 1
      code=$?; [ $code -eq 75 ] || break
    done

`--recorder fake` writes synthetic clips through the same writer/validator, so
everything except Isaac Gym can be tested on CPU (protomotions/tests/test_physics_dataset_pipeline.py).
"""
import argparse
import hashlib
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

EXIT_OK, EXIT_ERROR, EXIT_LOW_DISK, EXIT_RESTART = 0, 1, 3, 75
GB = 1024 ** 3


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    if not Path(path).is_file():
        return []
    rows = []
    for line in open(path):
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass  # a torn last line after a crash
    return rows


def append_jsonl(path, row, lock=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if lock:
        lock.acquire()
    try:
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
    finally:
        if lock:
            lock.release()


# ---- storage -------------------------------------------------------------------------
class LocalStore:
    """A local folder standing in for the remote (tests, or a mounted drive)."""

    def __init__(self, root):
        self.root = Path(root)

    def download(self, rel, local):
        shutil.copyfile(self.root / rel, local)

    def upload_file(self, local, rel):
        dst = self.root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".partial")
        shutil.copyfile(local, tmp)
        tmp.replace(dst)

    def upload_dir(self, local_dir, rel_dir):
        for f in sorted(Path(local_dir).iterdir()):
            if f.is_file():
                self.upload_file(f, "%s/%s" % (rel_dir, f.name))

    def list_tree(self, rel):
        base = self.root / rel
        if not base.is_dir():
            return {}
        return {str(p.relative_to(base)).replace(os.sep, "/"): p.stat().st_size
                for p in base.rglob("*") if p.is_file() and not p.name.endswith(".partial")}

    def verify_dir(self, local_dir, rel_dir):
        """True when every local file exists remotely with the same SHA-256."""
        for f in Path(local_dir).iterdir():
            r = self.root / rel_dir / f.name
            if not r.is_file() or sha256_file(r) != sha256_file(f):
                return False
        return True


class RcloneStore:
    def __init__(self, remote, transfers=4):
        self.remote = remote.rstrip("/")
        self.transfers = str(transfers)

    def _run(self, *args, **kw):
        return subprocess.run(["rclone"] + list(args), check=True, capture_output=True, text=True, **kw)

    def download(self, rel, local):
        self._run("copyto", "%s/%s" % (self.remote, rel), str(local), "--retries", "3")

    def upload_file(self, local, rel):
        self._run("copyto", str(local), "%s/%s" % (self.remote, rel), "--retries", "3")

    def upload_dir(self, local_dir, rel_dir):
        self._run("copy", str(local_dir), "%s/%s" % (self.remote, rel_dir), "--transfers", self.transfers, "--retries", "3")

    def list_tree(self, rel):
        try:
            out = self._run("lsjson", "-R", "--files-only", "%s/%s" % (self.remote, rel)).stdout
        except subprocess.CalledProcessError:
            return {}
        return {e["Path"]: e["Size"] for e in json.loads(out or "[]")}

    def verify_dir(self, local_dir, rel_dir):
        # --one-way: every local file must be on the remote with matching size and
        # hash (Drive stores MD5, which rclone computes locally to compare).
        try:
            self._run("check", str(local_dir), "%s/%s" % (self.remote, rel_dir), "--one-way")
            return True
        except subprocess.CalledProcessError:
            return False


def make_store(spec):
    if ":" in spec and not Path(spec).exists() and not (len(spec) > 1 and spec[1] == ":"):
        return RcloneStore(spec)
    return LocalStore(spec)


# ---- worklist ----------------------------------------------------------------------
def build_worklist(split_dir, splits=("test", "validation", "train")):
    """Clips from the split manifests, checked against split_metadata.json."""
    split_dir = Path(split_dir)
    meta_path = split_dir / "split_metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else None
    work, seen = [], set()
    for split in splits:
        path = split_dir / ("%s_manifest.jsonl" % split)
        if meta is not None:
            spec = meta["manifests"][split]
            if sha256_file(path) != spec["sha256"]:
                raise ValueError("%s: SHA-256 differs from split_metadata.json" % path)
        rows = read_jsonl(path)
        if meta is not None and len(rows) != int(meta["manifests"][split]["clip_count"]):
            raise ValueError("%s: %d clips, split_metadata says %s" % (path, len(rows), meta["manifests"][split]["clip_count"]))
        for r in sorted(rows, key=lambda r: str(r["clip_id"])):
            cid = str(r["clip_id"])
            if cid in seen:
                raise ValueError("Clip %s appears twice across splits" % cid)
            seen.add(cid)
            item = dict(r)
            item.update(clip_id=cid, file=str(r["file"]), split=split)
            work.append(item)
    return work


def shard(work, index, count):
    if not 0 <= index < count:
        raise ValueError("--shard must be in [0, --num-shards)")
    return work[index::count]


# ---- recorders -----------------------------------------------------------------------
class FakeRecorder:
    """Writes synthetic clips through the real writer (no simulator)."""

    def __init__(self, num_variants=8, fail_clips=(), seconds=0.0):
        self.num_variants, self.fail_clips, self.seconds = num_variants, set(fail_clips), seconds

    def record(self, motion_path, out_dir, slim=True):
        import physics_dataset_io as IO
        clip_id = Path(motion_path).stem
        if clip_id in self.fail_clips:
            raise RuntimeError("fake recorder failure for %s" % clip_id)
        time.sleep(self.seconds)
        seed = int(hashlib.sha256(clip_id.encode()).hexdigest()[:8], 16)
        F, C, ctx = IO.synthetic_recording(clip_id, self.num_variants, 60 + 2 * (seed % 30), seed=seed % 1000,
                                           jerky=(seed % self.num_variants,))
        return IO.finalize_clip(F, C, ctx, out_dir, slim=slim)

    def close(self):
        pass


# ---- driver --------------------------------------------------------------------------
class Driver:
    def __init__(self, args, store_src, store_dst, recorder_factory, disk_free=None):
        self.a = args
        self.src, self.dst = store_src, store_dst
        self.recorder_factory = recorder_factory
        self.recorder = None
        self.disk_free = disk_free or (lambda: shutil.disk_usage(str(self.a.work_dir)).free)
        w = Path(args.work_dir)
        self.cache, self.out = w / "cache", w / "out"
        tag = "shard_%03d_of_%03d" % (args.shard, args.num_shards)
        self.ledger_path = w / "ledger" / (tag + ".jsonl")
        self.error_path = w / "logs" / ("errors_" + tag + ".jsonl")
        self.summary_path = w / "logs" / ("summary_" + tag + ".json")
        self.tag = tag
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.stop_reason = None
        self.counts = dict(recorded=0, uploaded=0, errors=0, skipped_done=0, skipped_errors=0)
        self.last_sync = time.time()
        self.run_id = uuid.uuid4().hex[:12]

    # -- bookkeeping
    def log_error(self, clip_id, stage, exc):
        self.counts["errors"] += 1
        append_jsonl(self.error_path, dict(
            time=now(), run_id=self.run_id, clip_id=clip_id, stage=stage, error=repr(exc),
            traceback=traceback.format_exc(limit=8)), self.lock)
        print("[%s] ERROR %s at %s: %r" % (now(), clip_id, stage, exc), flush=True)

    def sync_logs(self, force=False):
        if not force and time.time() - self.last_sync < self.a.sync_every_s:
            return
        self.last_sync = time.time()
        for p, rel in ((self.ledger_path, "ledger/" + self.ledger_path.name),
                       (self.error_path, "logs/" + self.error_path.name),
                       (self.summary_path, "logs/" + self.summary_path.name)):
            if p.is_file():
                try:
                    with self.lock:
                        snap = p.with_name(p.name + ".snap")
                        shutil.copyfile(p, snap)
                    self.dst.upload_file(snap, rel)
                    snap.unlink()
                except Exception as e:  # logs are best-effort; the clip data is what matters
                    print("[%s] log sync failed: %r" % (now(), e), flush=True)

    def write_summary(self, status):
        self.summary_path.parent.mkdir(parents=True, exist_ok=True)
        self.summary_path.write_text(json.dumps(dict(time=now(), status=status, shard=self.a.shard,
                                                     num_shards=self.a.num_shards, **self.counts), indent=2))

    def done_and_attempts(self):
        """Clips already finished (ledger or remote files) and failed-attempt counts."""
        import physics_dataset_io as IO
        done, attempts = set(), {}
        # Ledgers and error logs: local ones and the copies at --dest (a pod whose disk was lost).
        remote_dir = Path(self.a.work_dir) / "remote_logs"
        remote_dir.mkdir(parents=True, exist_ok=True)
        for rel in list(self.dst.list_tree("ledger")) + list(self.dst.list_tree("logs")):
            if rel.endswith(".jsonl"):
                sub = "ledger" if rel.startswith("shard_") else "logs"
                local = remote_dir / rel
                try:
                    self.dst.download("%s/%s" % (sub, rel), local)
                except Exception:
                    pass
        logs = list(Path(self.a.work_dir).glob("ledger/*.jsonl")) + list(remote_dir.glob("shard_*.jsonl"))
        for p in logs:
            for r in read_jsonl(p):
                if r.get("status") == "done":
                    done.add(r["clip_id"])
        tree = self.dst.list_tree("clips")
        by_clip = {}
        for rel, size in tree.items():
            parts = rel.split("/")
            if len(parts) == 2 and size > 0:
                by_clip.setdefault(parts[0], set()).add(parts[1])
        for cid, names in by_clip.items():
            if set(IO.clip_file_names(cid)) <= names:
                done.add(cid)
        seen = set()  # the same error can be in the local log and its uploaded copy
        for p in list(Path(self.a.work_dir).glob("logs/errors_*.jsonl")) + list(remote_dir.glob("errors_*.jsonl")):
            for r in read_jsonl(p):
                key = (r["clip_id"], r.get("run_id"), r["stage"], r["time"])
                if key not in seen:
                    seen.add(key)
                    attempts[r["clip_id"]] = attempts.get(r["clip_id"], 0) + 1
        return done, attempts

    def wait_for_disk(self, need_gb):
        """Block while free space is below the pause level; False if it falls below the stop level."""
        while not self.stop.is_set():
            free = self.disk_free() / GB
            if free < self.a.min_free_gb:
                self.stop_reason = "low_disk"
                self.stop.set()
                print("[%s] stopping: %.1f GB free < %.1f GB" % (now(), free, self.a.min_free_gb), flush=True)
                return False
            if free >= self.a.pause_free_gb + need_gb:
                return True
            time.sleep(self.a.poll_s)
        return False

    # -- threads
    def prefetch(self, todo, ready):
        try:
            for item in todo:
                if self.stop.is_set():
                    break
                if not self.wait_for_disk(0.1):
                    break
                local = self.cache / item["file"]
                try:
                    local.parent.mkdir(parents=True, exist_ok=True)
                    tmp = local.with_name(local.name + ".partial")
                    self.src.download(item["file"], tmp)
                    for key in ("sha256", "file_sha256"):
                        if item.get(key) and sha256_file(tmp) != item[key]:
                            raise ValueError("SHA-256 of downloaded clip differs from the manifest")
                    tmp.replace(local)
                    self.put(ready, (item, local))
                except Exception as e:
                    self.log_error(item["clip_id"], "download", e)
                    self.put(ready, (item, None))
        finally:
            self.put(ready, None, force=True)

    def put(self, q, value, force=False):
        while True:
            if self.stop.is_set() and not force:
                return
            try:
                q.put(value, timeout=self.a.poll_s)
                return
            except queue.Full:
                continue

    def uploader(self, pending):
        while True:
            item = pending.get()
            if item is None:
                return
            clip_dir = self.out / item["clip_id"]
            try:
                files = sorted(p for p in clip_dir.iterdir() if p.is_file())
                info = [dict(name=p.name, bytes=p.stat().st_size, sha256=sha256_file(p)) for p in files]
                ok = False
                for attempt in range(3):
                    self.dst.upload_dir(clip_dir, "clips/" + item["clip_id"])
                    if self.dst.verify_dir(clip_dir, "clips/" + item["clip_id"]):
                        ok = True
                        break
                    time.sleep(self.a.poll_s * (attempt + 1))
                if not ok:
                    raise RuntimeError("upload verification failed 3 times")
                append_jsonl(self.ledger_path, dict(
                    time=now(), clip_id=item["clip_id"], split=item.get("split"), status="done",
                    files=info, recorder_seconds=item.get("_seconds"), num_success=item.get("_num_success"),
                    num_variants=item.get("_num_variants"), warnings=item.get("_warnings", [])), self.lock)
                self.counts["uploaded"] += 1
            except Exception as e:
                self.log_error(item["clip_id"], "upload", e)
            finally:
                shutil.rmtree(clip_dir, ignore_errors=True)
            self.sync_logs()

    # -- main
    def run(self):
        import validate_physics_clip as VC
        a = self.a
        for d in (self.cache, self.out):
            d.mkdir(parents=True, exist_ok=True)
        # Leftovers of a killed run are incomplete by definition: redo them.
        for d in list(self.cache.iterdir()) + list(self.out.iterdir()):
            shutil.rmtree(d, ignore_errors=True) if d.is_dir() else d.unlink()

        work = shard(build_worklist(a.split_dir, a.splits.split(",")), a.shard, a.num_shards)
        if a.clips:
            wanted = set(a.clips.split(","))
            work = [w for w in work if w["clip_id"] in wanted]
        done, attempts = self.done_and_attempts()
        todo = []
        for w in work:
            if w["clip_id"] in done:
                self.counts["skipped_done"] += 1
            elif attempts.get(w["clip_id"], 0) >= a.max_attempts and not a.retry_errors:
                self.counts["skipped_errors"] += 1
            else:
                todo.append(w)
        if a.limit:
            todo = todo[: a.limit]
        print("[%s] %s: %d clips in shard, %d done, %d skipped after %d failed attempts, %d to do" % (
            now(), self.tag, len(work), self.counts["skipped_done"], self.counts["skipped_errors"],
            a.max_attempts, len(todo)), flush=True)

        ready = queue.Queue(maxsize=a.prefetch)
        pending = queue.Queue(maxsize=a.max_pending_uploads)
        tp = threading.Thread(target=self.prefetch, args=(todo, ready), daemon=True)
        tu = threading.Thread(target=self.uploader, args=(pending,), daemon=True)
        tp.start()
        tu.start()
        status = "finished"
        try:
            while True:
                got = ready.get()
                if got is None:
                    break
                item, local = got
                if local is None:
                    continue
                if self.stop.is_set():
                    break
                clip_dir = self.out / item["clip_id"]
                try:
                    if not self.wait_for_disk(a.clip_output_gb):
                        break
                    if self.recorder is None:
                        self.recorder = self.recorder_factory(local)
                    t = time.time()
                    rows, _ = self.recorder.record(local, clip_dir, slim=not a.full)
                    if any(r["clip_id"] != item["clip_id"] for r in rows):
                        raise RuntimeError("Recorded clip id differs from the manifest")
                    problems = VC.validate_clip_dir(clip_dir, item["clip_id"])
                    if problems:
                        raise RuntimeError("validation: " + "; ".join(problems))
                    item["_warnings"] = VC.clip_dir_warnings(clip_dir, item["clip_id"])
                    if item["_warnings"]:
                        print("[%s] WARNING %s: %s" % (now(), item["clip_id"], "; ".join(item["_warnings"])), flush=True)
                    item["_seconds"] = round(time.time() - t, 2)
                    item["_num_success"] = sum(bool(r["success_0p5m"]) for r in rows)
                    item["_num_variants"] = len(rows)
                    self.counts["recorded"] += 1
                    print("[%s] %s: %d/%d ok, %.1f s" % (now(), item["clip_id"], item["_num_success"],
                                                       len(rows), item["_seconds"]), flush=True)
                    self.put(pending, item, force=True)
                except Exception as e:
                    self.log_error(item["clip_id"], "record", e)
                    shutil.rmtree(clip_dir, ignore_errors=True)
                    if a.exit_on_record_error:
                        # e.g. a CUDA/PhysX error that leaves the simulator unusable: let the loop restart us.
                        self.stop_reason = "restart_after_error"
                        self.stop.set()
                finally:
                    if local.exists():
                        local.unlink()
                if a.restart_every and self.counts["recorded"] >= a.restart_every:
                    self.stop_reason = "restart"
                    self.stop.set()
                    break
        except KeyboardInterrupt:
            self.stop_reason = "interrupted"
            self.stop.set()
        finally:
            self.stop.set()
            self.put(pending, None, force=True)
            tu.join()
            while tp.is_alive():  # unblock the prefetcher if it waits on a full queue
                try:
                    ready.get(timeout=0.05)
                except queue.Empty:
                    pass
            if self.recorder is not None:
                self.recorder.close()
            for d in list(self.cache.iterdir()):
                d.unlink() if d.is_file() else shutil.rmtree(d, ignore_errors=True)
        if self.stop_reason in ("restart", "restart_after_error"):
            status = "restart"
        elif self.stop_reason == "low_disk":
            status = "low_disk"
        elif self.stop_reason == "interrupted":
            status = "interrupted"
        self.write_summary(status)
        self.sync_logs(force=True)
        print("[%s] %s: %s %s" % (now(), self.tag, status, self.counts), flush=True)
        return {"finished": EXIT_OK, "restart": EXIT_RESTART, "low_disk": EXIT_LOW_DISK}.get(status, EXIT_ERROR)


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recorder", choices=("isaacgym", "fake"), required=True)
    p.add_argument("--checkpoint", type=Path, help="Required for --recorder isaacgym.")
    p.add_argument("--split-dir", type=Path, required=True,
                   help="Folder with split_metadata.json and {train,validation,test}_manifest.jsonl (and *_ids.txt).")
    p.add_argument("--source", required=True, help="Corpus clips: rclone remote or local folder.")
    p.add_argument("--dest", required=True, help="Output: rclone remote or local folder.")
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--splits", default="test,validation,train", help="Order in which splits are recorded.")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--clips", default="", help="Comma list: only these clip ids (pilot).")
    p.add_argument("--limit", type=int, default=0, help="Record at most this many clips in this run.")
    p.add_argument("--full", action="store_true", help="Keep every field (not slim).")
    p.add_argument("--prefetch", type=int, default=8)
    p.add_argument("--max-pending-uploads", type=int, default=10)
    p.add_argument("--pause-free-gb", type=float, default=15.0)
    p.add_argument("--min-free-gb", type=float, default=10.0)
    p.add_argument("--clip-output-gb", type=float, default=0.5, help="Headroom needed to record one clip.")
    p.add_argument("--max-attempts", type=int, default=2, help="Skip clips that already failed this often.")
    p.add_argument("--retry-errors", action="store_true")
    p.add_argument("--exit-on-record-error", action="store_true",
                   help="Exit with 75 after a recording error so a fresh process retries (sim may be wedged).")
    p.add_argument("--restart-every", type=int, default=500, help="Exit with 75 after this many clips (0 = never).")
    p.add_argument("--sync-every-s", type=float, default=300.0)
    p.add_argument("--poll-s", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--action-filter", choices=("none", "ema", "butter2"), default="none",
                   help="Low-pass the PD targets at the physics rate (see tools/action_filter.py).")
    p.add_argument("--filter-cutoff-hz", type=float, default=None)
    p.add_argument("--pd-target-max-accel", type=float, default=None)
    p.add_argument("--fake-variants", type=int, default=8)
    p.add_argument("--fake-fail-clips", default="")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    if args.recorder == "isaacgym":
        if args.checkpoint is None:
            raise SystemExit("--checkpoint is required for --recorder isaacgym")
        # Isaac Gym must be imported before torch; run() imports the validator (torch)
        # before the first clip builds the recorder.
        from protomotions.utils.simulator_imports import import_simulator_before_torch
        import_simulator_before_torch("isaacgym")

        def factory(first_clip):
            from record_physics_dataset import PhysicsRecorder
            return PhysicsRecorder(args.checkpoint, first_clip, seed=args.seed, split_dir=args.split_dir,
                                   action_filter=args.action_filter, filter_cutoff_hz=args.filter_cutoff_hz,
                                   pd_target_max_accel=args.pd_target_max_accel)
    else:
        def factory(first_clip):
            return FakeRecorder(args.fake_variants, [c for c in args.fake_fail_clips.split(",") if c])

    drv = Driver(args, make_store(args.source), make_store(args.dest), factory)

    def on_term(signum, frame):
        drv.stop_reason = "interrupted"
        drv.stop.set()

    signal.signal(signal.SIGTERM, on_term)
    return drv.run()


if __name__ == "__main__":
    sys.exit(main())
