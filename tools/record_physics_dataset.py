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
"""Record corpus clips on all their body variants with the frozen MorphMimic policy.

Library + CLI. `PhysicsRecorder` builds the Isaac Gym env and loads the policy
once, then records any number of clips by swapping the motion library in place
(MotionLib.load_from_file + motion_manager.on_motion_lib_reloaded, the same
mechanism evaluate_test_split.py uses). Every clip must have the same body set.
tools/run_physics_dataset.py drives it over the corpus; the CLI below records
one or more local clip files.

Built from tools/record_morphology_physics.py:
- every variant in the clip file (all 128 bodies), full clip length, no step cap;
- state captured after every PhysX substep (60 Hz). The 30 Hz control-step
  states are every second frame (checked against env.step each rollout);
- positions stored in the clip's own frame (spawn offset removed, offset saved).

Schema history:
- 2 (2026-12-08): PD-law torque instead of the DOF force sensor (which did not
  track the built-in PD drive), jerk on rotations/positions instead of DOF
  coordinates (exponential maps can jump by 2*pi), ground vs self contact.
- 3 (2026-12-09): slim clip files at 60 Hz only, successes and failures in one
  file with a success mask; derived quantities and per-variant physics
  summaries are computed in tools/physics_dataset_io.finalize_clip before
  slimming. `--full` keeps every field (schema 103).

Isaac Gym applies reset states only at the next simulate(), so the state read
right after env.reset() is stale. Recorded frames therefore start at t = dt;
the commanded reset state is stored separately as initial_*.

Action filter (2026-12-16, option A of the chatter fix, see tools/action_filter.py):
`--action-filter ema|butter2 --filter-cutoff-hz F` low-passes the policy's PD
targets once per physics substep before PhysX sees them; `--pd-target-max-accel`
turns on the simulator's existing PD-target acceleration clamp (off in training).
Both default off, which records exactly as the pilot did. The settings are
stored in the metadata under `action_filter`.

Status: the refactor (persistent env, motion-lib swap, finalize_clip) has been
checked on CPU only, through the shared finalize/validate path; run it on one
clip in Isaac Gym and compare with the stage-1 numbers before the pilot.
"""
import argparse
import hashlib
import math
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_state(repo):
    try:
        commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip())
        return commit, dirty
    except Exception:
        return None, None


def load_splits(split_dir):
    split_of = {}
    if split_dir is None:
        return split_of
    for name in ("train", "validation", "test"):
        for line in open(Path(split_dir) / f"{name}_ids.txt"):
            if line.strip():
                split_of[line.strip()] = name
    return split_of


class PhysicsRecorder:
    """Isaac Gym env + frozen policy, built once; `record()` runs one clip."""

    def __init__(self, checkpoint, first_motion_file, seed=42, split_dir=None, max_shapes=0,
                 action_filter="none", filter_cutoff_hz=None, pd_target_max_accel=None):
        t_start = time.time()
        checkpoint = Path(checkpoint).resolve()
        first_motion_file = Path(first_motion_file).resolve()
        config_path = checkpoint.parent / "resolved_configs_inference.pt"
        for path in (checkpoint, first_motion_file, config_path):
            if not path.is_file():
                raise FileNotFoundError(path)

        from protomotions.utils.simulator_imports import import_simulator_before_torch
        import_simulator_before_torch("isaacgym")
        import torch
        import yaml
        from lightning.fabric import Fabric
        from protomotions.components.motion_lib import MotionLibConfig
        from protomotions.robot_configs.base import ControlType
        from protomotions.utils.component_builder import build_all_components
        from protomotions.utils.hydra_replacement import get_class
        from protomotions.utils.inference_utils import apply_backward_compatibility_fixes
        from protomotions.simulator.base_simulator.utils import convert_friction_for_simulator
        from protomotions.envs.obs.humanoid import dof_to_local
        import physics_dataset_utils as U
        import action_filter as AF

        self.torch, self.U, self.dof_to_local = torch, U, dof_to_local
        self.seed = seed
        Fabric.seed_everything(seed)
        configs = torch.load(config_path, map_location="cpu", weights_only=False)
        robot, sim_config, env_config = configs["robot"], configs["simulator"], configs["env"]
        if "isaacgym" not in sim_config._target_:
            raise ValueError("Requires an Isaac Gym checkpoint.")
        apply_backward_compatibility_fixes(robot, sim_config, env_config)
        if robot.reset_noise is not None or getattr(sim_config, "domain_randomization", None) is not None:
            raise ValueError("Reset noise / domain randomization must be off for recording.")
        self.env_config = env_config

        asset_dir = Path(robot.asset.asset_root) / robot.asset.asset_folder_name
        self.asset_info_path = Path(robot.asset.asset_root) / robot.asset.asset_info_file
        self.asset_info = {row["asset_id"]: row for row in yaml.safe_load(open(self.asset_info_path))}
        all_assets = list(torch.load(first_motion_file, map_location="cpu", weights_only=False)["motion_asset_ids"])
        asset_ids = sorted(all_assets)
        if max_shapes:
            asset_ids = asset_ids[:max_shapes]
        for a in asset_ids:
            if not (asset_dir / (a + "_smpl.xml")).is_file():
                raise FileNotFoundError(asset_dir / (a + "_smpl.xml"))
        self.asset_ids = asset_ids
        self.first_motion_file = first_motion_file

        motion_config = MotionLibConfig(
            motion_file=str(first_motion_file),
            get_motion_state_use_blend=configs["motion_lib"].get_motion_state_use_blend,
        )
        robot.asset.selected_asset_ids = asset_ids
        sim_config.num_envs = len(asset_ids)
        sim_config.headless = True
        fabric = Fabric(accelerator="gpu", devices=1, num_nodes=1, loggers=[], callbacks=[])
        fabric.launch()
        terrain_config, sim_config = convert_friction_for_simulator(configs["terrain"], sim_config)
        components = build_all_components(
            terrain_config=terrain_config, scene_lib_config=configs["scene_lib"],
            motion_lib_config=motion_config, simulator_config=sim_config,
            robot_config=robot, device=fabric.device, morphology_asset_ids=asset_ids,
        )
        env = get_class(env_config._target_)(config=env_config, robot_config=robot, device=fabric.device, **components)
        sim = env.simulator
        if list(sim.env_id_to_asset_name) != asset_ids:
            raise RuntimeError("Simulator env-to-body assignment does not match.")
        if sim.control_type != ControlType.BUILT_IN_PD:
            raise ValueError("Requires built-in PD control.")
        if getattr(sim, "_push_enabled", False):
            raise ValueError("Push randomization must be off.")
        if pd_target_max_accel is not None:
            sim.config.pd_target_max_accel = float(pd_target_max_accel)
        self.decimation = int(sim.decimation)
        if self.decimation != 2:
            raise ValueError("Expected decimation 2 (60 Hz physics, 30 Hz control); got %d" % self.decimation)
        agent = get_class(configs["agent"]._target_)(config=configs["agent"], env=env, fabric=fabric, root_dir=checkpoint.parent)
        agent.setup()
        agent.load(str(checkpoint), load_env=False)
        agent.eval()
        self.env, self.sim, self.agent, self.robot, self.dev = env, sim, agent, robot, fabric.device
        self.checkpoint, self.config_path = checkpoint, config_path
        self.loaded_motion_file = first_motion_file

        dof_order = sim.data_conversion.dof_convert_to_common.cpu().numpy()
        body_order = sim.data_conversion.body_convert_to_common.cpu().numpy()
        props = {k: [] for k in ("effort", "stiffness", "damping", "armature")}
        masses = []
        for handle_env, actor in zip(sim._envs, sim._humanoid_handles):
            dp = sim._gym.get_actor_dof_properties(handle_env, actor)
            for k in props:
                props[k].append(torch.tensor(dp[k][dof_order].copy()))
            bodies = sim._gym.get_actor_rigid_body_properties(handle_env, actor)
            masses.append(torch.tensor([bodies[j].mass for j in body_order]))
        self.props = {k: torch.stack(v) for k, v in props.items()}
        self.masses = torch.stack(masses)
        self.hinge = robot.kinematic_info.hinge_axes_map
        self.sub_dt = env.dt / self.decimation
        self.filter = AF.make_filter(action_filter, filter_cutoff_hz, self.sub_dt)
        self.filter_info = dict(self.filter.describe(), applied_to="pd_targets", rate_hz=int(round(1 / self.sub_dt)),
                                pd_target_max_accel=sim.config.pd_target_max_accel)
        self.body_names = list(robot.kinematic_info.body_names)
        self.dof_names = list(robot.kinematic_info.dof_names)
        geom_pts, geom_rad = U.load_body_geoms([asset_dir / (a + "_smpl.xml") for a in asset_ids], self.body_names)
        self.geom_pts, self.geom_rad = geom_pts.to(self.dev), geom_rad.to(self.dev)
        self.env_ids = torch.arange(len(asset_ids), device=self.dev)
        self._rng_state = None  # saved at the first record(), restored before every later one

        # ---- hooks (installed once; capture only while a rollout runs) -----
        self.submitted = {}
        original_apply_targets = sim._apply_simulator_pd_targets

        def record_targets(targets):
            # Called once per control step with the policy's targets (simulator DOF order).
            # Without a filter they go straight to PhysX, as in training. With one, the
            # substep wrapper in record() filters and applies them before every simulate().
            self.submitted["raw"] = targets.clone()
            if self.filter.kind == "none":
                self.submitted["last"] = targets[:, sim.data_conversion.dof_convert_to_common].clone()
                original_apply_targets(targets)

        self._original_apply_targets = original_apply_targets
        sim._apply_simulator_pd_targets = record_targets
        self.reset_capture = {}
        self._original_reset_envs = sim.reset_envs

        def record_reset(new_states, new_object_states=None, env_ids=None):
            self.reset_capture["state"] = {k: getattr(new_states, k).detach().cpu().clone()
                                           for k in ("root_pos", "root_rot", "root_vel", "root_ang_vel", "dof_pos", "dof_vel")}
            return self._original_reset_envs(new_states, new_object_states, env_ids)

        self._record_reset = record_reset
        self._original_simulate = sim._simulate

        self.split_of = load_splits(split_dir)
        self.ckpt_sha = sha256(checkpoint)
        self.commit, self.dirty = git_state(Path(__file__).resolve().parents[1])
        self.rec_sha = sha256(Path(__file__))
        self.io_sha = sha256(Path(__file__).resolve().parent / "physics_dataset_io.py")
        self.build_s = time.time() - t_start

    # ---- per clip --------------------------------------------------------------
    def _get_rng_state(self):
        import random
        import numpy as np
        torch = self.torch
        return dict(py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)

    def _set_rng_state(self, state):
        import random
        import numpy as np
        torch = self.torch
        random.setstate(state["py"])
        np.random.set_state(state["np"])
        torch.set_rng_state(state["torch"])
        if state["cuda"] is not None:
            torch.cuda.set_rng_state_all(state["cuda"])

    def _clip_variants(self, motion_path):
        """Map env i (body asset_ids[i]) to its motion index in the clip file."""
        import numpy as np
        torch = self.torch
        data = torch.load(motion_path, map_location="cpu", weights_only=False)
        clip_ids, all_assets = list(data["motion_clip_ids"]), list(data["motion_asset_ids"])
        if len(set(clip_ids)) != 1 or len(set(all_assets)) != len(all_assets):
            raise ValueError("Clip file must hold one clip with unique body variants.")
        where = {a: i for i, a in enumerate(all_assets)}
        missing = [a for a in self.asset_ids if a not in where]
        if missing:
            raise ValueError("Clip file lacks bodies the env was built with: %s" % missing[:5])
        selected = [where[a] for a in self.asset_ids]
        betas = data["motion_betas"][selected].clone()
        genders = [data["motion_genders"][i] for i in selected]
        for i, a in enumerate(self.asset_ids):
            if not np.allclose(betas[i].numpy(), self.asset_info[a]["betas"], atol=1e-5, rtol=0):
                raise ValueError("Motion/asset betas disagree: " + a)
            if genders[i] != self.asset_info[a]["gender"]:
                raise ValueError("Motion/asset gender disagree: " + a)
        return dict(clip_id=clip_ids[0], selected=selected, betas=betas, genders=genders,
                    gender_ids=data["motion_gender_ids"][selected].clone(),
                    ref_num_frames=data["motion_num_frames"][selected].clone())

    def _load_motion(self, motion_path):
        if motion_path == self.loaded_motion_file:
            return
        lib = self.env.motion_lib
        lib.load_from_file(str(motion_path))
        lib.motion_file = str(motion_path)
        lib._asset_id_to_motion_ids_cache = None
        lib._clip_id_to_motion_ids_cache = None
        if getattr(self.env_config, "ref_contact_smooth_window", 0) > 0:
            lib.smooth_contacts(self.env_config.ref_contact_smooth_window)
        self.env.motion_manager.on_motion_lib_reloaded()
        self.loaded_motion_file = motion_path

    def record(self, motion_path, out_dir, slim=True):
        """Record one clip file into out_dir. Returns (rollout rows, written paths)."""
        import physics_dataset_io as IO
        torch, U, env, sim, agent = self.torch, self.U, self.env, self.sim, self.agent
        t0 = time.time()
        motion_path = Path(motion_path).resolve()
        info = self._clip_variants(motion_path)
        self._load_motion(motion_path)
        V, dev, dec = len(self.asset_ids), self.dev, self.decimation
        motion_ids = torch.tensor(info["selected"], device=dev)
        lengths = env.motion_lib.get_motion_length(motion_ids).detach().cpu()
        if not torch.allclose(lengths, lengths[0].expand_as(lengths)):
            raise ValueError("Variants differ in length; per-variant masking not implemented yet.")
        steps = int(math.floor(float(lengths.max()) / env.dt + 1e-4))

        frames, control = {}, {}
        sub_counter = {"n": 0}

        def put(name, tensor):
            frames.setdefault(name, []).append(tensor.detach().to("cpu", copy=True))

        def cput(name, tensor):
            control.setdefault(name, []).append(tensor.detach().to("cpu", copy=True))

        def capture_substep():
            # Refresh is read-only; _physics_step refreshes again at the end of the loop.
            sim._refresh_sim_tensors()
            st = sim.get_robot_state()
            k = sub_counter["n"] + 1  # substep index after this simulate()
            t = torch.full((V,), k * self.sub_dt, device=dev)
            ref = env.motion_lib.get_motion_state(motion_ids, t)
            # Offset from clip frame to world: same rule the mimic controller uses.
            offset = env.get_spawn_to_ref_pose_offset_with_terrain_height_correction(ref.rigid_body_pos)[:, 0, :]
            pos = st.rigid_body_pos - offset[:, None, :]
            put("time_s", t)
            put("world_offset_m", offset)
            put("body_pos_m", pos)
            put("body_rot_xyzw", st.rigid_body_rot)
            put("body_vel_m_s", st.rigid_body_vel)
            put("body_ang_vel_rad_s", st.rigid_body_ang_vel)
            put("dof_pos_rad", st.dof_pos)
            put("dof_vel_rad_s", st.dof_vel)
            put("local_rot_xyzw", self.dof_to_local(st.dof_pos, self.hinge, True))
            put("contact_force_N", sim.get_bodies_contact_buf().rigid_body_contact_forces)
            low = U.lowest_geom_points(st.rigid_body_pos, st.rigid_body_rot, self.geom_pts, self.geom_rad)
            put("ground_clearance_m", low[..., 2] - env.terrain.get_ground_heights(low[..., :2]))
            put("pd_target_rad", self.submitted["last"])
            put("ref_body_pos_m", ref.rigid_body_pos)
            put("ref_dof_pos_rad", ref.dof_pos)
            put("ref_dof_vel_rad_s", ref.dof_vel)
            put("body_pos_error_m", (pos - ref.rigid_body_pos).norm(dim=-1))
            sub_counter["n"] = k

        def simulate_and_capture():
            if self.filter.kind != "none":
                targets = self.filter.step(self.submitted["raw"]).contiguous()
                self.submitted["last"] = targets[:, sim.data_conversion.dof_convert_to_common].clone()
                self._original_apply_targets(targets)
            self._original_simulate()
            capture_substep()

        self.reset_capture.clear()
        # A clip must record the same whatever ran before it in this process:
        # - Spawn points are drawn from numpy's RNG at reset (and float32 physics far from
        #   the origin isn't translation-invariant), so every clip starts from the RNG state
        #   the first clip saw.
        # - Isaac Gym applies a reset only at the next simulate(), so the observation built
        #   in env.reset() reads the previous clip's last body poses. Prime first: reset to
        #   this clip's first pose, hold it with PD targets for one substep (not recorded),
        #   then reset again for real. The step-0 observation then depends only on this clip.
        # PhysX keeps some internal state across resets that Isaac Gym can't clear: on
        # M004501 recorded 1st and 3rd in one process, 119/128 bodies were bit-identical
        # and 9 differed by 0.1-8 cm (more priming substeps did not help). Only one clip
        # per process is bit-exact.
        if self._rng_state is None:
            self._rng_state = self._get_rng_state()
        with torch.no_grad():
            self._set_rng_state(self._rng_state)
            env.motion_manager.motion_ids[:] = motion_ids
            env.motion_manager.motion_times[:] = 0
            env.reset(self.env_ids, sample_flat=True, disable_motion_resample=True)
            hold = sim.get_robot_state().dof_pos[:, sim.data_conversion.dof_convert_to_sim]
            self._original_apply_targets(hold.contiguous())
            self._original_simulate()
            sim._refresh_sim_tensors()
            self._set_rng_state(self._rng_state)
            env.motion_manager.motion_ids[:] = motion_ids
            env.motion_manager.motion_times[:] = 0
            sim.reset_envs = self._record_reset
            try:
                obs, _ = env.reset(self.env_ids, sample_flat=True, disable_motion_resample=True)
            finally:
                sim.reset_envs = self._original_reset_envs
            self.filter.reset()  # starts from this clip's first policy target
            sim._simulate = simulate_and_capture
            try:
                for step in range(steps):
                    obs_td = agent.obs_dict_to_tensordict(agent.add_agent_info_to_obs(obs))
                    actions = agent.model(obs_td).get("mean_action")
                    if actions is None:
                        raise RuntimeError("Policy returned no mean_action.")
                    # A nonfinite body is a failed variant (finalize_clip marks it); zero its
                    # action so it can't poison PhysX for the others.
                    actions = torch.nan_to_num(actions, nan=0.0, posinf=0.0, neginf=0.0)
                    obs, _, done, terminated, _ = env.step(actions)
                    if not torch.equal(env.motion_manager.motion_ids, motion_ids):
                        raise RuntimeError("A motion was resampled mid-rollout.")
                    ctx_err = (env.context.current.rigid_body_pos - env.context.mimic.ref_state.rigid_body_pos).norm(dim=-1)
                    cput("ctx_body_pos_error_m", ctx_err)
                    cput("raw_action", actions)
                    cput("processed_action", env._current_processed_action)
                    cput("done_flag", done)
                    cput("terminated_flag", terminated)
                    cput("motion_time_s", env.motion_manager.motion_times)
            finally:
                sim._simulate = self._original_simulate
        t_rolled = time.time()

        F = {k: torch.stack(v, dim=1) for k, v in frames.items()}  # [V, S, ...] at 60 Hz
        C = {k: torch.stack(v, dim=1) for k, v in control.items()}  # [V, steps, ...] at 30 Hz
        if F["time_s"].shape[1] != steps * dec:
            raise RuntimeError("Captured %d substeps, expected %d" % (F["time_s"].shape[1], steps * dec))
        # 30 Hz frames are the last substep of each control step; check against env.step's view.
        # Tolerance 1 mm: the two errors are computed differently in float32 with bodies up to
        # ~240 m from the origin (clip 014404 differed by 0.12 mm on a 0.88 m error), while a
        # capture one substep off would differ by millimetres to centimetres.
        err30 = F["body_pos_error_m"][:, dec - 1::dec]
        fin = torch.isfinite(err30).all(-1).all(-1) & torch.isfinite(C["ctx_body_pos_error_m"]).all(-1).all(-1)
        if fin.any() and not torch.allclose(err30[fin], C["ctx_body_pos_error_m"][fin], atol=1e-3):
            raise RuntimeError("Substep capture disagrees with env.step state (max diff %.2e)" %
                               (err30[fin] - C["ctx_body_pos_error_m"][fin]).abs().max())
        if not torch.allclose(F["time_s"][:, dec - 1::dec], C["motion_time_s"], atol=1e-4):
            raise RuntimeError("Sample clock disagrees with motion clock.")
        for k in ("ctx_body_pos_error_m", "motion_time_s"):
            C.pop(k)

        initial = self.reset_capture["state"]
        ctx = dict(
            clip_id=info["clip_id"], split=self.split_of.get(info["clip_id"]), asset_ids=list(self.asset_ids),
            genders=info["genders"], gender_ids=info["gender_ids"], betas=info["betas"],
            ref_num_frames=info["ref_num_frames"], masses=self.masses, props=self.props,
            initial=initial, decimation=dec, seed=self.seed, body_names=self.body_names, dof_names=self.dof_names,
            metadata=dict(
                checkpoint=str(self.checkpoint), checkpoint_sha256=self.ckpt_sha,
                checkpoint_epoch=int(agent.current_epoch), config_sha256=sha256(self.config_path),
                motion_file=motion_path.name, motion_sha256=sha256(motion_path),
                asset_info_sha256=sha256(self.asset_info_path), recorder_sha256=self.rec_sha,
                io_sha256=self.io_sha, recorder_git_commit=self.commit, recorder_git_dirty=self.dirty,
                seed=self.seed, sim_fps=int(round(1 / self.sub_dt)), control_dt_s=env.dt,
                ground_contact_margin_m=U.GROUND_CONTACT_MARGIN_M,
                action_filter=self.filter_info,
                conventions=CONVENTIONS,
                timing_s=dict(env_build_once=self.build_s, rollout=t_rolled - t0),
            ),
        )
        rows, files = IO.finalize_clip(F, C, ctx, out_dir, slim=slim)
        return rows, files

    def close(self):
        if hasattr(self.sim, "shutdown"):
            self.sim.shutdown()


CONVENTIONS = [
    "World is Z-up, metres, radians. Quaternions are xyzw.",
    "Bodies and DOFs are in ProtoMotions common order (body_names, dof_names).",
    "60 Hz frames start at t = 1/60 s; frames 1, 3, 5, ... (0-based) are the 30 Hz control-step states.",
    "body_pos_m is in the clip's own frame: world minus world_offset_m (per variant, constant on flat terrain).",
    "Root state = body 0 (Pelvis): body_pos_m[..., 0, :] and root_rot_xyzw.",
    "dof_pos_rad: each joint's 3 DOFs are an exponential map; theta and theta - 2*pi give the same rotation. "
    "Local joint rotations are exp_map_to_quat(dof_pos) (physics_dataset_io.local_rot_from_dof); global body "
    "rotations follow from the root rotation along the parent chain (global_rot_from_local).",
    "ground_contact_bits: bit j set = body j has PhysX contact force > 0.01 N and the lowest point of its collision "
    "geometry is within ground_contact_margin_m of the terrain.",
    "success_0p5m: the 30 Hz mean-over-bodies position error never exceeds 0.5 m (as the MorphMimic evaluator).",
    "Rollout rows: jerk (60 Hz and _30hz), success at 0.5/0.3/0.2/0.1 m, failure_reason, and summaries of fields "
    "not stored per frame: PD-law torque (kp * rot_error - kd * dof_vel, clipped to the effort limit), "
    "torque saturation, mechanical work, ground reaction force over body weight, contact fractions.",
]


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--motion-file", type=Path, nargs="+", required=True, help="One or more per-clip corpus files.")
    p.add_argument("--output-dir", type=Path, required=True, help="Each clip goes to <output-dir>/<clip_id>/.")
    p.add_argument("--split-dir", type=Path, default=None, help="Folder with train/validation/test_ids.txt.")
    p.add_argument("--full", action="store_true", help="Keep every recorded field (debugging, effort studies).")
    p.add_argument("--max-shapes", type=int, default=0, help="0 = all variants (debug only otherwise).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--action-filter", choices=("none", "ema", "butter2"), default="none",
                   help="Low-pass the PD targets at the physics rate before PhysX (default none = as trained).")
    p.add_argument("--filter-cutoff-hz", type=float, default=None, help="Cutoff for --action-filter.")
    p.add_argument("--pd-target-max-accel", type=float, default=None,
                   help="Turn on the simulator's PD-target acceleration clamp (rad per control step^2).")
    return p


def main():
    args = parser().parse_args()
    rec = PhysicsRecorder(args.checkpoint, args.motion_file[0], seed=args.seed,
                          split_dir=args.split_dir, max_shapes=args.max_shapes,
                          action_filter=args.action_filter, filter_cutoff_hz=args.filter_cutoff_hz,
                          pd_target_max_accel=args.pd_target_max_accel)
    try:
        for motion_file in args.motion_file:
            clip_id = motion_file.stem
            out = args.output_dir.resolve() / clip_id
            if out.exists() and any(out.iterdir()):
                raise ValueError("Output folder %s is not empty." % out)
            t = time.time()
            rows, files = rec.record(motion_file, out, slim=not args.full)
            ok = sum(r["success_0p5m"] for r in rows)
            print("Saved %s: %d/%d variants succeeded, %.1f s, %s" % (clip_id, ok, len(rows), time.time() - t,
                                                                    [f.name for f in files]), flush=True)
    finally:
        rec.close()


if __name__ == "__main__":
    main()
