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
"""Record one corpus clip on all its body variants with the frozen MorphMimic policy.

Built from tools/record_morphology_physics.py for the MorphGen physics dataset.
Differences from that script:
- every variant in the clip file (all 128 bodies), full clip length, no step cap;
- state captured after every PhysX substep (60 Hz); the 30 Hz output is every
  second substep, which is exactly the state env.step() returns, so one rollout
  yields both rates with identical values on shared frames;
- root state, global body rotations/velocities, local joint rotations, binary
  contact flags, reference state at each sample time, the commanded reset state;
- positions stored in the clip's own frame (spawn offset removed, offset saved);
- per-rollout success at 0.5/0.3/0.2/0.1 m and jerk vs the reference.

Schema 2 (after the stage-1 check of 2026-12-05):
- joint torques are estimated from the PD law (pd_torque_Nm): the Isaac Gym
  DOF force sensor did not track the built-in PD drive in the stage-1 run;
- jerk is measured on joint rotations and body positions, not on DOF
  coordinates, which are exponential maps and can jump by 2*pi;
- contacts are split into ground contact (in contact and the body's collision
  geometry within GROUND_CONTACT_MARGIN_M of the terrain) and self-contact
  (self_collisions is on); the summed contact force is the ground reaction.

Isaac Gym applies reset states only at the next simulate(), so the state read
right after env.reset() is stale. Recorded frames therefore start at t = dt;
the commanded reset state is stored separately as initial_*.
"""
import argparse
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

THRESHOLDS = (0.5, 0.3, 0.2, 0.1)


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


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--motion-file", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--split-dir", type=Path, default=None, help="Folder with train/validation/test_ids.txt.")
    p.add_argument("--rates", default="30,60", help="Comma list from {30,60}.")
    p.add_argument("--max-shapes", type=int, default=0, help="0 = all variants (debug only otherwise).")
    p.add_argument("--seed", type=int, default=42)
    return p


def main():
    args = parser().parse_args()
    rates = sorted({int(r) for r in args.rates.split(",")})
    if not set(rates) <= {30, 60}:
        raise ValueError("--rates must be drawn from 30,60")
    checkpoint = args.checkpoint.resolve()
    motion_path = args.motion_file.resolve()
    config_path = checkpoint.parent / "resolved_configs_inference.pt"
    for path in (checkpoint, motion_path, config_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use a new, empty --output-dir.")
    t_start = time.time()

    from protomotions.utils.simulator_imports import import_simulator_before_torch
    import_simulator_before_torch("isaacgym")
    import numpy as np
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

    Fabric.seed_everything(args.seed)
    configs = torch.load(config_path, map_location="cpu", weights_only=False)
    robot, sim_config, env_config = configs["robot"], configs["simulator"], configs["env"]
    if "isaacgym" not in sim_config._target_:
        raise ValueError("Requires an Isaac Gym checkpoint.")
    apply_backward_compatibility_fixes(robot, sim_config, env_config)
    if robot.reset_noise is not None or getattr(sim_config, "domain_randomization", None) is not None:
        raise ValueError("Reset noise / domain randomization must be off for recording.")

    data = torch.load(motion_path, map_location="cpu", weights_only=False)
    clip_ids, all_assets = list(data["motion_clip_ids"]), list(data["motion_asset_ids"])
    if len(set(clip_ids)) != 1 or len(set(all_assets)) != len(all_assets):
        raise ValueError("Clip file must hold one clip with unique body variants.")
    clip_id = clip_ids[0]
    selected = sorted(range(len(all_assets)), key=lambda i: all_assets[i])
    if args.max_shapes:
        selected = selected[: args.max_shapes]
    asset_ids = [all_assets[i] for i in selected]
    betas = data["motion_betas"][selected].clone()
    gender_ids = data["motion_gender_ids"][selected].clone()
    genders = [data["motion_genders"][i] for i in selected]
    num_frames_ref = data["motion_num_frames"][selected].clone()
    asset_dir = Path(robot.asset.asset_root) / robot.asset.asset_folder_name
    asset_info_path = Path(robot.asset.asset_root) / robot.asset.asset_info_file
    asset_info = {row["asset_id"]: row for row in yaml.safe_load(open(asset_info_path))}
    for i, a in enumerate(asset_ids):
        if a not in asset_info or not np.allclose(betas[i].numpy(), asset_info[a]["betas"], atol=1e-5, rtol=0):
            raise ValueError("Motion/asset betas disagree: " + a)
        if genders[i] != asset_info[a]["gender"]:
            raise ValueError("Motion/asset gender disagree: " + a)
        if not (asset_dir / (a + "_smpl.xml")).is_file():
            raise FileNotFoundError(asset_dir / (a + "_smpl.xml"))
    del data

    motion_config = MotionLibConfig(
        motion_file=str(motion_path),
        get_motion_state_use_blend=configs["motion_lib"].get_motion_state_use_blend,
    )
    robot.asset.selected_asset_ids = asset_ids
    sim_config.num_envs = len(selected)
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
    decimation = int(sim.decimation)
    if decimation != 2:
        raise ValueError("Expected decimation 2 (60 Hz physics, 30 Hz control); got %d" % decimation)
    agent = get_class(configs["agent"]._target_)(config=configs["agent"], env=env, fabric=fabric, root_dir=checkpoint.parent)
    agent.setup()
    agent.load(str(checkpoint), load_env=False)
    agent.eval()
    t_built = time.time()

    dev = fabric.device
    dof_order = sim.data_conversion.dof_convert_to_common.cpu().numpy()
    body_order = sim.data_conversion.body_convert_to_common.cpu().numpy()
    props = {k: [] for k in ("effort", "stiffness", "damping", "armature", "friction")}
    masses = []
    for handle_env, actor in zip(sim._envs, sim._humanoid_handles):
        dp = sim._gym.get_actor_dof_properties(handle_env, actor)
        for k in props:
            props[k].append(torch.tensor(dp[k][dof_order].copy()))
        bodies = sim._gym.get_actor_rigid_body_properties(handle_env, actor)
        masses.append(torch.tensor([bodies[j].mass for j in body_order]))
    props = {k: torch.stack(v) for k, v in props.items()}
    masses = torch.stack(masses)

    motion_ids = torch.tensor(selected, device=dev)
    env_ids = torch.arange(len(selected), device=dev)
    lengths = env.motion_lib.get_motion_length(motion_ids).detach().cpu()
    steps = int(math.floor(float(lengths.max()) / env.dt + 1e-4))
    if not torch.allclose(lengths, lengths[0].expand_as(lengths)):
        raise ValueError("Variants differ in length; per-variant masking not implemented yet.")
    hinge = robot.kinematic_info.hinge_axes_map
    sub_dt = env.dt / decimation
    body_names = list(robot.kinematic_info.body_names)
    geom_pts, geom_rad = U.load_body_geoms([asset_dir / (a + "_smpl.xml") for a in asset_ids], body_names)
    geom_pts, geom_rad = geom_pts.to(dev), geom_rad.to(dev)

    # ---- hooks -------------------------------------------------------------
    submitted = {}
    original_apply_targets = sim._apply_simulator_pd_targets

    def record_targets(targets):
        submitted["last"] = targets[:, sim.data_conversion.dof_convert_to_common].clone()
        original_apply_targets(targets)

    sim._apply_simulator_pd_targets = record_targets

    reset_capture = {}
    original_reset_envs = sim.reset_envs

    def record_reset(new_states, new_object_states=None, env_ids=None):
        reset_capture["state"] = {k: getattr(new_states, k).detach().cpu().clone()
                                  for k in ("root_pos", "root_rot", "root_vel", "root_ang_vel", "dof_pos", "dof_vel")}
        return original_reset_envs(new_states, new_object_states, env_ids)

    sim.reset_envs = record_reset

    frames = {}
    sub_counter = {"n": 0}
    step_ctx = {"step": 0}

    def put(name, tensor):
        frames.setdefault(name, []).append(tensor.detach().to("cpu", copy=True))

    def ref_at(times):
        ref = env.motion_lib.get_motion_state(motion_ids, times)
        return ref

    def capture_substep():
        # Refresh is read-only; _physics_step refreshes again at the end of the loop.
        sim._refresh_sim_tensors()
        st = sim.get_robot_state()
        k = sub_counter["n"] + 1  # substep index after this simulate()
        t = torch.full((len(selected),), k * sub_dt, device=dev)
        ref = ref_at(t)
        # Offset from clip frame to world: same rule the mimic controller uses.
        offset = env.get_spawn_to_ref_pose_offset_with_terrain_height_correction(ref.rigid_body_pos)[:, 0, :]
        pos = st.rigid_body_pos - offset[:, None, :]
        err = (pos - ref.rigid_body_pos).norm(dim=-1)
        put("time_s", t)
        put("world_offset_m", offset)
        put("body_pos_m", pos)
        put("body_rot_xyzw", st.rigid_body_rot)
        put("body_vel_m_s", st.rigid_body_vel)
        put("body_ang_vel_rad_s", st.rigid_body_ang_vel)
        put("dof_pos_rad", st.dof_pos)
        put("dof_vel_rad_s", st.dof_vel)
        put("local_rot_xyzw", dof_to_local(st.dof_pos, hinge, True))
        put("contact_force_N", sim.get_bodies_contact_buf().rigid_body_contact_forces)
        # Lowest point of each body's collision geometry relative to the terrain under it.
        low = U.lowest_geom_points(st.rigid_body_pos, st.rigid_body_rot, geom_pts, geom_rad)
        put("ground_clearance_m", low[..., 2] - env.terrain.get_ground_heights(low[..., :2]))
        put("pd_target_rad", submitted["last"])
        put("ref_body_pos_m", ref.rigid_body_pos)
        put("ref_dof_pos_rad", ref.dof_pos)
        put("ref_dof_vel_rad_s", ref.dof_vel)
        put("body_pos_error_m", err)
        sub_counter["n"] = k
        return err

    original_simulate = sim._simulate

    def simulate_and_capture():
        original_simulate()
        capture_substep()

    # ---- rollout -----------------------------------------------------------
    control = {}

    def cput(name, tensor):
        control.setdefault(name, []).append(tensor.detach().to("cpu", copy=True))

    with torch.no_grad():
        env.motion_manager.motion_ids[:] = motion_ids
        env.motion_manager.motion_times[:] = 0
        obs, _ = env.reset(env_ids, sample_flat=True, disable_motion_resample=True)
        sim.reset_envs = original_reset_envs
        sim._simulate = simulate_and_capture
        for step in range(steps):
            step_ctx["step"] = step
            obs_td = agent.obs_dict_to_tensordict(agent.add_agent_info_to_obs(obs))
            actions = agent.model(obs_td).get("mean_action")
            if actions is None or not torch.isfinite(actions).all():
                raise RuntimeError("Policy returned no / nonfinite mean_action.")
            obs, _, done, terminated, _ = env.step(actions)
            if not torch.equal(env.motion_manager.motion_ids, motion_ids):
                raise RuntimeError("A motion was resampled mid-rollout.")
            # Cross-check: the controller's reference and current state equal our last substep.
            ctx_err = (env.context.current.rigid_body_pos - env.context.mimic.ref_state.rigid_body_pos).norm(dim=-1)
            cput("ctx_body_pos_error_m", ctx_err)
            cput("raw_action", actions)
            cput("processed_action", env._current_processed_action)
            cput("done_flag", done)
            cput("terminated_flag", terminated)
            cput("motion_time_s", env.motion_manager.motion_times)
            if step == 0:
                print("Error after first control step, worst body variant: %.4f m" % ctx_err.mean(-1).max(), flush=True)
            if (step + 1) % 50 == 0 or step + 1 == steps:
                print("step %d/%d mean err %.4f m" % (step + 1, steps, ctx_err.mean()), flush=True)
        sim._simulate = original_simulate
    t_rolled = time.time()

    # ---- assemble ----------------------------------------------------------
    F = {k: torch.stack(v, dim=1) for k, v in frames.items()}  # [N, S, ...] at 60 Hz
    C = {k: torch.stack(v, dim=1) for k, v in control.items()}  # [N, steps, ...] at 30 Hz
    del frames, control
    nsub = F["time_s"].shape[1]
    if nsub != steps * decimation:
        raise RuntimeError("Captured %d substeps, expected %d" % (nsub, steps * decimation))
    for k, v in F.items():
        if v.is_floating_point() and not torch.isfinite(v).all():
            raise RuntimeError("Nonfinite values in " + k)
    F["pd_torque_Nm"], F["torque_saturated"] = U.pd_torque(
        F["pd_target_rad"], F["dof_pos_rad"], F["dof_vel_rad_s"],
        props["stiffness"][:, None], props["damping"][:, None], props["effort"][:, None])
    F.update(U.split_contacts(F["contact_force_N"], F["ground_clearance_m"]))
    nb = len(body_names)
    ref_local_rot = U.exp_map_to_quat(F["ref_dof_pos_rad"].reshape(F["ref_dof_pos_rad"].shape[:2] + (-1, 3)))
    if ref_local_rot.shape[2] != nb - 1:
        raise RuntimeError("Expected one 3-DOF joint per non-root body.")
    # 30 Hz frames are the last substep of each control step; check they match env.step's view.
    err30 = F["body_pos_error_m"][:, decimation - 1::decimation]
    if not torch.allclose(err30, C["ctx_body_pos_error_m"], atol=1e-4):
        raise RuntimeError("Substep capture disagrees with env.step state (max diff %.2e)" %
                           (err30 - C["ctx_body_pos_error_m"]).abs().max())
    if not torch.allclose(F["time_s"][:, decimation - 1::decimation], C["motion_time_s"], atol=1e-4):
        raise RuntimeError("Sample clock disagrees with motion clock.")

    split_of = load_splits(args.split_dir)
    ckpt_sha = sha256(checkpoint)
    commit, dirty = git_state(Path(__file__).resolve().parents[1])
    rec_sha = sha256(Path(__file__))
    initial = reset_capture["state"]

    rows_by_rate = {}
    for rate in rates:
        stride = 60 // rate
        idx = slice(stride - 1, None, stride)
        e = F["body_pos_error_m"][:, idx].mean(-1)  # [N, T] mean over bodies
        # Success is judged at 30 Hz, like the evaluator; 60 Hz max reported alongside.
        e30 = F["body_pos_error_m"][:, decimation - 1::decimation].mean(-1)
        jerk = U.jerk_stats(F["local_rot_xyzw"][:, idx], ref_local_rot[:, idx],
                            F["body_pos_m"][:, idx], F["ref_body_pos_m"][:, idx], 1.0 / rate)
        rows = []
        for i, a in enumerate(asset_ids):
            over = (e30[i] > 0.5).nonzero()
            row = dict(
                clip_id=clip_id, mirrored=clip_id.startswith("M"), split=split_of.get(clip_id),
                asset_id=a, gender=genders[i], gender_id=int(gender_ids[i]), betas=betas[i].tolist(),
                rate_hz=rate, num_frames=int(e.shape[1]), ref_num_frames=int(num_frames_ref[i]),
                mean_error_m=float(e30[i].mean()), max_error_m=float(e30[i].max()),
                max_error_60hz_m=float(F["body_pos_error_m"][i].mean(-1).max()),
                first_step_over_0p5m=int(over[0]) + 1 if len(over) else None,
                terminated_any=bool(C["terminated_flag"][i].any()), done_any=bool(C["done_flag"][i].any()),
                mass_kg=float(masses[i].sum()), seed=args.seed,
                torque_saturated_frac=float(F["torque_saturated"][i, idx].float().mean()),
                ground_contact_frac=float(F["ground_contact_flag"][i, idx].any(-1).float().mean()),
            )
            row.update({k: float(v[i]) for k, v in jerk.items()})
            for th in THRESHOLDS:
                row["success_%sm" % str(th).replace(".", "p")] = bool(e30[i].max() <= th)
            rows.append(row)
        rows_by_rate[rate] = rows

    meta = dict(
        schema_version=2, ground_contact_margin_m=U.GROUND_CONTACT_MARGIN_M, clip_id=clip_id, num_variants=len(asset_ids), asset_ids=asset_ids,
        checkpoint=str(checkpoint), checkpoint_sha256=ckpt_sha, checkpoint_epoch=int(agent.current_epoch),
        config_sha256=sha256(config_path), motion_file=motion_path.name, motion_sha256=sha256(motion_path),
        asset_info_sha256=sha256(asset_info_path), recorder_sha256=rec_sha,
        recorder_git_commit=commit, recorder_git_dirty=dirty, seed=args.seed,
        sim_fps=int(round(1 / sub_dt)), decimation=decimation, control_dt_s=env.dt, physx_substeps=getattr(sim_config.sim, "substeps", None) if hasattr(sim_config, "sim") else None,
        body_names=list(robot.kinematic_info.body_names), dof_names=list(robot.kinematic_info.dof_names),
        local_rot_joint_names=list(robot.kinematic_info.body_names)[1:],
        conventions=[
            "World is Z-up, metres, radians. Quaternions are xyzw.",
            "Bodies and DOFs are in ProtoMotions common order (body_names, dof_names).",
            "Positions (body_pos_m, ref_body_pos_m) are in the clip's own frame: world minus world_offset_m.",
            "Root state = body 0 (Pelvis) of body_pos_m/body_rot_xyzw/body_vel_m_s/body_ang_vel_rad_s.",
            "local_rot_xyzw: 23 articulated joints (body_names[1:]), from dof_pos via dof_to_local.",
            "Frames start at t = 1/rate; the commanded reset state (t = 0) is initial_*.",
            "Velocities are world-frame, from PhysX.",
            "dof_pos_rad: each joint's 3 DOFs are an exponential map; theta and theta - 2*pi give the same rotation, so use local_rot_xyzw for anything rotational.",
            "pd_torque_Nm: PD-law estimate kp * rot_error(dof_pos -> pd_target) - kd * dof_vel, clipped to effort_limit_Nm (torque_saturated where clipped). The DOF force sensor is not saved: in the stage-1 run it read about 0.2 Nm and did not track the PD drive.",
            "contact_force_N: PhysX net contact force per body, ground plus self-collision.",
            "ground_clearance_m: lowest point of the body's collision geom minus terrain height under it (negative = penetration).",
            "ground_contact_flag = |contact force| > 0.01 N and ground_clearance_m < ground_contact_margin_m; self_contact_flag = in contact otherwise.",
            "ground_reaction_force_N: contact_force_N summed over bodies (self-collision pairs cancel). PhysX reports the last substep, so it is noisy frame to frame.",
            "Jerk (rollouts.jsonl): mean norm of the angular jerk of local_rot_xyzw (rad/s^3) and linear jerk of body_pos_m (m/s^3) at the file's rate, recorded and reference, and their ratios.",
            "pd_target_rad is the target submitted to PhysX; constant within a control step.",
            "raw_action / processed_action / done / terminated are per control step (30 Hz).",
            "Success uses the 30 Hz mean-over-bodies position error, as the evaluator does.",
        ],
        timing_s=dict(build=t_built - t_start, rollout=t_rolled - t_built),
    )

    per_variant = dict(
        asset_ids=asset_ids, betas=betas, gender_ids=gender_ids, body_mass_kg=masses,
        effort_limit_Nm=props["effort"], pd_stiffness=props["stiffness"], pd_damping=props["damping"],
        armature=props["armature"], joint_friction=props["friction"],
        initial_root_pos_world_m=initial["root_pos"], initial_root_rot_xyzw=initial["root_rot"],
        initial_root_vel_m_s=initial["root_vel"], initial_root_ang_vel_rad_s=initial["root_ang_vel"],
        initial_dof_pos_rad=initial["dof_pos"], initial_dof_vel_rad_s=initial["dof_vel"],
    )
    for rate in rates:
        stride = 60 // rate
        idx = slice(stride - 1, None, stride)
        ok = torch.tensor([r["success_0p5m"] for r in rows_by_rate[rate]])
        for tag, mask in (("", ok), ("_failed", ~ok)):
            if not mask.any():
                continue
            sel = mask.nonzero().squeeze(1)
            out = {k: v[sel][:, idx].contiguous() for k, v in F.items() if k != "time_s"}
            out["time_s"] = F["time_s"][0, idx].clone()
            for k in ("raw_action", "processed_action", "done_flag", "terminated_flag"):
                out[k + "_30hz"] = C[k][sel].contiguous()
            for k, v in per_variant.items():
                out[k] = [v[j] for j in sel.tolist()] if isinstance(v, list) else v[sel].clone()
            out["metadata"] = dict(meta, rate_hz=rate, kept="success_0p5m" if not tag else "failed_0p5m")
            name = "%s_%dhz%s.pt" % (clip_id, rate, tag)
            tmp = output / (name + ".tmp")
            torch.save(out, tmp)
            tmp.replace(output / name)
        with open(output / ("%s_%dhz_rollouts.jsonl" % (clip_id, rate)), "w") as s:
            for r in rows_by_rate[rate]:
                s.write(json.dumps(r) + "\n")
    meta["timing_s"]["total"] = time.time() - t_start
    with open(output / ("%s_metadata.json" % clip_id), "w") as s:
        json.dump(meta, s, indent=2)
    print("Saved %s: %d variants, %d control steps, timing %s" % (clip_id, len(asset_ids), steps, meta["timing_s"]), flush=True)
    if hasattr(sim, "shutdown"):
        sim.shutdown()


if __name__ == "__main__":
    main()
