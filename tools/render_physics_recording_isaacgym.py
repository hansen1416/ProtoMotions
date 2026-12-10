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
"""Replay a recorded physics clip (slim schema 3) in Isaac Gym and write an MP4.

Kinematic replay of what the policy did, not a new simulation: every frame the
recorded root pose and DOF positions are pushed into the simulator (gravity off,
self-collisions off, torque control, zero actions, zero velocities), stepped once
and rendered. Built from tools/render_motionlib_video.py (Xvfb, viewer capture,
ffmpeg) with the fixed wide camera of protomotions/record_video_mor.py.
Plan: morph_gen context/physics-pipeline-plan.md Section 2.

- One env per selected body, laid out on a grid (12 x 11 for 128), ordered by
  gender then mass. Each body starts in its own cell: the layout offset is the grid
  cell minus the body's frame-0 root xy, so the recorded drift is kept.
- Readback check: after each frame the rigid-body positions are read back and
  compared with body_pos_m + offset; the max is printed (should be ~1 mm or less).
- Failed variants (success_0p5m false) are tinted red. Optional blue markers on
  bodies whose ground_contact_bits bit is set (--contact-markers) and red reference
  markers from the corpus clip (--reference-clip).
- No text in the frame. A sidecar <video>_bodies.csv lists grid row/column, asset
  id, gender, mass, success, max error and jerk ratios from the rollout rows.

Example:
    python tools/render_physics_recording_isaacgym.py \\
        --pt /workspace/check_slim/M004501/M004501_60hz.pt \\
        --output /workspace/videos/M004501_all.mp4 --variants all
"""


def create_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--pt", type=str, required=True, help="Slim clip file <clip>_60hz.pt.")
    p.add_argument("--output", type=str, required=True, help="Output MP4 path.")
    p.add_argument("--variants", type=str, default="all",
                   help="all | lightest-heaviest (lightest and heaviest body of each gender) | failed | "
                        "comma list of asset ids or variant indices.")
    p.add_argument("--fps", type=int, choices=[30, 60], default=30,
                   help="30 = the control-step frames (1, 3, 5, ... of the 60 Hz file).")
    p.add_argument("--compact-spawn-spacing", type=float, default=2.0, help="Grid spacing in metres.")
    p.add_argument("--camera-distance-scale", type=float, default=0.8,
                   help="Camera distance as a multiple of the grid spread.")
    p.add_argument("--reference-clip", type=str, default=None,
                   help="Corpus clip .pt; overlays red reference body markers.")
    p.add_argument("--contact-markers", action="store_true", help="Blue markers on bodies in ground contact.")
    p.add_argument("--no-ground", action="store_true", help="Don't add the ground plane (z = 0).")
    p.add_argument("--max-frames", type=int, default=0, help="Debug: stop after this many video frames.")
    p.add_argument("--keep-frames", action="store_true", help="Keep the PNG frames.")
    return p


import argparse  # noqa: E402
import os  # noqa: E402

args = create_parser().parse_args() if __name__ == "__main__" else None

from protomotions.utils.simulator_imports import import_simulator_before_torch  # noqa: E402

import_simulator_before_torch("isaacgym")

import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

HIDDEN_Z = -50.0  # markers that are switched off are parked below the floor
FAILED_RGB = (0.85, 0.15, 0.15)
GROUND_DROP_M = 0.005  # visual ground plane sits this far below z = 0


def build_layout_offsets(num_envs, spacing):
    """[num_envs, 2] grid positions, as render_motionlib_video.build_layout_offsets (grid)."""
    cols = max(1, math.ceil(math.sqrt(num_envs)))
    offsets = torch.zeros(num_envs, 2)
    for i in range(num_envs):
        offsets[i, 0] = (i % cols) * spacing
        offsets[i, 1] = -(i // cols) * spacing
    return offsets, cols


def setup_fixed_camera(simulator, num_envs, distance_scale, root_traj=None):
    """Fixed diagonal camera over all envs (render_motionlib_video / record_video_mor).

    root_traj: optional [num_envs, T, 3] root path in render coordinates. The camera
    then frames the whole path, so bodies that walk away stay in view; it stays fixed.
    """
    import numpy as np
    from isaacgym import gymapi

    gym, sim, viewer = simulator._gym, simulator._sim, simulator._viewer
    gym.refresh_actor_root_state_tensor(sim)
    pos = np.array([simulator._get_simulator_root_state(i).root_pos.cpu().numpy() for i in range(num_envs)])
    c = pos.mean(axis=0)
    spread = max(pos[:, 0].ptp(), pos[:, 1].ptp(), 4.0)
    if root_traj is not None:
        # Shift into simulator coordinates using frame 0 (env origins differ per env).
        traj = root_traj + (pos - root_traj[:, 0])[:, None, :]
        xy = traj[..., :2].reshape(-1, 2)
        lo, hi = xy.min(axis=0), xy.max(axis=0)
        c = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, c[2]])
        spread = max(hi[0] - lo[0], hi[1] - lo[1], 4.0)
    cam_pos = gymapi.Vec3(float(c[0]) - spread * distance_scale, float(c[1]) - spread * distance_scale,
                          float(c[2]) + spread * distance_scale * 0.55)
    cam_target = gymapi.Vec3(float(c[0]), float(c[1]), float(c[2]))  # pelvis height
    gym.viewer_camera_look_at(viewer, None, cam_pos, cam_target)
    simulator._update_camera = lambda: gym.viewer_camera_look_at(viewer, None, cam_pos, cam_target)


def start_xvfb():
    if os.environ.get("DISPLAY"):
        return None
    display = ":99"
    try:
        proc = subprocess.Popen(["Xvfb", display, "-screen", "0", "1920x1080x24"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        raise RuntimeError("No DISPLAY set and Xvfb is not installed (apt install xvfb).")
    time.sleep(2)
    os.environ["DISPLAY"] = display
    return proc


def read_rollouts(pt_path, clip_id):
    path = Path(pt_path).with_name("%s_60hz_rollouts.jsonl" % clip_id)
    if not path.is_file():
        return {}
    rows = [json.loads(line) for line in open(path) if line.strip()]
    return {r["asset_id"]: r for r in rows}


def select_variants(spec, asset_ids, genders, mass, success):
    """Variant indices for --variants, ordered by gender then mass."""
    V = len(asset_ids)
    if spec == "all":
        chosen = list(range(V))
    elif spec == "failed":
        chosen = [i for i in range(V) if not success[i]]
        if not chosen:
            raise SystemExit("No failed variants in this clip.")
    elif spec == "lightest-heaviest":
        chosen = []
        for g in sorted(set(genders)):
            idx = [i for i in range(V) if genders[i] == g]
            idx.sort(key=lambda i: mass[i])
            chosen += [idx[0], idx[-1]] if len(idx) > 1 else idx
    else:
        chosen = []
        for tok in spec.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if tok in asset_ids:
                chosen.append(asset_ids.index(tok))
            elif tok.isdigit() and int(tok) < V:
                chosen.append(int(tok))
            else:
                raise SystemExit("Unknown variant %r (use an asset id or an index < %d)." % (tok, V))
        chosen = list(dict.fromkeys(chosen))
    chosen.sort(key=lambda i: (genders[i], mass[i]))
    return chosen


def main():
    from protomotions.robot_configs.base import ControlType
    from protomotions.robot_configs.factory import robot_config
    from protomotions.simulator.base_simulator.config import MarkerConfig, MarkerState, VisualizationMarkerConfig
    from protomotions.simulator.factory import simulator_config
    from protomotions.components.scene_lib import SceneLib
    from protomotions.utils.hydra_replacement import get_class
    from isaacgym import gymapi

    device = torch.device("cuda:0")
    data = torch.load(args.pt, map_location="cpu", weights_only=False)
    meta = data["metadata"]
    clip_id = meta.get("clip_id") or Path(args.pt).name.split("_60hz")[0]
    if meta.get("schema_version") != 3:
        print("[warn] schema_version %s, expected 3" % meta.get("schema_version"))
    asset_ids = list(data["asset_ids"])
    genders = ["female" if a.startswith("female") else "male" if a.startswith("male") else "neutral"
               for a in asset_ids]
    mass = data["body_mass_kg"].sum(-1).tolist()
    success = data["success_0p5m"].tolist()
    rows = read_rollouts(args.pt, clip_id)

    sel = select_variants(args.variants, asset_ids, genders, mass, success)
    N = len(sel)
    sel_t = torch.tensor(sel)
    env_assets = [asset_ids[i] for i in sel]
    body_pos = data["body_pos_m"][sel_t].float()        # [N, T, B, 3] clip frame
    root_rot = data["root_rot_xyzw"][sel_t].float()     # [N, T, 4]
    dof_pos = data["dof_pos_rad"][sel_t].float()        # [N, T, D]
    contact_bits = data["ground_contact_bits"][sel_t]   # [N, T]
    time_s = data["time_s"].float()
    T = body_pos.shape[1]
    frames = list(range(1, T, 2)) if args.fps == 30 else list(range(T))
    if args.max_frames > 0:
        frames = frames[:args.max_frames]

    grid, cols = build_layout_offsets(N, args.compact_spawn_spacing)
    offset = torch.zeros(N, 3)
    offset[:, :2] = grid - body_pos[:, 0, 0, :2]  # each body starts in its own cell

    # Reference markers from the corpus clip (slim files don't store the reference).
    ref_lib, ref_ids = None, None
    if args.reference_clip:
        from protomotions.components.motion_lib import MotionLib, MotionLibConfig
        ref_lib = MotionLib(config=MotionLibConfig(motion_file=args.reference_clip), device=device)
        lib_assets = list(ref_lib.get_motion_asset_ids(torch.arange(ref_lib.num_motions())))
        missing = [a for a in env_assets if a not in lib_assets]
        if missing:
            raise SystemExit("Reference clip lacks bodies: %s" % missing[:5])
        ref_ids = torch.tensor([lib_assets.index(a) for a in env_assets], device=device)

    robot_cfg = robot_config("smpl_mor")
    robot_cfg.asset.disable_gravity = True
    robot_cfg.asset.fix_base_link = False
    robot_cfg.asset.self_collisions = False
    robot_cfg.control.control_type = ControlType.TORQUE
    body_names = list(robot_cfg.kinematic_info.body_names)
    if meta.get("body_names") and list(meta["body_names"]) != body_names:
        raise SystemExit("Body order in the clip differs from the smpl_mor robot config.")
    B = len(body_names)

    sim_cfg = simulator_config("isaacgym", robot_cfg, headless=False, num_envs=N,
                               experiment_name="render_physics_recording_isaacgym")
    xvfb = start_xvfb()
    simulator = None
    frames_tmp = tempfile.mkdtemp(prefix="render_physrec_frames_")
    try:
        simulator = get_class(sim_cfg._target_)(
            config=sim_cfg, robot_config=robot_cfg, terrain=None, device=device,
            scene_lib=SceneLib.empty(num_envs=N, device=device), custom_key_handlers={},
            morphology_asset_ids=env_assets)
        if not args.no_ground:
            # With terrain=None the simulator adds no ground. Add a plane right after the
            # sim is created (_load_marker_asset is the next call in _create_sim).
            load_markers = simulator._load_marker_asset

            def add_ground_then_markers():
                plane = gymapi.PlaneParams()
                plane.normal = gymapi.Vec3(0.0, 0.0, 1.0)
                # Recorded feet sink up to ~2 mm into the terrain; a plane at z = 0 pushes
                # them out during the replay step. 5 mm lower keeps the replay exact.
                plane.distance = GROUND_DROP_M
                simulator._gym.add_ground(simulator._sim, plane)
                load_markers()

            simulator._load_marker_asset = add_ground_then_markers
        markers = {}
        if ref_lib is not None:
            markers["ref_red"] = VisualizationMarkerConfig(
                type="sphere", color=(1.0, 0.0, 0.0), markers=[MarkerConfig(size="small") for _ in range(B)])
        if args.contact_markers:
            markers["contact_blue"] = VisualizationMarkerConfig(
                type="sphere", color=(0.1, 0.3, 1.0), markers=[MarkerConfig(size="small") for _ in range(B)])
        simulator._initialize_with_markers(markers)
        if simulator.env_id_to_asset_name != env_assets:
            raise RuntimeError("Simulator env->asset assignment differs from the requested bodies.")
        gym, viewer = simulator._gym, simulator._viewer
        if viewer is None:
            raise RuntimeError("No viewer (headless?): cannot capture frames.")

        for e, v in enumerate(sel):
            if not success[v]:
                for j in range(simulator._num_bodies):
                    gym.set_rigid_body_color(simulator._envs[e], simulator._humanoid_handles[e], j,
                                             gymapi.MESH_VISUAL, gymapi.Vec3(*FAILED_RGB))

        zero_actions = torch.zeros(N, robot_cfg.kinematic_info.num_dofs, device=device)
        env_ids = torch.arange(N, device=device)
        off_d = offset.to(device)
        bit_masks = (1 << torch.arange(B, device=device, dtype=torch.int64))
        quat_ident = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device).expand(N, B, 4).contiguous()

        def pose(t):
            st = simulator.get_robot_state()
            st.dof_pos = dof_pos[:, t].to(device)
            st.dof_vel = torch.zeros_like(st.dof_pos)
            st.rigid_body_pos[:, 0, :] = body_pos[:, t, 0].to(device) + off_d
            st.rigid_body_rot[:, 0, :] = root_rot[:, t].to(device)
            st.rigid_body_vel[:, 0, :] = 0.0
            st.rigid_body_ang_vel[:, 0, :] = 0.0
            simulator.reset_envs(st, env_ids=env_ids)

        def markers_for(t):
            if not markers:
                return None
            out = {}
            if ref_lib is not None:
                ref = ref_lib.get_motion_state(ref_ids, time_s[t].to(device).expand(N))
                out["ref_red"] = MarkerState(translation=ref.rigid_body_pos + off_d[:, None, :],
                                             orientation=quat_ident)
            if args.contact_markers:
                on = (contact_bits[:, t].to(device).long()[:, None] & bit_masks) != 0
                p = body_pos[:, t].to(device) + off_d[:, None, :]
                p[..., 2] = torch.where(on, p[..., 2], torch.full_like(p[..., 2], HIDDEN_Z))
                out["contact_blue"] = MarkerState(translation=p, orientation=quat_ident)
            return lambda: out

        # Pose frame 0 before locking the camera (see render_motionlib_video.py).
        pose(frames[0])
        simulator.step(zero_actions, markers_callback=markers_for(frames[0]))
        simulator.render()
        traj = (body_pos[:, frames, 0] + offset[:, None, :]).numpy()
        setup_fixed_camera(simulator, N, args.camera_distance_scale, root_traj=traj)

        worst = 0.0
        for k, t in enumerate(frames):
            pose(t)
            simulator.step(zero_actions, markers_callback=markers_for(t))
            got = simulator.get_robot_state().rigid_body_pos
            want = body_pos[:, t].to(device) + off_d[:, None, :]
            worst = max(worst, (got - want).norm(dim=-1).max().item())
            simulator.render()
            gym.write_viewer_image_to_file(viewer, os.path.join(frames_tmp, "%06d.png" % k))
            if k % 100 == 0:
                print("frame %d/%d, readback max so far %.2f mm" % (k, len(frames), worst * 1000), flush=True)
        print("Readback: max |replayed - recorded| body position = %.3f mm over %d frames x %d bodies"
              % (worst * 1000, len(frames), N), flush=True)

        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-r", str(args.fps),
                        "-i", os.path.join(frames_tmp, "%06d.png"), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(out)], check=True)

        csv_path = out.with_name(out.stem + "_bodies.csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["grid_row", "grid_col", "env", "variant", "asset_id", "gender", "mass_kg", "success_0p5m",
                        "max_error_m", "mean_error_m", "jerk_ratio_rot", "jerk_ratio_rot_30hz", "failure_reason"])
            for e, v in enumerate(sel):
                r = rows.get(asset_ids[v], {})
                w.writerow([e // cols, e % cols, e, v, asset_ids[v], genders[v], "%.2f" % mass[v], int(success[v]),
                            r.get("max_error_m", ""), r.get("mean_error_m", ""), r.get("jerk_ratio_rot", ""),
                            r.get("jerk_ratio_rot_30hz", ""), r.get("failure_reason", "")])
        print("Saved %s (%d frames at %d fps, %d bodies) and %s" % (out, len(frames), args.fps, N, csv_path),
              flush=True)
        return worst
    finally:
        if args.keep_frames:
            print("Frames kept in %s" % frames_tmp)
        else:
            shutil.rmtree(frames_tmp, ignore_errors=True)
        if simulator is not None and hasattr(simulator, "close"):
            simulator.close()
        if xvfb is not None:
            xvfb.terminate()


if __name__ == "__main__":
    main()
