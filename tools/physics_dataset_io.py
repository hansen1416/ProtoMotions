# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""Clip files of the MorphGen physics-recorded dataset: write, load, check.

Pure torch, no simulator imports, so everything here runs on CPU. The recorder
(tools/record_physics_dataset.py) collects raw per-substep tensors and hands them
to `finalize_clip`, which computes the derived quantities (PD torque, ground vs
self contact, success, jerk, physics summaries) and writes the clip files. The
fake recorder used by the driver's tests goes through the same function.

Slim schema (schema_version 3, decided 2026-12-09; see morph_gen
context/physics-pipeline-plan.md Section 1.5). One file per clip at 60 Hz with
all body variants, successes and failures together:

    dof_pos_rad          [V, T, 69]   f32  joint exponential maps (3 per joint)
    body_pos_m           [V, T, 24, 3] f32 body origins, clip frame; body 0 = root
    root_rot_xyzw        [V, T, 4]    f32  root orientation
    ground_contact_bits  [V, T]       i32  bit j = body j touches the ground
    time_s               [T]          f32  t = dt, 2 dt, ...
    success_0p5m         [V]          bool tracking success mask
    asset_ids (list), betas [V,10], gender_ids [V], body_mass_kg [V,24]
    initial_root_pos_world_m [V,3], initial_root_rot_xyzw [V,4], initial_dof_pos_rad [V,69]
    world_offset_m       [V, 3]       f32  clip-to-world offset (constant on flat terrain)
    metadata             dict

Full mode (`slim=False`) additionally keeps every recorded field.
Per-variant rows (success, errors, jerk, physics summaries) go to
`<clip>_60hz_rollouts.jsonl`, computed from the full data before slimming.
"""
import json
from pathlib import Path

import torch

import physics_dataset_utils as U

SLIM_SCHEMA_VERSION = 3
RATE_HZ = 60
THRESHOLDS = (0.5, 0.3, 0.2, 0.1)
GRAVITY = 9.81
# A clip is refused (not saved) when more variants than this went nonfinite:
# a few bad bodies are tracking failures, many suggest a bug.
MAX_NONFINITE_VARIANTS = 4

PARENT = {
    "L_Hip": "Pelvis", "L_Knee": "L_Hip", "L_Ankle": "L_Knee", "L_Toe": "L_Ankle",
    "R_Hip": "Pelvis", "R_Knee": "R_Hip", "R_Ankle": "R_Knee", "R_Toe": "R_Ankle",
    "Torso": "Pelvis", "Spine": "Torso", "Chest": "Spine", "Neck": "Chest", "Head": "Neck",
    "L_Thorax": "Chest", "L_Shoulder": "L_Thorax", "L_Elbow": "L_Shoulder", "L_Wrist": "L_Elbow", "L_Hand": "L_Wrist",
    "R_Thorax": "Chest", "R_Shoulder": "R_Thorax", "R_Elbow": "R_Shoulder", "R_Wrist": "R_Elbow", "R_Hand": "R_Wrist",
}
JOINT_GROUPS = {
    "legs": ("L_Hip", "L_Knee", "L_Ankle", "L_Toe", "R_Hip", "R_Knee", "R_Ankle", "R_Toe"),
    "spine": ("Torso", "Spine", "Chest", "Neck", "Head"),
    "arms": ("L_Thorax", "L_Shoulder", "L_Elbow", "L_Wrist", "L_Hand",
             "R_Thorax", "R_Shoulder", "R_Elbow", "R_Wrist", "R_Hand"),
}

SLIM_PER_FRAME = ("dof_pos_rad", "body_pos_m", "root_rot_xyzw", "ground_contact_bits")
SLIM_PER_VARIANT = ("success_0p5m", "asset_ids", "betas", "gender_ids", "body_mass_kg",
                    "initial_root_pos_world_m", "initial_root_rot_xyzw", "initial_dof_pos_rad",
                    "world_offset_m")


# ---- small helpers -------------------------------------------------------------
def pack_bits(flags):
    """bool [..., B] (B <= 31) -> int32 [...] with bit j set where flags[..., j]."""
    B = flags.shape[-1]
    if B > 31:
        raise ValueError("At most 31 bodies fit in an int32 bitmask")
    weights = (1 << torch.arange(B, dtype=torch.int64)).to(flags.device)
    return (flags.to(torch.int64) * weights).sum(-1).to(torch.int32)


def unpack_bits(bits, num_bodies):
    weights = (1 << torch.arange(num_bodies, dtype=torch.int64)).to(bits.device)
    return (bits.to(torch.int64)[..., None] & weights) != 0


def local_rot_from_dof(dof_pos):
    """[..., 3J] exponential maps -> [..., J, 4] xyzw quaternions (exact)."""
    return U.exp_map_to_quat(dof_pos.reshape(dof_pos.shape[:-1] + (-1, 3)))


def global_rot_from_local(root_rot, local_rot, body_names):
    """Global body rotations [..., B, 4] from the root rotation and the 23 local
    joint rotations, along the SMPL parent chain (global = parent_global * local).

    Assumes the MJCF bodies have no rest rotation; the recorder checks this
    against PhysX's body rotations (metadata["fk_rot_check_max_rad"]).
    """
    out = [None] * len(body_names)
    out[0] = root_rot
    ix = {n: i for i, n in enumerate(body_names)}
    for b in range(1, len(body_names)):
        p = ix[PARENT[body_names[b]]]
        if out[p] is None:
            raise ValueError("Body order must list parents before children")
        out[b] = U.quat_mul(out[p], local_rot[..., b - 1, :])
    return torch.stack(out, dim=-2)


def quat_angle(a, b):
    """Angle (rad) between unit quaternions, sign-agnostic."""
    rel = U.quat_mul(U.quat_conj(a), b)
    return 2.0 * torch.atan2(rel[..., :3].norm(dim=-1), rel[..., 3].abs())


def finite_diff(x, dt):
    """Central difference along dim 1 (one-sided at the ends)."""
    v = torch.empty_like(x)
    v[:, 1:-1] = (x[:, 2:] - x[:, :-2]) / (2 * dt)
    v[:, 0] = (x[:, 1] - x[:, 0]) / dt
    v[:, -1] = (x[:, -1] - x[:, -2]) / dt
    return v


def rotational_jerk_per_joint(local_rot, dt):
    """Mean angular jerk per joint [N, T, J, 4] -> [N, J] (branch-free, as U.rotational_jerk)."""
    rel = U.quat_mul(U.quat_conj(local_rot[:, :-1]), local_rot[:, 1:])
    omega = U.quat_to_rotvec(rel) / dt
    jerk = (omega[:, 2:] - 2 * omega[:, 1:-1] + omega[:, :-2]) / dt ** 2
    return jerk.norm(dim=-1).mean(dim=1)


def jerk_columns(rec_local_rot, ref_local_rot, rec_pos, ref_pos, dt, suffix=""):
    """Jerk numbers for the rollout rows, values [N]."""
    out = U.jerk_stats(rec_local_rot, ref_local_rot, rec_pos, ref_pos, dt)
    out["jerk_rot_rec_maxjoint"] = rotational_jerk_per_joint(rec_local_rot, dt).max(-1).values
    out["jerk_rot_ref_maxjoint"] = rotational_jerk_per_joint(ref_local_rot, dt).max(-1).values
    return {k + suffix: v for k, v in out.items()}


def physics_summaries(F, masses, body_names, dt):
    """Per-variant summaries of the per-frame physics fields the slim file drops."""
    tau, qd = F["pd_torque_Nm"], F["dof_vel_rad_s"]
    out = {}
    for g, names in JOINT_GROUPS.items():
        dofs = [3 * (body_names.index(n) - 1) + k for n in names for k in range(3)]
        out["torque_mean_abs_%s_Nm" % g] = tau[..., dofs].abs().mean(dim=(1, 2))
    out["torque_max_abs_Nm"] = tau.abs().amax(dim=(1, 2))
    out["torque_saturated_frac"] = F["torque_saturated"].float().mean(dim=(1, 2))
    power = (tau * qd).abs().sum(-1)  # [V, T] W
    out["mech_work_J"] = power.sum(-1) * dt
    out["mech_power_mean_W"] = power.mean(-1)
    weight = masses.sum(-1) * GRAVITY
    out["grf_z_over_weight_mean"] = F["ground_reaction_force_N"][..., 2].mean(-1) / weight
    out["ground_contact_frac"] = F["ground_contact_flag"].any(-1).float().mean(-1)
    out["self_contact_frac"] = F["self_contact_flag"].any(-1).float().mean(-1)
    return out


def _atomic_save(obj, path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _atomic_text(text, path):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def clip_file_names(clip_id):
    return ("%s_60hz.pt" % clip_id, "%s_60hz_rollouts.jsonl" % clip_id, "%s_metadata.json" % clip_id)


# ---- finalize: derived quantities, rows, files ----------------------------------
def finalize_clip(F, C, ctx, out_dir, slim=True):
    """Compute derived fields and write one clip.

    F: per-substep tensors [V, S, ...] at 60 Hz, as captured by the recorder:
       time_s, world_offset_m, body_pos_m, body_rot_xyzw, body_vel_m_s,
       body_ang_vel_rad_s, dof_pos_rad, dof_vel_rad_s, local_rot_xyzw,
       contact_force_N, ground_clearance_m, pd_target_rad, ref_body_pos_m,
       ref_dof_pos_rad, ref_dof_vel_rad_s, body_pos_error_m.
    C: per-control-step tensors [V, S/decimation, ...]: raw_action,
       processed_action, done_flag, terminated_flag.
    ctx: dict with clip_id, split, asset_ids, genders, gender_ids, betas,
       ref_num_frames, masses [V,24], props (effort/stiffness/damping/armature
       [V,69]), initial (root_pos, root_rot, dof_pos, ...), decimation, seed,
       body_names, metadata (dict merged into the file metadata).
    Returns (rows, written file paths).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    F = dict(F)
    V, S = F["body_pos_m"].shape[:2]
    body_names = list(ctx["body_names"])
    dec = int(ctx["decimation"])
    dt = 1.0 / RATE_HZ
    clip_id = ctx["clip_id"]

    # Nonfinite variants: mark failed, zero their values so the file stays finite.
    bad = torch.zeros(V, dtype=torch.bool)
    for k, v in F.items():
        if v.is_floating_point() and v.dim() >= 2 and v.shape[0] == V:
            bad |= ~torch.isfinite(v.reshape(V, -1)).all(-1)
    if int(bad.sum()) > MAX_NONFINITE_VARIANTS:
        raise RuntimeError("%d variants nonfinite (limit %d)" % (int(bad.sum()), MAX_NONFINITE_VARIANTS))
    if bad.any():
        for k, v in F.items():
            if v.is_floating_point() and v.dim() >= 2 and v.shape[0] == V:
                v = v.clone()
                v[bad] = 0.0
                F[k] = v
        # A zeroed quaternion is not a rotation: put identity there.
        for k in ("body_rot_xyzw", "local_rot_xyzw"):
            q = F[k].clone()
            q[bad] = torch.tensor([0.0, 0.0, 0.0, 1.0])
            F[k] = q
        F["body_pos_error_m"][bad] = float("inf")  # forces failure below; not saved in slim

    props = ctx["props"]
    F["pd_torque_Nm"], F["torque_saturated"] = U.pd_torque(
        F["pd_target_rad"], F["dof_pos_rad"], F["dof_vel_rad_s"],
        props["stiffness"][:, None], props["damping"][:, None], props["effort"][:, None])
    F.update(U.split_contacts(F["contact_force_N"], F["ground_clearance_m"]))
    ref_local_rot = local_rot_from_dof(F["ref_dof_pos_rad"])
    if ref_local_rot.shape[2] != len(body_names) - 1:
        raise RuntimeError("Expected one 3-DOF joint per non-root body.")

    # Success: 30 Hz mean-over-bodies error, as the MorphMimic evaluator judges it.
    e60 = F["body_pos_error_m"].mean(-1)
    e30 = e60[:, dec - 1::dec]
    jerk60 = jerk_columns(F["local_rot_xyzw"], ref_local_rot, F["body_pos_m"], F["ref_body_pos_m"], dt)
    i30 = slice(dec - 1, None, dec)
    jerk30 = jerk_columns(F["local_rot_xyzw"][:, i30], ref_local_rot[:, i30],
                          F["body_pos_m"][:, i30], F["ref_body_pos_m"][:, i30], dt * dec, "_30hz")
    summ = physics_summaries(F, ctx["masses"], body_names, dt)
    terminated = C["terminated_flag"].any(-1)

    rows, success = [], []
    for i, a in enumerate(ctx["asset_ids"]):
        finite_err = e30[i][torch.isfinite(e30[i])]
        over = (e30[i] > 0.5).nonzero()
        ok = bool(e30[i].max() <= 0.5)
        if bad[i]:
            reason = "nonfinite"
        elif ok:
            reason = "ok"
        elif terminated[i]:
            reason = "terminated"
        else:
            reason = "error_over_threshold"
        row = dict(
            clip_id=clip_id, mirrored=clip_id.startswith("M"), split=ctx.get("split"),
            asset_id=a, gender=ctx["genders"][i], gender_id=int(ctx["gender_ids"][i]),
            betas=[float(x) for x in ctx["betas"][i]], rate_hz=RATE_HZ, num_frames=S,
            ref_num_frames=int(ctx["ref_num_frames"][i]),
            mean_error_m=float(finite_err.mean()) if len(finite_err) else None,
            max_error_m=float(finite_err.max()) if len(finite_err) else None,
            max_error_60hz_m=float(e60[i].max()) if not bad[i] else None,
            first_step_over_0p5m=int(over[0]) + 1 if len(over) else None,
            terminated_any=bool(terminated[i]), done_any=bool(C["done_flag"][i].any()),
            failure_reason=reason, mass_kg=float(ctx["masses"][i].sum()), seed=ctx.get("seed"),
        )
        for th in THRESHOLDS:
            row["success_%sm" % str(th).replace(".", "p")] = bool(e30[i].max() <= th)
        for src in (jerk60, jerk30, summ):
            row.update({k: (None if bad[i] else float(v[i])) for k, v in src.items()})
        rows.append(row)
        success.append(row["success_0p5m"])
    success = torch.tensor(success, dtype=torch.bool)

    # Offset from clip frame to world is per variant and constant on flat terrain.
    off = F["world_offset_m"]
    off_dev = float((off - off[:, :1]).abs().max())
    # Check the parent-chain rotation rebuild the slim loader relies on.
    fk = global_rot_from_local(F["body_rot_xyzw"][..., 0, :], F["local_rot_xyzw"], body_names)
    good = ~bad
    fk_err = float(quat_angle(fk[good], F["body_rot_xyzw"][good]).max()) if good.any() else None

    init = ctx["initial"]
    meta = dict(ctx.get("metadata", {}))
    meta.update(
        schema_version=SLIM_SCHEMA_VERSION if slim else SLIM_SCHEMA_VERSION + 100,
        slim=bool(slim), clip_id=clip_id, rate_hz=RATE_HZ, num_variants=V, num_frames=S,
        asset_ids=list(ctx["asset_ids"]), body_names=body_names,
        dof_names=list(ctx.get("dof_names", [])), decimation=dec,
        num_success_0p5m=int(success.sum()), num_nonfinite=int(bad.sum()),
        world_offset_max_dev_m=off_dev, fk_rot_check_max_rad=fk_err,
        pd_stiffness=props["stiffness"][0].tolist(), pd_damping=props["damping"][0].tolist(),
        effort_limit_Nm=props["effort"][0].tolist(), armature=props["armature"][0].tolist(),
        actuator_props_identical_across_bodies=all(
            bool(torch.equal(props[k], props[k][:1].expand_as(props[k])))
            for k in ("stiffness", "damping", "effort", "armature")),
    )
    out = dict(
        dof_pos_rad=F["dof_pos_rad"].float().contiguous(),
        body_pos_m=F["body_pos_m"].float().contiguous(),
        root_rot_xyzw=F["body_rot_xyzw"][..., 0, :].float().contiguous(),
        ground_contact_bits=pack_bits(F["ground_contact_flag"]),
        time_s=F["time_s"][0].float().clone(),
        success_0p5m=success,
        asset_ids=list(ctx["asset_ids"]), betas=ctx["betas"].float().clone(),
        gender_ids=ctx["gender_ids"].clone(), body_mass_kg=ctx["masses"].float().clone(),
        initial_root_pos_world_m=init["root_pos"].float().clone(),
        initial_root_rot_xyzw=init["root_rot"].float().clone(),
        initial_dof_pos_rad=init["dof_pos"].float().clone(),
        world_offset_m=off[:, 0].float().clone(),
        metadata=meta,
    )
    if not slim:
        for k, v in F.items():
            if k not in out and k != "time_s":
                out[k] = v.contiguous()
        for k, v in C.items():
            out[k + "_30hz"] = v.contiguous()
        out["props"] = props
        out["initial_full"] = init

    pt_name, rows_name, meta_name = clip_file_names(clip_id)
    _atomic_save(out, out_dir / pt_name)
    _atomic_text("".join(json.dumps(r) + "\n" for r in rows), out_dir / rows_name)
    _atomic_text(json.dumps(meta, indent=2), out_dir / meta_name)
    return rows, [out_dir / pt_name, out_dir / rows_name, out_dir / meta_name]


# ---- load ------------------------------------------------------------------------
def load_clip(path, rate=60, successful_only=True):
    """Load a clip file. rate=30 keeps every second frame (frames at t = 2dt, 4dt, ...,
    which are exactly the control-step states). successful_only drops failed variants.
    Adds derived `local_rot_xyzw` and `ground_contact_flag`."""
    d = torch.load(path, map_location="cpu", weights_only=False)
    if rate not in (30, 60):
        raise ValueError("rate must be 30 or 60")
    per_frame = [k for k, v in d.items() if torch.is_tensor(v) and v.dim() >= 2
                 and k not in SLIM_PER_VARIANT and v.shape[1] == d["time_s"].shape[0]]
    if rate == 30:
        for k in per_frame:
            d[k] = d[k][:, 1::2].contiguous()
        d["time_s"] = d["time_s"][1::2].contiguous()
    if successful_only:
        keep = d["success_0p5m"]
        for k, v in list(d.items()):
            if k == "asset_ids":
                d[k] = [a for a, m in zip(v, keep.tolist()) if m]
            elif torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == keep.shape[0] and k != "time_s":
                d[k] = v[keep]
    d["local_rot_xyzw"] = local_rot_from_dof(d["dof_pos_rad"])
    d["ground_contact_flag"] = unpack_bits(d["ground_contact_bits"], len(d["metadata"]["body_names"]))
    d["rate_hz"] = rate
    return d


# ---- synthetic recordings (tests and the driver's fake recorder) ---------------------
BODY_NAMES = ["Pelvis", "L_Hip", "L_Knee", "L_Ankle", "L_Toe", "R_Hip", "R_Knee", "R_Ankle", "R_Toe",
              "Torso", "Spine", "Chest", "Neck", "Head", "L_Thorax", "L_Shoulder", "L_Elbow", "L_Wrist",
              "L_Hand", "R_Thorax", "R_Shoulder", "R_Elbow", "R_Wrist", "R_Hand"]


def synthetic_recording(clip_id, num_variants=8, num_substeps=120, seed=0, jerky=(), fail=(), nonfinite=()):
    """Plausible-looking raw recorder output for CPU tests. Variants listed in
    `jerky` get high-frequency noise, `fail` drift past 0.5 m, `nonfinite` get NaN."""
    g = torch.Generator().manual_seed(seed)
    V, S, B, D = num_variants, num_substeps, 24, 69
    dt = 1.0 / RATE_HZ
    t = torch.arange(1, S + 1, dtype=torch.float32) * dt
    phase = torch.rand(1, 1, D, generator=g) * 6.28
    freq = 0.5 + torch.rand(1, 1, D, generator=g) * 2
    ref_dof = 0.4 * torch.sin(freq * t[None, :, None] * 6.28 + phase).expand(V, S, D).clone()
    dof = ref_dof + 0.01 * torch.sin(3 * t)[None, :, None]
    for i in jerky:
        dof[i] += 0.05 * torch.randn(S, D, generator=g)
    root_rot = U.exp_map_to_quat(torch.stack([0 * t, 0 * t, 0.3 * t], -1))[None].expand(V, S, 4)
    local = local_rot_from_dof(dof)
    body_rot = global_rot_from_local(root_rot, local, BODY_NAMES)
    base = torch.randn(1, 1, B, 3, generator=g) * 0.3 + torch.tensor([0.0, 0.0, 0.9])
    ref_pos = (base + torch.stack([0.5 * t, 0 * t, 0 * t], -1)[None, :, None]).expand(V, S, B, 3).clone()
    pos = ref_pos + 0.02 * torch.sin(5 * t)[None, :, None, None]
    for i in jerky:
        pos[i] += 0.01 * torch.randn(S, B, 3, generator=g)
    for i in fail:
        pos[i] += torch.linspace(0, 1.5, S)[:, None, None]
    clearance = torch.full((V, S, B), 0.5)
    clearance[:, ::2, 3] = 0.0  # left ankle on the ground every other frame, right always
    clearance[:, :, 7] = 0.0
    force = torch.zeros(V, S, B, 3)
    force[..., 2] = torch.where(clearance < 0.01, 300.0, 0.0)
    force[:, :, 9, 0], force[:, :, 11, 0] = 500.0, -500.0  # self-collision pair
    F = dict(
        time_s=t[None].expand(V, S).clone(), world_offset_m=torch.zeros(V, S, 3),
        body_pos_m=pos, body_rot_xyzw=body_rot, body_vel_m_s=finite_diff(pos, dt),
        body_ang_vel_rad_s=torch.zeros(V, S, B, 3), dof_pos_rad=dof, dof_vel_rad_s=finite_diff(dof, dt),
        local_rot_xyzw=local, contact_force_N=force, ground_clearance_m=clearance,
        pd_target_rad=dof + 0.05, ref_body_pos_m=ref_pos, ref_dof_pos_rad=ref_dof,
        ref_dof_vel_rad_s=finite_diff(ref_dof, dt), body_pos_error_m=(pos - ref_pos).norm(dim=-1),
    )
    for i in nonfinite:
        F["body_pos_m"][i, S // 2] = float("nan")
    steps = S // 2
    C = dict(raw_action=torch.zeros(V, steps, D), processed_action=torch.zeros(V, steps, D),
             done_flag=torch.zeros(V, steps, dtype=torch.bool), terminated_flag=torch.zeros(V, steps, dtype=torch.bool))
    ones = torch.ones(V, D)
    genders = ["female" if i % 2 == 0 else "male" for i in range(V)]
    ctx = dict(
        clip_id=clip_id, split="train", asset_ids=["%s_%08x" % (genders[i], 0x1000 + i) for i in range(V)],
        genders=genders, gender_ids=torch.tensor([-1 if x == "female" else 1 for x in genders]),
        betas=torch.randn(V, 10, generator=g), ref_num_frames=torch.full((V,), steps + 1),
        masses=2.5 + torch.rand(V, B, generator=g) * 2,
        props=dict(stiffness=800 * ones, damping=80 * ones, effort=500 * ones, armature=0.02 * ones),
        initial=dict(root_pos=torch.zeros(V, 3), root_rot=torch.tensor([0.0, 0, 0, 1]).expand(V, 4).clone(),
                     dof_pos=torch.zeros(V, D)),
        decimation=2, seed=seed, body_names=BODY_NAMES, dof_names=["d%d" % k for k in range(D)],
        metadata=dict(recorder="synthetic", recorder_sha256="synthetic"),
    )
    return F, C, ctx
