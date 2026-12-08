# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""Pure-torch helpers for tools/record_physics_dataset.py.

Kept free of simulator imports so they can be tested on CPU against saved
recordings (import this only after Isaac Gym when used from the recorder).

Quaternions are xyzw throughout.
"""
import xml.etree.ElementTree as ET

import torch

# A body counts as touching the ground when its net contact force is non-zero and
# the lowest point of its collision geometry is within this distance of the terrain.
GROUND_CONTACT_MARGIN_M = 0.02


# ---- quaternion helpers (xyzw) -----------------------------------------------
def quat_mul(a, b):
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack((
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ), dim=-1)


def quat_conj(q):
    return torch.cat((-q[..., :3], q[..., 3:]), dim=-1)


def quat_rotate(q, v):
    """Rotate vectors v [..., 3] by quaternions q [..., 4]."""
    u, w = q[..., :3], q[..., 3:]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def exp_map_to_quat(e):
    angle = e.norm(dim=-1, keepdim=True)
    half = 0.5 * angle
    # sin(x/2)/x, with its limit 1/2 at x -> 0
    k = torch.where(angle > 1e-8, torch.sin(half) / angle.clamp(min=1e-8), 0.5 - angle ** 2 / 48.0)
    return torch.cat((e * k, torch.cos(half)), dim=-1)


def quat_to_rotvec(q):
    """Shortest rotation vector (angle in [0, pi]) of unit quaternions."""
    q = torch.where(q[..., 3:] < 0, -q, q)
    v, w = q[..., :3], q[..., 3:].clamp(max=1.0)
    s = v.norm(dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(s, w)
    k = torch.where(s > 1e-8, angle / s.clamp(min=1e-8), 2.0 / w.clamp(min=1e-8))
    return v * k


# ---- 1. joint torques from the PD law ----------------------------------------
def pd_torque(pd_target, dof_pos, dof_vel, kp, kd, effort_limit):
    """Torque applied by the built-in PD drive, estimated from the PD law.

    The Isaac Gym DOF force sensor does not report drive forces, so the torque
    is rebuilt as kp * error - kd * dof_vel, clipped to the effort limit as
    PhysX does. Every joint here is a 3-DOF spherical joint whose coordinates
    are an exponential map, and the same rotation has several coordinate
    values (theta and theta - 2*pi along the same axis). The position error is
    therefore taken as the rotation from the current to the target joint
    rotation, not as the raw coordinate difference; for small errors the two agree.

    Shapes: [..., D] with D = 3 * num_joints (kp, kd, effort_limit broadcast).
    Returns (torque [..., D], saturated [..., D] bool).
    """
    shape = dof_pos.shape
    if shape[-1] % 3:
        raise ValueError("Expected only 3-DOF joints, got %d DOFs" % shape[-1])
    j = shape[:-1] + (shape[-1] // 3, 3)
    q_cur = exp_map_to_quat(dof_pos.reshape(j))
    q_tgt = exp_map_to_quat(pd_target.reshape(j))
    err = quat_to_rotvec(quat_mul(quat_conj(q_cur), q_tgt)).reshape(shape)
    raw = kp * err - kd * dof_vel
    torque = torch.maximum(torch.minimum(raw, effort_limit), -effort_limit)
    return torque, raw.abs() >= effort_limit


# ---- 2. jerk on rotations and positions --------------------------------------
def rotational_jerk(local_rot, dt):
    """Mean angular jerk (rad/s^3) of joint rotations [N, T, J, 4] -> [N].

    Angular velocity between frames comes from the relative rotation, so it
    does not depend on which exponential-map branch the DOF coordinates use.
    """
    rel = quat_mul(quat_conj(local_rot[:, :-1]), local_rot[:, 1:])
    omega = quat_to_rotvec(rel) / dt  # [N, T-1, J, 3]
    jerk = (omega[:, 2:] - 2 * omega[:, 1:-1] + omega[:, :-2]) / dt ** 2
    return jerk.norm(dim=-1).mean(dim=(1, 2))


def positional_jerk(body_pos, dt):
    """Mean linear jerk (m/s^3) of body positions [N, T, B, 3] -> [N]."""
    j = (body_pos[:, 3:] - 3 * body_pos[:, 2:-1] + 3 * body_pos[:, 1:-2] - body_pos[:, :-3]) / dt ** 3
    return j.norm(dim=-1).mean(dim=(1, 2))


def jerk_stats(rec_local_rot, ref_local_rot, rec_body_pos, ref_body_pos, dt):
    """Jerk of the recorded motion and of its reference, and their ratios. Values are [N]."""
    out = {
        "jerk_rot_rec": rotational_jerk(rec_local_rot, dt),
        "jerk_rot_ref": rotational_jerk(ref_local_rot, dt),
        "jerk_pos_rec": positional_jerk(rec_body_pos, dt),
        "jerk_pos_ref": positional_jerk(ref_body_pos, dt),
    }
    out["jerk_ratio_rot"] = out["jerk_rot_rec"] / out["jerk_rot_ref"].clamp(min=1e-9)
    out["jerk_ratio_pos"] = out["jerk_pos_rec"] / out["jerk_pos_ref"].clamp(min=1e-9)
    return out


# ---- 3. ground contact vs self-contact ---------------------------------------
def _floats(s, n=None):
    vals = [float(x) for x in s.split()]
    if n is not None and len(vals) != n:
        raise ValueError("Expected %d numbers in %r" % (n, s))
    return vals


def _geom_points(geom):
    """Support points (body frame) and radius of one MJCF geom: the geom is the
    set of points within `radius` of the convex hull of the support points."""
    gtype = geom.get("type", "sphere")
    pos = torch.tensor(_floats(geom.get("pos", "0 0 0"), 3))
    wxyz = _floats(geom.get("quat", "1 0 0 0"), 4)
    q = torch.tensor(wxyz[1:] + wxyz[:1])
    q = q / q.norm()
    size = _floats(geom.get("size", "0"))
    if gtype == "box":
        hx, hy, hz = size
        corners = torch.tensor([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        return pos + quat_rotate(q.expand(8, 4), corners), 0.0
    if gtype == "capsule":
        if geom.get("fromto"):
            ft = _floats(geom.get("fromto"), 6)
            pts = torch.tensor([ft[:3], ft[3:]])
        else:
            half = torch.tensor([[0.0, 0.0, -size[1]], [0.0, 0.0, size[1]]])
            pts = pos + quat_rotate(q.expand(2, 4), half)
        return pts, size[0]
    if gtype == "sphere":
        return pos[None], size[0]
    raise ValueError("Unsupported geom type " + gtype)


def load_body_geoms(xml_paths, body_names):
    """Collision geometry of each body for each asset.

    Returns points [V, B, 8, 3] (body frame, padded by repeating) and radius [V, B].
    Each body must have exactly one geom.
    """
    all_pts, all_rad = [], []
    for path in xml_paths:
        bodies = {b.get("name"): b for b in ET.parse(path).getroot().iter("body")}
        pts_v, rad_v = [], []
        for name in body_names:
            geoms = bodies[name].findall("geom")
            if len(geoms) != 1:
                raise ValueError("%s: body %s has %d geoms, expected 1" % (path, name, len(geoms)))
            pts, rad = _geom_points(geoms[0])
            pts_v.append(torch.cat([pts, pts[-1:].expand(8 - len(pts), 3)]))
            rad_v.append(rad)
        all_pts.append(torch.stack(pts_v))
        all_rad.append(torch.tensor(rad_v))
    return torch.stack(all_pts), torch.stack(all_rad)


def lowest_geom_points(body_pos, body_rot, geom_pts, geom_rad):
    """Lowest point of each body's collision geometry in world space.

    body_pos [V, ..., B, 3] and body_rot [V, ..., B, 4] in the world frame;
    geom_pts [V, B, 8, 3], geom_rad [V, B]. Returns [V, ..., B, 3].
    """
    shape = body_pos.shape
    V, B = shape[0], shape[-2]
    pos = body_pos.reshape(V, -1, B, 1, 3)
    rot = body_rot.reshape(V, -1, B, 1, 4)
    M = pos.shape[1]
    pts = geom_pts[:, None].expand(V, M, B, 8, 3)
    world = pos + quat_rotate(rot.expand(V, M, B, 8, 4), pts)  # [V, M, B, 8, 3]
    k = world[..., 2].argmin(dim=-1)  # [V, M, B]
    low = torch.gather(world, 3, k[..., None, None].expand(V, M, B, 1, 3)).squeeze(3)
    low = low - torch.stack((torch.zeros_like(geom_rad), torch.zeros_like(geom_rad), geom_rad), -1)[:, None]
    return low.reshape(shape)


def split_contacts(contact_force, clearance, margin=GROUND_CONTACT_MARGIN_M, threshold_n=0.01):
    """Separate ground contact from self-contact.

    contact_force [..., B, 3] is PhysX's net contact force per body, which mixes
    ground and self-collision forces (self_collisions is on in the trained
    policy). Self-collision forces cancel in pairs, so their sum over bodies is
    the exact ground reaction force. Per body, ground contact is decided from
    geometry: in contact and within `margin` of the terrain.
    """
    in_contact = contact_force.norm(dim=-1) > threshold_n
    ground = in_contact & (clearance < margin)
    return dict(
        ground_contact_flag=ground,
        self_contact_flag=in_contact & ~ground,
        ground_reaction_force_N=contact_force.sum(dim=-2),
    )
