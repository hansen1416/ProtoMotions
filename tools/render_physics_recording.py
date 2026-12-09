"""Render a physics-recorded MorphGen clip (record_physics_dataset.py output) to MP4 on CPU.

Each panel is one body variant: the recorded rollout as a stick figure, feet turn
red while their ground-contact flag is on. Older full files (schema 1/2) also hold
the reference, drawn in grey; slim files (schema 3) don't, so only the recorded
motion is drawn. Failed variants (success mask off) are drawn in red. Positions are
the clip-frame `body_pos_m`; the skeleton is the 24-body SMPL order in
metadata["body_names"].

Usage:
    python tools/render_physics_recording.py --pt M004501_60hz.pt --out out.mp4 \
        [--variants female_093098f0,male_...] [--rate 30] [--ffmpeg path/to/ffmpeg]
By default picks the lightest and heaviest female and male bodies.
"""
import argparse
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARENT = {
    "L_Hip": "Pelvis", "L_Knee": "L_Hip", "L_Ankle": "L_Knee", "L_Toe": "L_Ankle",
    "R_Hip": "Pelvis", "R_Knee": "R_Hip", "R_Ankle": "R_Knee", "R_Toe": "R_Ankle",
    "Torso": "Pelvis", "Spine": "Torso", "Chest": "Spine", "Neck": "Chest", "Head": "Neck",
    "L_Thorax": "Chest", "L_Shoulder": "L_Thorax", "L_Elbow": "L_Shoulder", "L_Wrist": "L_Elbow", "L_Hand": "L_Wrist",
    "R_Thorax": "Chest", "R_Shoulder": "R_Thorax", "R_Elbow": "R_Shoulder", "R_Wrist": "R_Elbow", "R_Hand": "R_Wrist",
}
FEET = ("L_Ankle", "L_Toe", "R_Ankle", "R_Toe")


def default_variants(d):
    mass = d["body_mass_kg"].sum(-1)
    ids = d["asset_ids"]
    picks = []
    for g in ("female", "male"):
        idx = [i for i, a in enumerate(ids) if a.startswith(g + "_")]
        m = mass[idx]
        picks += [idx[int(m.argmin())], idx[int(m.argmax())]]
    return picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", default="")
    ap.add_argument("--ffmpeg", default="")
    ap.add_argument("--dpi", type=int, default=100)
    ap.add_argument("--rate", type=int, default=30, help="Video frame rate for slim 60 Hz files: 30 or 60.")
    args = ap.parse_args()

    d = torch.load(args.pt, weights_only=False, map_location="cpu")
    slim = "ground_contact_bits" in d
    if slim:
        import physics_dataset_io as IO
        d = IO.load_clip(args.pt, rate=args.rate, successful_only=False)
    meta = d["metadata"]
    names = meta["body_names"]
    ix = {n: i for i, n in enumerate(names)}
    bones = [(ix[c], ix[p]) for c, p in PARENT.items()]
    feet = [ix[n] for n in FEET]
    rate = int(d["rate_hz"]) if slim else int(meta["rate_hz"])
    ids = d["asset_ids"]
    sel = [ids.index(v) for v in args.variants.split(",")] if args.variants else default_variants(d)

    rec = d["body_pos_m"][sel].numpy()
    ref = d["ref_body_pos_m"][sel].numpy() if "ref_body_pos_m" in d else None
    # Schema 3: ground_contact_flag derived from the bitmask; schema 2: stored; schema 1: contact_flag.
    con = d.get("ground_contact_flag", d.get("contact_flag"))[sel].numpy()
    err = d["body_pos_error_m"][sel].mean(-1).numpy() if "body_pos_error_m" in d else None
    ok = d["success_0p5m"][sel].tolist() if "success_0p5m" in d else [True] * len(sel)
    mass = d["body_mass_kg"][sel].sum(-1).numpy()
    T = rec.shape[1]

    if args.ffmpeg:
        plt.rcParams["animation.ffmpeg_path"] = args.ffmpeg
    elif shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found; pass --ffmpeg")

    n = len(sel)
    fig = plt.figure(figsize=(3.6 * n, 6.0))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.9, wspace=0)
    axes, lines = [], []
    for k in range(n):
        ax = fig.add_subplot(1, n, k + 1, projection="3d")
        both = torch.tensor(rec[k]).reshape(-1, 3).numpy()
        c = both.mean(0)
        r = 1.1
        ax.set_xlim(c[0] - r / 2, c[0] + r / 2)
        ax.set_ylim(c[1] - r / 2, c[1] + r / 2)
        ax.set_zlim(-0.05, r * 1.8 - 0.05)
        ax.set_box_aspect((1, 1, 1.8), zoom=1.25)
        ax.view_init(elev=10, azim=-60)
        ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
        ax.set_title("%s\n%.0f kg%s" % (ids[sel[k]], mass[k], "" if ok[k] else "  FAILED"), fontsize=10,
                     color="black" if ok[k] else "tab:red")
        ref_l = [ax.plot([], [], [], color="0.6", lw=2, ls="--")[0] for _ in bones] if ref is not None else []
        rec_l = [ax.plot([], [], [], color="tab:blue" if ok[k] else "tab:red", lw=2.5)[0] for _ in bones]
        foot_s = ax.scatter([], [], [], s=30)
        txt = ax.text2D(0.02, 0.02, "", transform=ax.transAxes, fontsize=9)
        axes.append(ax)
        lines.append((ref_l, rec_l, foot_s, txt))
    fig.suptitle("%s  (%d Hz)   blue = recorded%s,  red foot = ground contact,  red body = failed"
                 % (meta["clip_id"], rate, ",  grey dashed = reference" if ref is not None else ""), fontsize=11)

    def draw(t):
        out = []
        for k, (ref_l, rec_l, foot_s, txt) in enumerate(lines):
            pairs = [(rec_l, rec[k, t])] + ([(ref_l, ref[k, t])] if ref is not None else [])
            for lines_, P in pairs:
                for (a, b), line in zip(bones, lines_):
                    line.set_data([P[a, 0], P[b, 0]], [P[a, 1], P[b, 1]])
                    line.set_3d_properties([P[a, 2], P[b, 2]])
            fp = rec[k, t, feet]
            foot_s._offsets3d = (fp[:, 0], fp[:, 1], fp[:, 2])
            foot_s.set_color(["red" if con[k, t, j] else "tab:blue" for j in feet])
            txt.set_text("t=%.2fs" % ((t + 1) / rate) + ("  err=%.3f m" % err[k, t] if err is not None else ""))
            out += ref_l + rec_l + [foot_s, txt]
        return out

    anim = animation.FuncAnimation(fig, draw, frames=T, interval=1000 / rate, blit=False)
    anim.save(args.out, writer=animation.FFMpegWriter(fps=rate, bitrate=2400), dpi=args.dpi)
    print("wrote", args.out, "variants", [ids[i] for i in sel])


if __name__ == "__main__":
    main()
