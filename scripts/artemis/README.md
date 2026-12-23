# ProtoMotions on Artemis with Apptainer

Written 2026-12-21 for the MorphGen physics recorder. Artemis has no Docker, so we use Apptainer (`/usr/bin/apptainer` on the RTX nodes). Hansen's account can only use partition `brighton` (RTX PRO 6000 Blackwell, 96 GB).

## 1. Which simulator image

| Option | Runs on brighton (Blackwell)? | Same physics as MorphMimic training and the pilot? | Work before the recorder runs |
|---|---|---|---|
| **A. Isaac Lab 2.3.0 image** (`isaaclab.def`, from `nvcr.io/nvidia/isaac-lab:2.3.0`) | **Yes.** Isaac Sim 5.1 lists the RTX PRO 6000 as its ideal GPU | No. PhysX 5 in Isaac Sim, not Isaac Gym's PhysX; MorphMimic was trained and the pilot recorded in Isaac Gym | Port: ProtoMotions' Isaac Lab backend spawns one robot USD for all envs, so the 128 `smpl_mor` bodies need MJCF→USD conversion (`usd_convert/`) and a per-env multi-asset spawn; then `record_physics_dataset.py` needs an Isaac Lab path. Then a sim2sim check on pilot clips |
| **B. Isaac Gym Preview 4 image** (`isaacgym.def`, mirrors `Dockerfile.isaacgym`) | **No.** Isaac Gym's `libPhysXGpu_64.so` has kernels only up to sm_80 and no PTX; NVIDIA says there is no workaround ([forum](https://forums.developer.nvidia.com/t/isaac-gym-preview-4-incompatible-with-rtx-5080-blackwell-sm-120-libphysxgpu-64-so-missing-sm-120-kernels/367941/2)) | Yes, identical to the pilot | None, if Artemis grants A40 access (`gpu` partition). Needs the Isaac Gym tarball |
| C. Isaac Gym with CPU PhysX on brighton | Probably, with CPU-only torch | No (CPU PhysX is a different solver from GPU PhysX) | ProtoMotions' Isaac Gym backend assumes the GPU pipeline; untested and slow. Not recommended |
| D. Newton (MuJoCo-Warp) | Yes (pip only, easiest image) | No, a different engine with a different contact model; largest sim2sim gap | Same multi-body port as A. Only as a comparison |

**Recommendation.** Build A now: it's the only thing that runs on the GPUs Hansen has today, and the dataset plan already says "Isaac Lab later". In parallel, ask the Artemis admins for A40 (`gpu` partition) access. If it's granted, B records the full corpus with exactly the pilot's physics and no code changes, and A becomes the comparison. If not, A plus the port is the path. Either way, compare A against the Isaac Gym pilot on the same clips (success at 0.5 m, mean error, jerk ratio) before committing to a simulator for the full run.

## 2. One-time setup (paste on Artemis)

### 2.1 Put the repo on Lustre

The Lustre user folder is `/mnt/lustre/users/<dep>/lh784`. Find `<dep>` with:

```bash
ls -d /mnt/lustre/users/*/lh784 /mnt/lustre/scratch/*/lh784
```

The repo has uncommitted tools and Git LFS files (checkpoints, `.pt`, `.usda`), so the simplest route is to copy a snapshot from the PC. On the Windows PC, in PowerShell, connected to the Sussex VPN (replace `<dep>`):

```powershell
cd C:\Users\hanse\repos
tar -czf ProtoMotions_snapshot.tgz --exclude=ProtoMotions/output --exclude=ProtoMotions/tmp --exclude=ProtoMotions/isaacgym --exclude=ProtoMotions/.git ProtoMotions
ssh lh784@ood.artemis.hrc.sussex.ac.uk "mkdir -p /mnt/lustre/users/<dep>/lh784/morphgen"
scp ProtoMotions_snapshot.tgz lh784@ood.artemis.hrc.sussex.ac.uk:/mnt/lustre/users/<dep>/lh784/morphgen/
```

Then on Artemis:

```bash
cd /mnt/lustre/users/<dep>/lh784/morphgen && tar -xzf ProtoMotions_snapshot.tgz && rm ProtoMotions_snapshot.tgz
```

(This snapshot has no `.git`, which is fine for smoke tests. For the real recording run we'll use a proper clone at a committed version, as the pilot review asked.)

### 2.2 Build the Isaac Lab image (about 30–60 min, ~20 GB)

Building is heavy, so do it on a compute node, not the login node:

```bash
srun -p brighton --gres=gpu:RTX:1 --cpus-per-task=16 --mem=64G --time=02:00:00 --pty bash
```

Inside that shell:

```bash
module load proxy/public
cd /mnt/lustre/users/<dep>/lh784/morphgen/ProtoMotions
source scripts/artemis/env.sh
echo "SIF=$PM_SIF  TMP=$APPTAINER_TMPDIR  CACHE=$APPTAINER_CACHEDIR  PROXY=$HTTPS_PROXY"
apptainer --version
apptainer build --fakeroot \
  --build-arg HTTPS_PROXY="$HTTPS_PROXY" --build-arg HTTP_PROXY="${HTTP_PROXY:-$HTTPS_PROXY}" \
  "$PM_SIF" scripts/artemis/isaaclab.def
```

If the build fails, paste the last 30 lines. Likely fixes:
- `--fakeroot` refused: try again without `--fakeroot`.
- `unknown flag: --build-arg` (Apptainer older than 1.2): tell me the version and I'll give a version without build args.
- `401 Unauthorized` from nvcr.io: make a free NGC API key at ngc.nvidia.com, then `apptainer registry login --username '$oauthtoken' docker://nvcr.io` (paste the key as the password) and rebuild.
- No space: `export APPTAINER_TMPDIR=$PM_SCRATCH/apptainer_tmp; mkdir -p $APPTAINER_TMPDIR` and rebuild.

### 2.3 Smoke test (in the same srun shell, ~10 min the first time)

```bash
bash scripts/artemis/smoke_test.sh 2>&1 | tee $PM_ROOT/logs/smoke_$(date +%Y%m%d_%H%M).log
```

It runs five steps; paste the output. What passing looks like:
1. Host `nvidia-smi`: driver **≥ 580.65.06** (Isaac Sim 5.1's minimum). If lower, Isaac Lab 2.3 won't start and we need the admins or an older Isaac Lab.
2. The GPU is listed inside the container.
3. torch prints a CUDA 12.8 build and runs a matmul on the RTX PRO 6000.
4. `[hello] PASS`: a ball dropped on GPU PhysX lands at z ≈ 0.10 m. The first Isaac Sim start compiles shaders and can take several minutes.
5. ProtoMotions' pretrained G1 tracker (Isaac Gym-trained) runs in Isaac Lab with 16 envs until the 3 min timeout (exit code 124 is fine). Errors here are ProtoMotions/Isaac Lab issues, not container issues.

`PM_SHELL=1 scripts/artemis/pm_isaaclab.sh` opens a shell in the same container setup for poking around.

### 2.4 Same test as a batch job

Once the interactive test passes, check that batch jobs work too:

```bash
cd /mnt/lustre/users/<dep>/lh784/morphgen/ProtoMotions
sbatch scripts/artemis/smoke_test.slurm
squeue -u lh784
cat pm-smoke_<jobid>.out
```

## 3. Files

| File | What it is |
|---|---|
| `isaaclab.def` | Isaac Lab 2.3.0 image + `requirements_isaaclab.txt` in Isaac Sim's Python. Code is not baked in |
| `isaacgym.def` | Isaac Gym Preview 4 image, for A40 only. Needs `IsaacGym_Preview_4_Package.tar.gz` at the repo root |
| `env.sh` | Paths: image, Lustre root, caches, Apptainer temp/cache dirs |
| `pm_isaaclab.sh` | Runs `/isaac-sim/python.sh` in the image with `--nv`, the repo on `PYTHONPATH`, Lustre bound, Omniverse caches redirected to Lustre |
| `isaaclab_hello.py` | Minimal GPU PhysX check (ball drop) |
| `smoke_test.sh`, `smoke_test.slurm` | The five-step test, interactively or as a job |

## 4. Notes

- Nothing writes to `$HOME`: the container's home is `$PM_ROOT/isaac_home`, the shader cache is `$PM_ROOT/isaac_cache`.
- Isaac Sim needs Vulkan even headless. `--nv` brings in the driver libraries; `pm_isaaclab.sh` also binds the host's `nvidia_icd.json` if the node has one.
- rclone stays outside the container (`~/bin/rclone`); the driver calls it as a subprocess, so for the real run we'll bind `~/bin` and `~/.config/rclone` in.
- Not done yet: the Isaac Lab multi-body port and the Isaac Lab recorder path (see table, option A).
