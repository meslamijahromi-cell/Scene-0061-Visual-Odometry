# Front-only nuScenes scene-0061 reconstruction

Reproducible baseline for the requested nuScenes-mini task. It uses **only `CAM_FRONT` images** for visual odometry, sparse triangulation, and the synthesized novel-view panel. Ground-truth ego poses are read only for trajectory evaluation/overlay.

## Important interpretation

A monocular camera does not provide absolute translation scale by itself. The script estimates motion with ORB feature matches + essential-matrix decomposition, then fits a single global Sim(3) transform to the supplied ego poses for metric evaluation. The reported ATE is therefore **GT-aligned monocular ATE**, not an independent metric-scale estimate. The reconstruction is sparse and can drift/fail on low-texture or moving-object regions.

The right-hand panel is a **pseudo-novel view**, not a physically complete render: it applies a lateral image warp using MiDaS monocular relative depth. It cannot reveal occluded surfaces or guarantee a true adjacent-lane camera viewpoint. It is clearly labeled in the video.

## Setup

Python 3.10–3.12 recommended. Install FFmpeg (the `ffmpeg` executable must be on PATH), then:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
mkdir -p data/nuscenes
cd data/nuscenes
wget https://www.nuscenes.org/data/v1.0-mini.tgz
tar -xzf v1.0-mini.tgz
cd ../..
```

Expected dataset layout:

```
data/nuscenes/
  v1.0-mini/
  samples/CAM_FRONT/...
  sweeps/...
```

The official nuScenes tutorial documents the mini archive and confirms scene-0061 is included. The mini dataset is approximately 4 GB; comply with the nuScenes terms of use.

## Run

```bash
python src/run_pipeline.py --dataroot data/nuscenes --scene scene-0061 --out outputs
```

For a quick smoke test:

```bash
python src/run_pipeline.py --max-frames 8 --depth-model none
```

MiDaS weights are fetched by PyTorch Hub on first run. If unavailable, the script falls back to a deliberately labeled image-based depth proxy. Outputs:

- `outputs/scene-0061_front_vo.mp4` — synchronized three-panel video.
- `outputs/metrics.json` — aligned ATE RMSE/mean/median in meters and scale-alignment warning.
- `outputs/trajectory.npz` — aligned estimate, GT trajectory, per-frame errors, sparse points/colors.

## Method

1. Read keyframe `CAM_FRONT` records and their calibration/intrinsics from nuScenes metadata.
2. Track ORB features between adjacent front images; estimate essential matrix with RANSAC; recover relative rotation and translation direction.
3. Accumulate monocular camera poses and triangulate sparse points between consecutive views.
4. Fit one global similarity transform between the estimated path and the GT ego path; calculate 3D position ATE.
5. Render the original image, sparse point cloud with both trajectories, and an approximate left-shifted view into one MP4.

## Limitations

- Monocular scale ambiguity means the global GT alignment is needed for meter-valued evaluation.
- ORB VO is a classical baseline, not a state-of-the-art learned SLAM system; moving traffic, exposure changes, blur, and weak parallax can hurt it.
- Sparse two-view triangulation is not a dense, watertight scene model.
- The adjacent-lane panel is depth-based image reprojection, not a validated novel-view synthesis system; disocclusions are not reconstructed.
- Results must be generated on a machine with the dataset, dependencies, and FFmpeg installed. The dataset itself is not redistributed here.

## Dataset / reference

- [Official nuScenes tutorial](https://www.nuscenes.org/tutorials/nuscenes_tutorial.html)
- [nuScenes data format and download](https://www.nuscenes.org/data-format)
- [Official nuScenes devkit](https://github.com/nutonomy/nuscenes-devkit)
