import argparse
import json
import shutil
import zipfile
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract scene-0061 and its CAM_FRONT images from nuScenes."
    )
    parser.add_argument(
        "--dataroot",
        type=Path,
        default=Path("data/nuscenes"),
        help="nuScenes root folder containing v1.0-mini/ and samples/ (default: data/nuscenes)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("scene0061_export"),
        help="Folder where the extracted nuScenes-compatible dataset will be saved.",
    )
    return parser.parse_args()


def load_json(meta_dir, name):
    with open(meta_dir / f"{name}.json", encoding="utf-8") as file:
        return json.load(file)


def save_json(meta_dir, name, data):
    with open(meta_dir / f"{name}.json", "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def main():
    args = parse_args()
    root = args.dataroot.expanduser().resolve()
    out = args.out.expanduser().resolve()
    meta = root / "v1.0-mini"
    out_meta = out / "v1.0-mini"

    if not meta.is_dir():
        raise FileNotFoundError(
            f"Could not find metadata folder: {meta}\n"
            "Set --dataroot to the nuScenes root folder containing v1.0-mini/ and samples/."
        )

    out_meta.mkdir(parents=True, exist_ok=True)

    print(f"Reading dataset from: {root}")

    scenes = load_json(meta, "scene")
    samples = load_json(meta, "sample")
    sample_data = load_json(meta, "sample_data")
    ego_poses = load_json(meta, "ego_pose")
    calibrated = load_json(meta, "calibrated_sensor")
    sensors = load_json(meta, "sensor")

    scene = next((s for s in scenes if s["name"] == "scene-0061"), None)
    if scene is None:
        raise RuntimeError("scene-0061 not found in the supplied dataset.")

    scene_token = scene["token"]
    selected_samples = [s for s in samples if s["scene_token"] == scene_token]
    sample_tokens = {s["token"] for s in selected_samples}

    sensor_map = {s["token"]: s for s in sensors}
    calib_map = {c["token"]: c for c in calibrated}

    selected_data = []
    for record in sample_data:
        if record.get("sample_token") not in sample_tokens:
            continue
        calib = calib_map.get(record["calibrated_sensor_token"])
        if calib is None:
            continue
        sensor = sensor_map.get(calib["sensor_token"])
        if sensor and sensor["channel"] == "CAM_FRONT":
            selected_data.append(record)

    pose_tokens = {record["ego_pose_token"] for record in selected_data}
    selected_poses = [p for p in ego_poses if p["token"] in pose_tokens]

    calib_tokens = {record["calibrated_sensor_token"] for record in selected_data}
    selected_calibrated = [c for c in calibrated if c["token"] in calib_tokens]

    sensor_tokens = {c["sensor_token"] for c in selected_calibrated}
    selected_sensors = [s for s in sensors if s["token"] in sensor_tokens]

    # Save metadata in the standard nuScenes layout so run_pipeline.py
    # can read this export by using --dataroot <output-folder>.
    save_json(out_meta, "scene", [scene])
    save_json(out_meta, "sample", selected_samples)
    save_json(out_meta, "sample_data", selected_data)
    save_json(out_meta, "ego_pose", selected_poses)
    save_json(out_meta, "calibrated_sensor", selected_calibrated)
    save_json(out_meta, "sensor", selected_sensors)

    print("Copying CAM_FRONT images...")
    copied = 0
    missing = []

    for record in selected_data:
        src = root / record["filename"]
        dst = out / record["filename"]

        if not src.is_file():
            missing.append(str(src))
            continue

        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied += 1

    zip_path = out.parent / f"{out.name}.zip"
    print("Creating ZIP file...")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for file in out.rglob("*"):
            if file.is_file():
                archive.write(file, file.relative_to(out))

    print("\n========== RESULTS ==========")
    print("Scene:", scene["name"])
    print("Samples:", len(selected_samples))
    print("Front camera records:", len(selected_data))
    print("Images copied:", copied)
    print("Ground truth poses:", len(selected_poses))
    print("Missing images:", len(missing))
    print("Export folder:", out)
    print("ZIP file:", zip_path)
    print("=============================")

    if missing:
        print("WARNING: Some images were missing:")
        for item in missing:
            print(item)


if __name__ == "__main__":
    main()
