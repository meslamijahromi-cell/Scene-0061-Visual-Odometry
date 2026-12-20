import json
import os
import shutil
import zipfile
from pathlib import Path

ROOT = Path(r"C:\Users\moesl\Downloads\v1.0-mini")
META = ROOT / "v1.0-mini"
OUT = ROOT / "scene0061_export"

OUT.mkdir(exist_ok=True)

def load(name):
    with open(META / f"{name}.json", encoding="utf-8") as f:
        return json.load(f)

def save(name, data):
    with open(OUT / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

print("Reading dataset...")

scenes = load("scene")
samples = load("sample")
sample_data = load("sample_data")
ego_poses = load("ego_pose")
calibrated = load("calibrated_sensor")
sensors = load("sensor")

scene = next(
    (s for s in scenes if s["name"] == "scene-0061"),
    None
)

if scene is None:
    raise Exception("scene-0061 not found!")

scene_token = scene["token"]

selected_samples = [
    s for s in samples
    if s["scene_token"] == scene_token
]

sample_tokens = {s["token"] for s in selected_samples}

sensor_map = {s["token"]: s for s in sensors}
calib_map = {c["token"]: c for c in calibrated}

selected_data = []

for d in sample_data:
    if d.get("sample_token") not in sample_tokens:
        continue

    calib = calib_map.get(d["calibrated_sensor_token"])

    if calib is None:
        continue

    sensor = sensor_map.get(calib["sensor_token"])

    if sensor and sensor["channel"] == "CAM_FRONT":
        selected_data.append(d)

pose_tokens = {
    d["ego_pose_token"] for d in selected_data
}

selected_poses = [
    p for p in ego_poses
    if p["token"] in pose_tokens
]

calib_tokens = {
    d["calibrated_sensor_token"] for d in selected_data
}

selected_calibrated = [
    c for c in calibrated
    if c["token"] in calib_tokens
]

sensor_tokens = {
    c["sensor_token"] for c in selected_calibrated
}

selected_sensors = [
    s for s in sensors
    if s["token"] in sensor_tokens
]

save("scene", [scene])
save("sample", selected_samples)
save("sample_data", selected_data)
save("ego_pose", selected_poses)
save("calibrated_sensor", selected_calibrated)
save("sensor", selected_sensors)

print("Copying CAM_FRONT images...")

copied = 0
missing = []

for d in selected_data:
    src = ROOT / d["filename"]
    dst = OUT / d["filename"]

    if not src.exists():
        missing.append(str(src))
        continue

    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    copied += 1

zip_path = ROOT / "scene0061.zip"

print("Creating ZIP file...")

with zipfile.ZipFile(
    zip_path, "w", zipfile.ZIP_DEFLATED
) as z:
    for file in OUT.rglob("*"):
        if file.is_file():
            z.write(file, file.relative_to(OUT))

print("\n========== RESULTS ==========")
print("Scene:", scene["name"])
print("Samples:", len(selected_samples))
print("Front camera records:", len(selected_data))
print("Images copied:", copied)
print("Ground truth poses:", len(selected_poses))
print("Missing images:", len(missing))
print("ZIP file:", zip_path)
print("=============================")

if missing:
    print("WARNING: Some images were missing.")
    for item in missing:
        print(item)
