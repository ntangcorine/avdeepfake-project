import os
from avdeepfake1m.loader import read_video

root = "my_dataset_folder"   # adjust if needed
subset = "train"

files = os.listdir(os.path.join(root, subset))

for f in files:
    if not f.endswith(".mp4"):
        continue

    path = os.path.join(root, subset, f)
    video, audio, _ = read_video(path)

    if video is None or video.ndim != 4 or video.shape[0] == 0:
        print(f"[BAD] {f} → shape={None if video is None else video.shape}")
    else:
        print(f"[OK]  {f} → {video.shape}")
