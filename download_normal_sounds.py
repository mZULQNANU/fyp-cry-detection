"""
DOWNLOAD EXTRA NORMAL SOUNDS
==============================
Downloads free audio from ESC-50 dataset (environmental sounds)
and adds them to your data/normal folder.

ESC-50 has 2000 clips of non-cry sounds: dog bark, rain, clock,
footsteps, laughing, sneezing, etc. — perfect negative samples.

Run:
    python download_normal_sounds.py
"""

import os
import urllib.request
import zipfile
import shutil

NORMAL_DIR = "data/normal"
os.makedirs(NORMAL_DIR, exist_ok=True)

ESC50_URL = "https://github.com/karoldvl/ESC-50/archive/master.zip"
ZIP_PATH  = "ESC50.zip"
EXTRACT   = "ESC-50-master"

print("=" * 55)
print("Downloading ESC-50 dataset (~600MB)...")
print("This may take a few minutes...")
print("=" * 55)

def show_progress(block_num, block_size, total_size):
    downloaded = block_num * block_size
    percent = min(downloaded * 100 / total_size, 100)
    mb = downloaded / (1024 * 1024)
    print(f"\r  Downloaded: {mb:.1f} MB ({percent:.0f}%)", end="", flush=True)

urllib.request.urlretrieve(ESC50_URL, ZIP_PATH, show_progress)
print("\n✅ Download complete")

print("📦 Extracting...")
with zipfile.ZipFile(ZIP_PATH, 'r') as z:
    z.extractall(".")
print("✅ Extracted")

# Copy audio files to data/normal
# ESC-50 has categories — exclude baby_cry (category 38) to avoid contamination
audio_dir = os.path.join(EXTRACT, "audio")
copied = 0
skipped = 0

print(f"📂 Copying non-cry sounds to {NORMAL_DIR}...")

for fname in os.listdir(audio_dir):
    if not fname.endswith(".wav"):
        continue

    # ESC-50 filename format: fold-clipID-take-category.wav
    # Category 38 = baby_cry — skip it
    parts = fname.split("-")
    if len(parts) >= 4:
        category = int(parts[3].replace(".wav", ""))
        if category == 38:
            skipped += 1
            continue

    src = os.path.join(audio_dir, fname)
    dst = os.path.join(NORMAL_DIR, f"esc50_{fname}")
    shutil.copy2(src, dst)
    copied += 1

print(f"✅ Copied {copied} normal sound clips")
print(f"   Skipped {skipped} baby cry clips (to avoid contamination)")

# Cleanup
os.remove(ZIP_PATH)
shutil.rmtree(EXTRACT)
print("🧹 Cleaned up temp files")

print(f"""
============================================
✅ Done! Your data/normal folder now has
   {copied} extra normal sound samples.

Next steps:
  1. Delete X.npy and y.npy
  2. python train_cnn.py
  3. python live_detection.py
============================================
""")
