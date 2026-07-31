"""
PREPARE MIC-ONLY DATASET
=========================
Moves original downloaded danger files to backup.
Trains only on mic-recorded samples which match your hardware.
"""
import os
import shutil

DANGER_DIR  = "data/danger"
BACKUP_DIR  = "data/danger_backup"
NORMAL_DIR  = "data/normal"

os.makedirs(BACKUP_DIR, exist_ok=True)

# Move all non-mic danger files to backup
files = os.listdir(DANGER_DIR)
moved = 0

for f in files:
    if f.endswith('.wav') and not f.startswith('mic_'):
        src = os.path.join(DANGER_DIR, f)
        dst = os.path.join(BACKUP_DIR, f)
        shutil.move(src, dst)
        moved += 1

print(f"✅ Moved {moved} original files to data/danger_backup/")

# Count remaining
mic_files = [f for f in os.listdir(DANGER_DIR) if f.endswith('.wav')]
normal_files = [f for f in os.listdir(NORMAL_DIR) if f.endswith('.wav')]

print(f"\nDataset now:")
print(f"  Danger (mic only) : {len(mic_files)}")
print(f"  Normal            : {len(normal_files)}")
print(f"\n➡️  Now run:")
print(f"   del X.npy && del y.npy && python train_cnn.py")