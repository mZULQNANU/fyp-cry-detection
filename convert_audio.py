import librosa
import soundfile as sf
import os

RAW_DIR = "raw_data"
OUT_DIR = "data"

TARGET_SR = 16000

def convert_file(input_path, output_path):
    try:
        y, sr = librosa.load(input_path, sr=TARGET_SR, mono=True)
        sf.write(output_path, y, TARGET_SR)
        return True
    except Exception as e:
        print(f"Failed: {input_path} | {e}")
        return False


def process_class(class_name):
    input_folder = os.path.join(RAW_DIR, class_name)
    output_folder = os.path.join(OUT_DIR, class_name)

    os.makedirs(output_folder, exist_ok=True)

    for file in os.listdir(input_folder):
        if file.lower().endswith((".wav", ".mp3", ".ogg")):
            in_path = os.path.join(input_folder, file)
            out_path = os.path.join(output_folder, file.replace(" ", "_"))

            convert_file(in_path, out_path)


if __name__ == "__main__":
    process_class("danger")
    process_class("normal")
    print("✅ Conversion completed")
