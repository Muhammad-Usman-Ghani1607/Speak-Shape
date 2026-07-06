from PIL import Image
import cv2
import os
import numpy as np
import random
import nltk
import subprocess

nltk.download('cmudict')
from nltk.corpus import cmudict

# === PHONEME MAPPING SETUP ===
cmu = cmudict.dict()

custom_class_map = {
    "AE": {'AE', 'EH', 'EY', 'AY', 'IY', 'IH', 'AX', 'AH', 'AA'},
    "CDGKN": {'D', 'G', 'K', 'N', 'T', 'NG', 'CH', 'JH', 'DX'},
    "R": {'R', 'ER', 'AXR'},
    "BMP": {'B', 'M', 'P', 'EM', 'EN'},
    "TH": {'TH', 'DH'},
    "OQW": {'OY', 'OW', 'UW', 'W', 'UH', 'AO', 'AW', 'UX'},
    "L": {'L', 'EL'},
    "FV": {'F', 'V'},
    "Z": {'SH', 'ZH', 'HH', 'Y', 'S', 'Z', 'HX', 'AX-H', 'NX', 'HV'}
}

phoneme_to_class = {ph: cls for cls, group in custom_class_map.items() for ph in group}

def strip_stress(p):
    return ''.join(c for c in p if not c.isdigit())

def get_phoneme_class(phoneme):
    return phoneme_to_class.get(strip_stress(phoneme), 'Z')

def text_to_class_sequence(text):
    words = text.lower().split()
    class_seq = []
    for word in words:
        if word in cmu:
            phonemes = cmu[word][0]
            class_seq.extend(get_phoneme_class(p) for p in phonemes)
        else:
            class_seq.append("Z")
    return class_seq

# === IMAGE UTILS ===
def resize_mouth(image, size):
    return image.convert("RGBA").resize(size)

def overlay_mouth(base_img, mouth_img, position, size):
    base = base_img.copy().convert("RGBA")
    mouth = resize_mouth(mouth_img, size)

    base_array = np.array(base)
    x, y = position
    w, h = size

    # Clear alpha in region
    base_array[y:y+h, x:x+w, 3] = 0
    base_cleared = Image.fromarray(base_array, mode="RGBA")

    base_cleared.alpha_composite(mouth, dest=position)
    return base_cleared

# === VIDEO GENERATION ===
def animate_to_video(sentence, video_output_path="mouth_animation.mp4"):
    BASE_IMAGE_PATH = "a1.jpg"
    MOUTH_DIR = "images"
    OUTPUT_SIZE = (600, 600)
    MOUTH_SIZE = (80, 40)
    MOUTH_POSITION = (260, 290)
    FPS = 20
    FRAMES_PER_PHONEME = 6

    phoneme_classes = text_to_class_sequence(sentence)
    valid_mouth_classes = list(custom_class_map.keys())
    valid_mouth_classes.remove("Z")

    try:
        base_img = Image.open(BASE_IMAGE_PATH).convert("RGBA").resize(OUTPUT_SIZE)
    except Exception as e:
        print(f"[ERROR] Cannot load base image: {e}")
        return

    video_frames = []

    for cls in phoneme_classes:
        actual_cls = cls if cls != "Z" else random.choice(valid_mouth_classes)
        mouth_path = os.path.join(MOUTH_DIR, f"{actual_cls}.png")

        if not os.path.exists(mouth_path):
            print(f"[WARN] Missing image for {actual_cls} → {mouth_path}")
            continue

        try:
            mouth_img = Image.open(mouth_path)
            frame = overlay_mouth(base_img, mouth_img, MOUTH_POSITION, MOUTH_SIZE)
            rgb_frame = np.array(frame.convert("RGB"))

            for _ in range(FRAMES_PER_PHONEME):
                video_frames.append(rgb_frame)
        except Exception as e:
            print(f"[ERROR] Processing class {cls}: {e}")
            continue

    if not video_frames:
        print("[ERROR] No frames generated.")
        return

    height, width, _ = video_frames[0].shape
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(video_output_path, fourcc, FPS, (width, height))

    for frame in video_frames:
        out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    out.release()

    print(f"[✅] Silent video saved to: {video_output_path}")

# === MERGE AUDIO + VIDEO ===
def merge_video_audio(video_path, audio_path, output_path):
    cmd = [
        'ffmpeg',
        '-y',
        '-i', video_path,
        '-i', audio_path,
        '-c:v', 'copy',
        '-c:a', 'aac',
        '-strict', 'experimental',
        '-shortest',
        output_path
    ]
    try:
        subprocess.run(cmd, check=True)
        print(f"[✅] Final video with audio saved to: {output_path}")
    except subprocess.CalledProcessError as e:
        print(f"[❌ FFmpeg failed] {e}")

# === MAIN RUN ===
if __name__ == "__main__":
    sentence = "میں لاہور جا رہا ہوں۔"
    silent_video_path = "mouth_animation.mp4"
    audio_path = "output.mp3"  # 🔊 Must exist in same folder
    final_output_path = "talking_face_final.mp4"

    animate_to_video(sentence, silent_video_path)
    merge_video_audio(silent_video_path, audio_path, final_output_path)
