import os
import librosa
import numpy as np
import pickle

DATASET_PATH = "dataset/RAVDESS/Audio_Speech_Actors_01-24"
OUTPUT_FILE = "features.pkl"

EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

X = []
y = []

print("Starting MFCC feature extraction...")

for actor in sorted(os.listdir(DATASET_PATH)):

    actor_path = os.path.join(DATASET_PATH, actor)

    if not os.path.isdir(actor_path):
        continue

    print(f"Processing {actor}...")

    for filename in sorted(os.listdir(actor_path)):

        if not filename.lower().endswith(".wav"):
            continue

        file_path = os.path.join(actor_path, filename)

        try:
            # RAVDESS filename:
            # 03-01-06-01-02-01-12.wav
            emotion_code = filename.split("-")[2]

            if emotion_code not in EMOTIONS:
                continue

            emotion = EMOTIONS[emotion_code]

            audio, sr = librosa.load(
                file_path,
                sr=22050,
                duration=3
            )

            mfcc = librosa.feature.mfcc(
                y=audio,
                sr=sr,
                n_mfcc=40
            )

            # Make all MFCC arrays same size
            target_length = 130

            if mfcc.shape[1] < target_length:
                mfcc = np.pad(
                    mfcc,
                    ((0, 0), (0, target_length - mfcc.shape[1])),
                    mode="constant"
                )
            else:
                mfcc = mfcc[:, :target_length]

            X.append(mfcc)
            y.append(emotion)

        except Exception as e:
            print(f"Error processing {filename}: {e}")

X = np.array(X, dtype=np.float32)
y = np.array(y)

print("\nFeature extraction completed!")
print("Feature shape:", X.shape)
print("Labels shape:", y.shape)

print("\nEmotion distribution:")
for emotion in EMOTIONS.values():
    print(f"{emotion}: {np.sum(y == emotion)}")

with open(OUTPUT_FILE, "wb") as file:
    pickle.dump((X, y), file)

print(f"\nFeatures saved successfully to: {OUTPUT_FILE}")