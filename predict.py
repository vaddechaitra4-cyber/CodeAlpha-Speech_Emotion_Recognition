import sys
import pickle
import numpy as np
import librosa

from tensorflow.keras.models import load_model


# ---------------------------------------
# Check audio path
# ---------------------------------------

if len(sys.argv) < 2:
    print("Please provide a WAV audio file.")
    print("Example:")
    print("python predict.py sample.wav")
    sys.exit()


audio_path = sys.argv[1]


# ---------------------------------------
# Load trained model
# ---------------------------------------

model = load_model("models/emotion_cnn.keras")


# ---------------------------------------
# Load label encoder
# ---------------------------------------

with open("models/label_encoder.pkl", "rb") as file:
    label_encoder = pickle.load(file)


# ---------------------------------------
# Extract MFCC
# ---------------------------------------

print("\nLoading audio...")

audio, sr = librosa.load(
    audio_path,
    sr=22050,
    duration=3
)

mfcc = librosa.feature.mfcc(
    y=audio,
    sr=sr,
    n_mfcc=40
)


# ---------------------------------------
# Make same shape as training data
# ---------------------------------------

target_length = 130

if mfcc.shape[1] < target_length:

    mfcc = np.pad(
        mfcc,
        ((0, 0), (0, target_length - mfcc.shape[1])),
        mode="constant"
    )

else:

    mfcc = mfcc[:, :target_length]


# ---------------------------------------
# Prepare CNN input
# ---------------------------------------

mfcc = mfcc.astype(np.float32)

mfcc = mfcc[np.newaxis, ..., np.newaxis]


# ---------------------------------------
# Predict emotion
# ---------------------------------------

prediction = model.predict(mfcc, verbose=0)

predicted_index = np.argmax(prediction)

predicted_emotion = label_encoder.inverse_transform(
    [predicted_index]
)[0]

confidence = prediction[0][predicted_index] * 100


# ---------------------------------------
# Display result
# ---------------------------------------

print("\n======================================")
print("     SPEECH EMOTION RECOGNITION")
print("======================================")

print(f"Predicted Emotion : {predicted_emotion.upper()}")
print(f"Confidence        : {confidence:.2f}%")

print("======================================")