# 🎙️ Speech Emotion Recognition using CNN

A Deep Learning-based Speech Emotion Recognition system that analyzes human speech audio and predicts the emotional state of the speaker using Mel-Frequency Cepstral Coefficients (MFCCs) and a Convolutional Neural Network (CNN).

## 📌 Project Overview

Speech Emotion Recognition (SER) is an AI application that identifies human emotions from speech signals.

This project uses the **RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)** dataset. Audio signals are processed to extract MFCC features, which are then used to train a CNN model for emotion classification.

The trained model can recognize the following emotions:

- 😐 Neutral
- 🧘 Calm
- 😊 Happy
- 😢 Sad
- 😠 Angry
- 😨 Fearful
- 🤢 Disgust
- 😲 Surprised

## 🎯 Objectives

- Recognize human emotions from speech audio.
- Extract meaningful speech features using MFCCs.
- Train a CNN-based deep learning model.
- Evaluate the model using accuracy and a confusion matrix.
- Predict emotions from new `.wav` audio files.

## 🧠 Technologies Used

- Python
- TensorFlow
- Keras
- Librosa
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- SoundFile

## 📂 Dataset

### RAVDESS Dataset

The project uses the **RAVDESS** speech emotion dataset.

Each audio file contains information about the emotion, intensity, statement, repetition, and actor.

Dataset structure:

```text
dataset/
└── RAVDESS/
    └── Audio_Speech_Actors_01-24/
        ├── Actor_01/
        ├── Actor_02/
        ├── Actor_03/
        └── ...