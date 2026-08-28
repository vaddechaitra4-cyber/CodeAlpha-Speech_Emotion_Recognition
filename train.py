import pickle
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical


# ---------------------------------------
# 1. Load extracted features
# ---------------------------------------

print("Loading extracted features...")

with open("features.pkl", "rb") as file:
    X, y = pickle.load(file)

print("X shape:", X.shape)
print("y shape:", y.shape)


# ---------------------------------------
# 2. Encode emotion labels
# ---------------------------------------

label_encoder = LabelEncoder()

y_encoded = label_encoder.fit_transform(y)

print("\nEmotion classes:")
for i, emotion in enumerate(label_encoder.classes_):
    print(i, "=", emotion)

y_categorical = to_categorical(
    y_encoded,
    num_classes=len(label_encoder.classes_)
)


# ---------------------------------------
# 3. Prepare input for CNN
# ---------------------------------------

# Add channel dimension
X = X[..., np.newaxis]

print("\nCNN input shape:", X.shape)


# ---------------------------------------
# 4. Train-test split
# ---------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_categorical,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ---------------------------------------
# 5. Build CNN model
# ---------------------------------------

model = Sequential([

    Conv2D(
        32,
        (3, 3),
        activation="relu",
        input_shape=(40, 130, 1)
    ),

    MaxPooling2D((2, 2)),

    Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    MaxPooling2D((2, 2)),

    Conv2D(
        128,
        (3, 3),
        activation="relu"
    ),

    MaxPooling2D((2, 2)),

    Flatten(),

    Dense(128, activation="relu"),

    Dropout(0.5),

    Dense(
        len(label_encoder.classes_),
        activation="softmax"
    )
])


# ---------------------------------------
# 6. Compile model
# ---------------------------------------

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nCNN model created successfully!")

model.summary()


# ---------------------------------------
# 7. Train model
# ---------------------------------------

print("\nStarting CNN training...")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=30,
    batch_size=32,
    verbose=1
)


# ---------------------------------------
# 8. Evaluate model
# ---------------------------------------

print("\nEvaluating model...")

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("\n================================")
print("MODEL PERFORMANCE")
print("================================")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
print(f"Test Loss: {test_loss:.4f}")


# ---------------------------------------
# 9. Classification Report
# ---------------------------------------

y_pred = model.predict(X_test)

y_pred_classes = np.argmax(y_pred, axis=1)
y_true_classes = np.argmax(y_test, axis=1)

print("\nClassification Report:")
print(
    classification_report(
        y_true_classes,
        y_pred_classes,
        target_names=label_encoder.classes_
    )
)


# ---------------------------------------
# 10. Confusion Matrix
# ---------------------------------------

cm = confusion_matrix(
    y_true_classes,
    y_pred_classes
)

plt.figure(figsize=(10, 8))

plt.imshow(cm)

plt.title("Speech Emotion Recognition - Confusion Matrix")
plt.xlabel("Predicted Emotion")
plt.ylabel("Actual Emotion")

plt.xticks(
    range(len(label_encoder.classes_)),
    label_encoder.classes_,
    rotation=45
)

plt.yticks(
    range(len(label_encoder.classes_)),
    label_encoder.classes_
)

plt.colorbar()

plt.tight_layout()

plt.savefig(
    "output/confusion_matrix.png"
)

plt.show()


# ---------------------------------------
# 11. Accuracy graph
# ---------------------------------------

plt.figure(figsize=(8, 6))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("CNN Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend()

plt.tight_layout()

plt.savefig(
    "output/training_accuracy.png"
)

plt.show()


# ---------------------------------------
# 12. Loss graph
# ---------------------------------------

plt.figure(figsize=(8, 6))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("CNN Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()

plt.tight_layout()

plt.savefig(
    "output/training_loss.png"
)

plt.show()


# ---------------------------------------
# 13. Save model
# ---------------------------------------

model.save(
    "models/emotion_cnn.keras"
)

# Save label encoder
with open(
    "models/label_encoder.pkl",
    "wb"
) as file:
    pickle.dump(label_encoder, file)


print("\n================================")
print("TRAINING COMPLETED SUCCESSFULLY!")
print("================================")

print("Model saved:")
print("models/emotion_cnn.keras")

print("Label encoder saved:")
print("models/label_encoder.pkl")

print("\nGraphs saved inside output folder.")