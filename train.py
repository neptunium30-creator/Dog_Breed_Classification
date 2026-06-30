import os
import tensorflow as tf
import json
import pandas as pd
import matplotlib.pyplot as plt

from tensorflow.keras import layers
from tensorflow.keras import models
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)
from tensorflow.keras.applications.efficientnet import preprocess_input
# =====================================================
# Configuration
# =====================================================

TRAIN_DIR = "dataset/processed/train"
VALID_DIR = "dataset/processed/validation"

IMAGE_SIZE = (224, 224)

BATCH_SIZE = 32

EPOCHS = 20

MODEL_PATH = "models/best_model.keras"
FINAL_MODEL_PATH = "models/final_model.keras"

# =====================================================
# Load Dataset
# =====================================================

train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True
)

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    VALID_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = train_dataset.class_names

os.makedirs("models", exist_ok=True)

with open("models/class_names.json", "w") as f:
    json.dump(class_names, f)

print("Class names saved successfully!")
print(f"\nNumber of Classes: {len(class_names)}")
print(f"Training Images   : {len(train_dataset.file_paths)}")
print(f"Validation Images : {len(validation_dataset.file_paths)}")

# =====================================================
# Optimize Dataset Performance
# =====================================================

AUTOTUNE = tf.data.AUTOTUNE

train_dataset = (
    train_dataset
    .cache()
    .prefetch(buffer_size=AUTOTUNE)
)

validation_dataset = (
    validation_dataset
    .cache()
    .prefetch(buffer_size=AUTOTUNE)
)

# =====================================================
# Data Augmentation
# =====================================================

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
    layers.RandomContrast(0.2),
], name="data_augmentation")
# =====================================================
# Build Transfer Learning Model
# =====================================================

base_model = EfficientNetB0(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze pretrained layers
base_model.trainable = False

model = models.Sequential([
    layers.Input(shape=(224, 224, 3)),

    data_augmentation,

    layers.Lambda(preprocess_input),

    base_model,

    layers.GlobalAveragePooling2D(),

    layers.Dropout(0.3),

    layers.Dense(
        len(class_names),
        activation="softmax"
    )
])
# Display model architecture
model.summary()
# =====================================================
# Compile Model
# =====================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nModel compiled successfully!")
# =====================================================
# Callbacks
# =====================================================

os.makedirs("models", exist_ok=True)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

model_checkpoint = ModelCheckpoint(
    filepath=MODEL_PATH,
    monitor="val_accuracy",
    save_best_only=True
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.2,
    patience=3,
    min_lr=1e-6
)
# =====================================================
# Train Model
# =====================================================

history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=EPOCHS,
    callbacks=[
        early_stopping,
        model_checkpoint,
        reduce_lr
    ]
)
# =====================================================
# Save Final Model
# =====================================================

model.save(FINAL_MODEL_PATH)

print("\nTraining completed successfully!")
print("Best model saved to:", MODEL_PATH)
print("Final model saved to:", FINAL_MODEL_PATH)
# =====================================================
# Plot Training History
# =====================================================

os.makedirs("results", exist_ok=True)
history_df = pd.DataFrame(history.history)
history_df.to_csv(
    "results/history.csv",
    index=False
)


# Accuracy Plot
plt.figure(figsize=(8, 5))

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.title("Training vs Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)

plt.tight_layout()
plt.savefig("results/accuracy.png", dpi=150)

plt.close("all")

# Loss Plot
plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig("results/loss.png", dpi=150)
plt.close("all")
tf.keras.backend.clear_session()