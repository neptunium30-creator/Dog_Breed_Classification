import json
import numpy as np
import tensorflow as tf

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input

# =====================================================
# Configuration
# =====================================================

MODEL_PATH = "models/best_model.keras"
CLASS_NAMES_PATH = "models/class_names.json"

IMAGE_SIZE = (224, 224)

# =====================================================
# Load Model
# =====================================================

model = load_model(
    MODEL_PATH,
    custom_objects={
        "preprocess_input": preprocess_input
    }
)

print("Model loaded successfully!")

# =====================================================
# Load Class Names
# =====================================================

with open(CLASS_NAMES_PATH, "r") as f:
    class_names = json.load(f)

print("Class names loaded successfully!")

# =====================================================
# Prediction Function
# =====================================================
import os
def predict_dog_breed(image_path):
    if not os.path.exists(image_path):
        print("Image not found!")
        return

    img = image.load_img(
        image_path,
        target_size=IMAGE_SIZE
    )

    img_array = image.img_to_array(img)

    img_array = np.expand_dims(img_array, axis=0)

    img_array = preprocess_input(img_array)

    predictions = model.predict(img_array, verbose=0)

    predicted_index = np.argmax(predictions)

    confidence = np.max(predictions)

    breed = class_names[predicted_index]
    confidence = float(confidence * 100)

    return breed, confidence
# =====================================================
# Test Prediction
# =====================================================

if __name__ == "__main__":
    IMAGE_PATH = "test1.jpg"
    breed,confidence = predict_dog_breed(IMAGE_PATH)
    print("\nPrediction Results")
    print("-" * 35)
    print("Breed      :", breed)
    print(f"Confidence : {confidence:.2f}%")