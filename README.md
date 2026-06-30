# 🐶 Dog Breed Classification using Deep Learning

## 📌 Project Overview

This project is an end-to-end **Dog Breed Classification System** developed using **Transfer Learning** with **EfficientNetB0**. The model is trained on the **Stanford Dogs Dataset (120 dog breeds)** and deployed using **Streamlit**, allowing users to upload an image and instantly predict the dog's breed.

This project demonstrates an end-to-end deep learning pipeline, including data preprocessing, transfer learning with EfficientNetB0, model training, evaluation, prediction, and deployment through a Streamlit web application.

---

## 🚀 Features

* Classifies **120 different dog breeds**
* Uses **EfficientNetB0 Transfer Learning**
* Image preprocessing and data augmentation
* Model checkpointing and early stopping
* Predicts breed from uploaded images
* Displays prediction confidence
* Interactive Streamlit web application
* Clean and modular project structure
* Transfer learning using ImageNet pretrained weights
---

## 📂 Project Structure

```text
Dog_Breed/
│
├── app.py                  # Streamlit web application
├── train.py                # Model training script
├── predict.py              # Prediction script
├── requirements.txt        # Project dependencies
├── README.md               # Project documentation
│
├── dataset/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── best_model.keras
│   ├── final_model.keras
│   └── class_names.json
│
├── results/
│   ├── accuracy.png
│   ├── loss.png
│   └── history.csv
│
└── utils/
    └── prepare_dataset.py
```

---

## 🛠️ Technologies Used

* Python 3.13
* TensorFlow / Keras
* EfficientNetB0
* Streamlit
* NumPy
* Pandas
* Matplotlib
* Pillow

---

## 📊 Dataset

* **Dataset:** Stanford Dogs Dataset
* **Total Images:** 10,222
* **Dog Breeds:** 120
* **Training Images:** 8,177
* **Validation Images:** 2,045

---

## 🧠 Model Architecture

* EfficientNetB0 (ImageNet Pretrained)
* Global Average Pooling
* Dropout (0.3)
* Dense Softmax Output Layer
* Adam Optimizer
* Sparse Categorical Crossentropy Loss

---

## ⚙️ Training Configuration

* Image Size: **224 × 224**
* Batch Size: **32**
* Epochs: **20**
* Optimizer: Adam
* Learning Rate Scheduler: ReduceLROnPlateau
* Early Stopping
* Model Checkpoint

---

## 📈 Model Performance

| Metric              |      Value |
| ------------------- | ---------: |
| Training Accuracy   | **86.11%** |
| Validation Accuracy | **84.25%** |
| Number of Classes   |    **120** |
| Training Images     |  **8,177** |
| Validation Images   |  **2,045** |

---

## 🖥️ Streamlit Application

The web application allows users to:

* Upload a dog image
* Preview the uploaded image
* Predict the dog's breed
* Display confidence score
* View model information

---

## 📸 Project Screenshots

### Home Page

![home page](image.png)

### Prediction Result

![](image-1.png)
![](image-2.png)

---
### Accuracy Result
![accuracy.png](image-3.png)

### Loss Curve
![loss.png](image-4.png)

## ▶️ Installation

Clone the repository:

```bash
git clone https://github.com/neptunium30-creator/Dog_Breed_Classification.git
cd Dog_Breed_Classification
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment:

### Windows

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Train the Model

```bash
python train.py
```

---

## ▶️ Run Prediction

```bash
python predict.py
```

---

## ▶️ Launch Streamlit App

```bash
streamlit run app.py
```

---

## 🎯 Future Improvements

* Fine-tuning the pretrained model
* Support for multiple image predictions
* Model deployment on Streamlit Cloud
* Mobile-friendly interface
* Confidence visualization

---

## 👨‍💻 Author

**Nithesh Kumar S**

B.Tech Artificial Intelligence and data science

---
