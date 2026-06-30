import streamlit as st
from PIL import Image
import tempfile
import os

from predict import predict_dog_breed

# =====================================================
# Page Configuration
# =====================================================

st.set_page_config(
    page_title="Dog Breed Classifier",
    page_icon="🐶",
    layout="centered"
)

# =====================================================
# Title
# =====================================================

st.title("🐶 Dog Breed Classification")
st.write("Upload a dog image and predict its breed using EfficientNetB0 Transfer Learning.")

st.divider()

# =====================================================
# Upload Image
# =====================================================

uploaded_file = st.file_uploader(
    "Choose a dog image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    if st.button("Predict Breed"):

        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp_file:
            temp_file.write(uploaded_file.getbuffer())
            temp_path = temp_file.name

        breed, confidence = predict_dog_breed(temp_path)

        os.remove(temp_path)

        st.success("Prediction Completed!")

        st.subheader("🐕 Predicted Breed")
        st.write(breed.replace("_", " ").title())

        st.subheader("🎯 Confidence")
        st.progress(min(int(confidence), 100))
        st.write(f"{confidence:.2f}%")

st.divider()

st.markdown("### Model Information")

st.write("- Model : EfficientNetB0")
st.write("- Dataset : Stanford Dogs (120 Breeds)")
st.write("- Validation Accuracy : 84.25%")