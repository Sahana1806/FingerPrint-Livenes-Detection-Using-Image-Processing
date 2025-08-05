import streamlit as st
import numpy as np
import cv2
import joblib
import os
from PIL import Image

# 📌 Model Paths
MODEL_PATH = "saved_models"
BINARY_MODELS = ["SVM_binary.pkl", "RandomForest_binary.pkl", "XGBoost_binary.pkl", "LightGBM_binary.pkl"]
MATERIAL_MODEL = "RandomForest_material.pkl"
SCALER_FILE = "scaler.pkl"
ENCODER_FAKE_REAL = "label_encoder_fake_real.pkl"
ENCODER_MATERIAL = "label_encoder_material.pkl"


# ✅ Load Models & Preprocessing Tools
def load_models():
    models = {name: joblib.load(os.path.join(MODEL_PATH, name)) for name in BINARY_MODELS}
    material_model = joblib.load(os.path.join(MODEL_PATH, MATERIAL_MODEL))
    scaler = joblib.load(os.path.join(MODEL_PATH, SCALER_FILE))
    scaler.set_output(transform="default")  # Fix feature name issue
    label_encoder_fake_real = joblib.load(os.path.join(MODEL_PATH, ENCODER_FAKE_REAL))
    label_encoder_material = joblib.load(os.path.join(MODEL_PATH, ENCODER_MATERIAL))

    return models, material_model, scaler, label_encoder_fake_real, label_encoder_material


# 📌 Preprocess Image (Ensures Shape Matches Training)
def preprocess_image(image):
    img = np.array(image.convert("L"))  # Convert to grayscale
    img = cv2.resize(img, (24, 24))  # Resize to match training (24x24 = 576 features)
    img = img.flatten()  # Flatten to 1D
    return img  # Output: (576,)


# ✅ Prediction Function with Debugging
def predict_fingerprint(image, models, material_model, scaler, label_encoder_fake_real, label_encoder_material):
    # Extract Features
    image_features = preprocess_image(image)

    print("🚀 Before Scaling - Feature Shape:", image_features.shape)  # Debug print
    image_features = scaler.transform([image_features])  # Ensure shape matches training data
    print("✅ After Scaling - Feature Shape:", image_features.shape)  # Debug print

    # Get Predictions from All Models
    model_predictions = {}
    confidence_scores = {}

    for name, model in models.items():
        pred_proba = model.predict_proba(image_features)[0]  # Get probability scores
        pred_label = 1 if pred_proba[1] > 0.5 else 0  # Apply threshold (dynamic)

        model_predictions[name] = pred_label
        confidence_scores[name] = pred_proba[1]

    print("🔢 Probability Scores:", confidence_scores)  # Debug print

    # Use Majority Voting for Final Decision
    votes_for_fake = sum(model_predictions.values())
    votes_for_real = len(models) - votes_for_fake
    final_decision = 1 if votes_for_fake >= votes_for_real else 0  # Majority vote

    final_label = "Fake" if final_decision == 1 else "Real"

    # Debugging print
    print(f"🗳️ Model Votes - Fake: {votes_for_fake}, Real: {votes_for_real}")

    # If Fake, Predict Spoofing Material
    spoofing_material = None
    material_confidence = None
    if final_decision == 1:
        material_probs = material_model.predict_proba(image_features)[0]  # Get probabilities for all materials
        material_prediction = np.argmax(material_probs)  # Most probable material
        spoofing_material = label_encoder_material.inverse_transform([material_prediction])[0]
        material_confidence = material_probs[material_prediction]

    print(
        f"🔍 Prediction: {final_label} | Spoofing Material: {spoofing_material} | Confidence: {material_confidence}")  # Debugging
    return final_label, spoofing_material, confidence_scores, material_confidence


# 📌 Streamlit UI
st.title("🔍 Fingerprint Liveness Detection")
st.write(
    "Upload a fingerprint image to check if it's **Real** or **Fake**. If it's **Fake**, the model will identify the spoofing material.")

# ✅ File Upload
uploaded_file = st.file_uploader("📂 Upload Fingerprint Image", type=["jpg", "png", "jpeg"])

if uploaded_file:
    # Display Image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Fingerprint", use_column_width=True)

    # Load Models
    with st.spinner("🔄 Loading models..."):
        models, material_model, scaler, label_encoder_fake_real, label_encoder_material = load_models()

    # Predict
    with st.spinner("🔍 Analyzing fingerprint..."):
        final_label, spoofing_material, confidence_scores, material_confidence = predict_fingerprint(
            image, models, material_model, scaler, label_encoder_fake_real, label_encoder_material
        )

    # Display Results
    st.subheader("📌 Prediction Result")
    st.write(f"**Classification:** {final_label}")

    if final_label == "Fake":
        st.write(f"**Spoofing Material:** {spoofing_material} (Confidence: {material_confidence:.2f})")

    # Confidence Scores
    st.subheader("📊 Model Confidence Scores")
    for model_name, score in confidence_scores.items():
        st.write(f"**{model_name.replace('_binary.pkl', '')}:** {score:.4f}")

    # Success Message
    st.success("✅ Analysis complete!")



    def extract_features(image):
        """Feature extraction with fixed 576-dimensional output"""
        # ORB Features (128 dimensions)
        orb = cv2.ORB_create(nfeatures=400)
        _, descriptors = orb.detectAndCompute(image, None)

        if descriptors is not None:
            orb_features = np.mean(descriptors[:128], axis=0).flatten()[:32]
            orb_features = np.pad(orb_features, (0, 128 - len(orb_features)))
        else:
            orb_features = np.zeros(128)

        # PHOG Features (192 dimensions)
        phog_features = hog(image,
                            pixels_per_cell=(8, 8),
                            cells_per_block=(2, 2),
                            orientations=9)[:192]

        # Gabor Features (256 dimensions)
        gabor_kernels = [cv2.getGaborKernel((21, 21), 5, theta, 10, 0.5, 0, ktype=cv2.CV_32F)
                         for theta in [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]]

        gabor_features = []
        for kernel in gabor_kernels:
            filtered = cv2.filter2D(image, cv2.CV_8UC3, kernel)
            gabor_features.extend(filtered.flatten()[:64])

        gabor_features = np.array(gabor_features)[:256]

        # Combine all features
        all_features = np.hstack([
            orb_features[:128],
            phog_features[:192],
            gabor_features[:256]
        ])

        return all_features[:576] if len(all_features) >= 576 else np.pad(all_features, (0, 576 - len(all_features)))
