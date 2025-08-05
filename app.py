import streamlit as st
import numpy as np
import cv2
import joblib
import os
from PIL import Image
from skimage.feature import hog

# Constants
MODEL_PATH = "saved_models"
BINARY_MODELS = ["SVM_binary.pkl", "RandomForest_binary.pkl", "XGBoost_binary.pkl", "LightGBM_binary.pkl"]
MATERIAL_MODEL = "RandomForest_material.pkl"
SCALER_FILE = "scaler.pkl"
ENCODER_FAKE_REAL = "label_encoder_fake_real.pkl"
ENCODER_MATERIAL = "label_encoder_material.pkl"

# User credentials (for demo purposes - not secure for production)
VALID_CREDENTIALS = {
    "admin": "admin123",
    "user": "fingerprint123"
}

# Initialize session state
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
if 'username' not in st.session_state:
    st.session_state.username = None


def login_form():
    """Display login form"""
    with st.form("Login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submit_button = st.form_submit_button("Login")

        if submit_button:
            if VALID_CREDENTIALS.get(username) == password:
                st.session_state.logged_in = True
                st.session_state.username = username
                st.success("Login successful!")
                st.rerun()
            else:
                st.error("Invalid username or password")


def logout():
    """Handle logout"""
    st.session_state.logged_in = False
    st.session_state.username = None
    st.info("Logged out successfully!")


@st.cache_resource
def load_models():
    """Load all required models with validation checks"""
    try:
        # Load binary classification models
        models = {name: joblib.load(os.path.join(MODEL_PATH, name))
                  for name in BINARY_MODELS}

        # Load material classification components
        material_model = joblib.load(os.path.join(MODEL_PATH, MATERIAL_MODEL))
        label_encoder_material = joblib.load(os.path.join(MODEL_PATH, ENCODER_MATERIAL))

        # Validate material classes
        material_classes = label_encoder_material.classes_
        if 'Fake' in material_classes or 'real' in material_classes:
            st.error("Invalid material classes detected. Material encoder contains Fake/real class.")
            st.stop()

        # Load shared components
        scaler = joblib.load(os.path.join(MODEL_PATH, SCALER_FILE))
        label_encoder_fake_real = joblib.load(os.path.join(MODEL_PATH, ENCODER_FAKE_REAL))

        return models, material_model, scaler, label_encoder_fake_real, label_encoder_material
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        st.stop()


def main_app():
    """Main application after login"""
    st.title(f"🔍 Fingerprint Analysis System | Welcome {st.session_state.username}")

    # Load models once
    models, material_model, scaler, le_fake_real, le_material = load_models()

    # Logout button
    if st.button("Logout"):
        logout()

    st.subheader("Upload Fingerprint Image")
    uploaded_file = st.file_uploader("Choose a file", type=["jpg", "png", "jpeg"], key="file_uploader")

    if uploaded_file:
        try:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Fingerprint", use_column_width=True)

            with st.spinner("Analyzing fingerprint..."):
                label, material, scores, prob = predict_fingerprint(
                    image, models, material_model, scaler, le_fake_real, le_material
                )

            # Display results
            st.subheader("Analysis Results")
            col1, col2 = st.columns(2)
            col1.metric("Liveness Status", label)
            col2.metric("Fake Probability", f"{prob:.2%}")

            if label == "Fake":
                st.markdown(f"**Detected Spoof Material:** {material if material else 'Unknown Material'}")
                st.warning("⚠️ Potential spoof detected!")
            else:
                st.success("✅ Genuine fingerprint verified")

            # Model confidence details
            st.subheader("Model Confidence Scores")
            for model_name, score in scores.items():
                clean_name = model_name.replace("_binary.pkl", "").replace("_", " ").title()
                st.progress(float(score), text=f"{clean_name}: {score:.2%}")

        except Exception as e:
            st.error(f"Processing error: {str(e)}")


def preprocess_image(image):
    """Standardized image preprocessing"""
    try:
        img = np.array(image.convert("L"))  # Grayscale conversion
        img = cv2.resize(img, (128, 128))
        img = cv2.equalizeHist(img)
        return cv2.medianBlur(img, 3)
    except Exception as e:
        st.error(f"Image processing error: {str(e)}")
        st.stop()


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


def predict_fingerprint(image, models, material_model, scaler, le_fake_real, le_material):
    """Enhanced prediction with material validation"""
    try:
        # Preprocess and extract features
        processed_img = preprocess_image(image)
        features = extract_features(processed_img)
        features_scaled = scaler.transform([features])

        # Binary classification
        model_scores = {}
        for name, model in models.items():
            proba = model.predict_proba(features_scaled)[0]
            fake_idx = np.where(model.classes_ == 1)[0][0]  # Find fake class index
            model_scores[name] = float(proba[fake_idx])

        avg_fake_prob = float(np.mean(list(model_scores.values())))
        final_label = "Fake" if avg_fake_prob > 0.5 else "Real"

        # Material prediction only for fake samples
        spoofing_material = None
        if final_label == "Fake":
            material_pred = material_model.predict(features_scaled)[0]
            spoofing_material = le_material.inverse_transform([material_pred])[0]

            # Validate against known materials
            valid_materials = le_material.classes_
            if spoofing_material not in valid_materials:
                spoofing_material = "unknown_material"

        return final_label, spoofing_material, model_scores, avg_fake_prob
    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        st.stop()


# App flow control
if not st.session_state.logged_in:
    st.title("Fingerprint Analysis System Login")
    login_form()
else:
    main_app()