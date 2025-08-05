import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib  # For saving models
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve, classification_report

# Paths to Training and Testing Folders
TRAIN_FOLDER = "/content/Train"  # Change to your training CSVs folder
TEST_FOLDER = "/content/Test"    # Change to your testing CSVs folder
MODEL_SAVE_PATH = "/content/saved_models"  # Path to save trained models

# Ensure model save path exists
os.makedirs(MODEL_SAVE_PATH, exist_ok=True)

# Function to Load All CSVs from a Folder
def load_all_csvs(folder_path):
    df_list = []
    for file in os.listdir(folder_path):
        if file.endswith(".csv"):
            file_path = os.path.join(folder_path, file)
            df = pd.read_csv(file_path)
            df_list.append(df)
    return pd.concat(df_list, ignore_index=True) if df_list else None

# Load Training and Testing Data
train_df = load_all_csvs(TRAIN_FOLDER)
test_df = load_all_csvs(TEST_FOLDER)

# Combine Both for Label Encoding
combined_df = pd.concat([train_df, test_df])

# Encode Spoofing Material Labels
label_encoder_material = LabelEncoder()
combined_df["spoof_material"] = label_encoder_material.fit_transform(combined_df["spoof_material"])

# Encode Real vs. Fake Labels
label_encoder_fake_real = LabelEncoder()
combined_df["label"] = label_encoder_fake_real.fit_transform(combined_df["label"])  # 0 = Real, 1 = Fake

# Split Back
train_df["spoof_material"] = combined_df["spoof_material"].iloc[:len(train_df)].values
test_df["spoof_material"] = combined_df["spoof_material"].iloc[len(train_df):].values
train_df["label"] = combined_df["label"].iloc[:len(train_df)].values
test_df["label"] = combined_df["label"].iloc[len(train_df):].values

# Separate Features and Labels
X_train = train_df.drop(columns=["file_path", "label", "spoof_material"])
y_train_fake_real = train_df["label"]  # Binary classification (Real vs. Fake)
y_train_material = train_df["spoof_material"]  # Multiclass (Spoofing Material)

X_test = test_df.drop(columns=["file_path", "label", "spoof_material"])
y_test_fake_real = test_df["label"]
y_test_material = test_df["spoof_material"]

# Standardize Features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Save Scaler for Future Use
joblib.dump(scaler, os.path.join(MODEL_SAVE_PATH, "scaler.pkl"), compress=3)

# Model Definitions
models = {
    "SVM": SVC(kernel="rbf", probability=True),
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric="logloss"),
    "LightGBM": LGBMClassifier()
}

# Train & Save Models (4 Binary Classification Models)
results = {}
for name, model in models.items():
    print(f"\n🔹 Training {name}...")
    model.fit(X_train, y_train_fake_real)  # Train on binary classification (Real vs. Fake)

    # Predict on Test Data
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Compute Metrics
    accuracy = accuracy_score(y_test_fake_real, y_pred)
    f1 = f1_score(y_test_fake_real, y_pred)
    auc = roc_auc_score(y_test_fake_real, y_prob)

    # Compute EER (Equal Error Rate)
    fpr, tpr, thresholds = roc_curve(y_test_fake_real, y_prob)
    eer = thresholds[np.nanargmin(np.abs(fpr - (1 - tpr)))]  # Approximate EER

    # Save Each Model Separately
    model_filename = os.path.join(MODEL_SAVE_PATH, f"{name}_binary.pkl")
    joblib.dump(model, model_filename, compress=3)

    results[name] = {"Accuracy": accuracy, "F1 Score": f1, "AUC": auc, "EER": eer}
    print(f"{name} -> Accuracy: {accuracy:.4f}, F1 Score: {f1:.4f}, AUC: {auc:.4f}, EER: {eer:.4f}")

# Train Model for Spoofing Material Detection
print("\n🔹 Training RandomForest for Spoofing Material Detection...")
material_model = RandomForestClassifier(n_estimators=100, random_state=42)
material_model.fit(X_train, y_train_material)

# Predict Spoofing Material
y_pred_material = material_model.predict(X_test)

# Compute Spoofing Material Classification Report
print("\n🔍 Spoofing Material Classification Report:\n", classification_report(y_test_material, y_pred_material, target_names=label_encoder_material.classes_))

# Save Spoofing Material Model
joblib.dump(material_model, os.path.join(MODEL_SAVE_PATH, "RandomForest_material.pkl"), compress=3)

# Compare Model Performance
df_results = pd.DataFrame(results).T
print("\n📊 Model Performance Summary:\n", df_results)

# Plot ROC Curves
plt.figure(figsize=(10, 6))
for name, model in models.items():
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test_fake_real, y_prob)
    plt.plot(fpr, tpr, label=f"{name} (AUC: {roc_auc_score(y_test_fake_real, y_prob):.4f})")

plt.plot([0, 1], [0, 1], 'k--')  # Diagonal Line for Random Guess
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves for Different Models")
plt.legend()
plt.grid()
plt.show()

# Save Label Encoders for Future Use
joblib.dump(label_encoder_fake_real, os.path.join(MODEL_SAVE_PATH, "label_encoder_fake_real.pkl"), compress=3)
joblib.dump(label_encoder_material, os.path.join(MODEL_SAVE_PATH, "label_encoder_material.pkl"), compress=3)

print("\n All models and encoders saved successfully!")
