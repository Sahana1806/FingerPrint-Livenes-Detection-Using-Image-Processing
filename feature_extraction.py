import os
import cv2
import numpy as np
import pandas as pd
from skimage.filters import gabor
from skimage.feature import hog

# Paths
DATASET_PATH = "FILE LOCATION"  # Change this to your dataset path
OUTPUT_CSV = "FILE NAME NEED TO BE SAVED WITH .CSV EXTENSION"


# Gabor Filters
def extract_gabor_features(image):
    frequencies = [0.1, 0.2, 0.3, 0.4]
    thetas = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    features = []
    for theta in thetas:
        for freq in frequencies:
            filt_real, filt_imag = gabor(image, frequency=freq, theta=theta)
            features.append(filt_real.mean())
            features.append(filt_imag.mean())
    return np.array(features)


# PHOG Feature Extraction
def extract_phog(image):
    phog_features = hog(image, orientations=8, pixels_per_cell=(16, 16),
                        cells_per_block=(1, 1), visualize=False)
    return phog_features


# ORB Feature Extraction
def extract_orb_features(image):
    orb = cv2.ORB_create()
    keypoints, descriptors = orb.detectAndCompute(image, None)
    if descriptors is None:
        return np.zeros(32)  # ORB descriptor size is 32
    return descriptors.flatten()[:32]  # Limit to first 32 values to maintain consistency


# Process All Images
def process_images(dataset_path, output_csv):
    data = []
    feature_length = 0  # To track number of features

    for root, dirs, files in os.walk(dataset_path):
        for file in files:
            if file.endswith(".png") or file.endswith(".jpg") or file.endswith(".bmp"):
                file_path = os.path.join(root, file)

                # Determine if Live or Fake
                label = 1 if "Live" in root else 0  # Live = 1, Fake = 0

                # Identify Spoofing Material (Extracted from folder name)
                spoof_material = "Live" if label == 1 else os.path.basename(root)

                # Load Image
                image = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
                if image is None:
                    print(f"Error loading image: {file_path}")
                    continue
                image = cv2.resize(image, (128, 128))  # Resize for consistency

                # Extract Features
                gabor_feat = extract_gabor_features(image)
                phog_feat = extract_phog(image)
                orb_feat = extract_orb_features(image)

                # Combine Features
                features = np.concatenate([gabor_feat, phog_feat, orb_feat])
                feature_length = len(features)  # Update feature length for header

                data.append([file_path, label, spoof_material] + features.tolist())

    if len(data) == 0:
        print("No images found! Please check the dataset path.")
        return

    # Save to CSV
    columns = ["file_path", "label", "spoof_material"] + [f"feature_{i}" for i in range(feature_length)]
    df = pd.DataFrame(data, columns=columns)
    df.to_csv(output_csv, index=False)
    print(f"Feature extraction complete! Features saved to {output_csv}")


# Run Feature Extraction
process_images(DATASET_PATH, OUTPUT_CSV)
