import os
import pandas as pd
import pydicom
import cv2
import numpy as np

# ==========================================
# TODO: Update these paths based on your machine
# ==========================================
RAW_DATA_DIR = "forensics_project/dataset/archive (2)/CT_Scans/EXP2_open" # Where the numbered folders are
CSV_FILE_PATH = "forensics_project/dataset/archive (2)/labels_exp2.csv" # The Kaggle answer key
TARGET_DIR = "forensics_project/dataset/CT_Deepfake_Forensics" # Where we want them to go

# TODO: Check the Kaggle CSV and update these column names to match exactly
COL_SCAN_ID = "uuid" # The column detailing the folder number
COL_SLICE_ID = "slice"          # The column detailing the slice number
COL_CLASS = "type"         # The column detailing TB, TM, FB, or FM

def setup_directories():
    """Creates the target directory structure if it doesn't exist."""
    classes = ['TB', 'TM', 'FB', 'FM']
    for cls in classes:
        path = os.path.join(TARGET_DIR, cls)
        os.makedirs(path, exist_ok=True)
    print("Target directories created.")

def convert_dicom_to_png(dicom_path, output_path):
    """
    Reads a DICOM file, applies a Lung Window to preserve 
    critical tissue features, and saves as PNG.
    """
    try:
        dicom_data = pydicom.dcmread(dicom_path)
        
        # Extract raw pixels and convert to Hounsfield Units (HU)
        image = dicom_data.pixel_array
        intercept = dicom_data.RescaleIntercept if 'RescaleIntercept' in dicom_data else 0
        slope = dicom_data.RescaleSlope if 'RescaleSlope' in dicom_data else 1
        hu_image = image * slope + intercept

        # Define Lung Window (Standard radiological values)
        window_center = -600
        window_width = 1500
        
        # Calculate the min and max HU values for the lung tissue
        img_min = window_center - window_width // 2
        img_max = window_center + window_width // 2
        
        # Clip the image: anything denser than img_max becomes white, 
        # anything lighter than img_min becomes black.
        windowed_img = np.clip(hu_image, img_min, img_max)
        
        # Normalize strictly within this lung window to 0-255
        windowed_img = (windowed_img - img_min) / (img_max - img_min)
        final_image = (windowed_img * 255).astype(np.uint8)
        
        cv2.imwrite(output_path, final_image)
        return True
    except Exception as e:
        print(f"Error processing {dicom_path}: {e}")
        return False

def organize_dataset():
    setup_directories()
    
    # Load the answer key
    print("Loading CSV...")
    df = pd.read_csv(CSV_FILE_PATH)
    
    success_count = 0
    
    # Loop through each row in the CSV
    for index, row in df.iterrows():
        scan_id = str(row[COL_SCAN_ID])
        slice_id = str(row[COL_SLICE_ID])
        label = str(row[COL_CLASS]).upper()
        
        if label not in ['TB', 'TM', 'FB', 'FM']:
            continue # Skip unknown labels
            
        # Construct the path to the raw DICOM file
        # Note: Depending on the Kaggle format, the DICOM files might have 
        # specific naming conventions (e.g., '1-045.dcm' or just '45.dcm').
        # Adjust the string formatting below if necessary.
        dicom_filename = f"{slice_id}.dcm" 
        raw_dicom_path = os.path.join(RAW_DATA_DIR, scan_id, dicom_filename)
        
        # Construct the target path
        new_filename = f"scan{scan_id}_slice{slice_id}.png"
        target_path = os.path.join(TARGET_DIR, label, new_filename)
        
        if os.path.exists(raw_dicom_path):
            if convert_dicom_to_png(raw_dicom_path, target_path):
                success_count += 1
                if success_count % 50 == 0:
                    print(f"Processed {success_count} images...")
        else:
            print(f"Warning: Could not find raw file at {raw_dicom_path}")

    print(f"\nOrganization complete! Successfully extracted {success_count} PNG slices.")

if __name__ == "__main__":
    organize_dataset()