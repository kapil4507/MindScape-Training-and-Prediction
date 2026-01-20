import numpy as np
import tensorflow as tf
import cv2
from pathlib import Path

# --- Configuration ---
# --- Configuration ---
# Use 'r' to handle Windows backslashes correctly
PROJECT_ROOT = r'C:\Python Programs\Minor 1' 

# CHANGED: Removed 'models' folder because the .h5 file is in the main folder
MODEL_PATH = Path(PROJECT_ROOT) / 'face_landmark_cnn_model.h5'

# --- TEST IMAGE SETUP ---
# CHANGED: Removed 'data' folder and selected a specific image from your screenshot
# You can change 'S011_001_00000016.png' to any other image name you see in that folder.
TEST_IMAGE_PATH = Path(PROJECT_ROOT) / 'WIN_20251121_11_51_24_Pro.jpg'
# ---
# ---

OUTPUT_SIZE = (96, 96) # Must match training size
DESIRED_EYE_X = 0.35

# --- Alignment Function (Copied from data_preprocessing.py) ---
def align_face(image, landmarks, target_size=OUTPUT_SIZE, desired_left_eye_x=DESIRED_EYE_X):
    # This function is critical: it must be identical to the one used for training.
    
    # Estimate eye coordinates based on COFW 29-landmark standard indices
    left_eye_center = (landmarks[18], landmarks[18 + 29]) 
    right_eye_center = (landmarks[21], landmarks[21 + 29])

    dY = right_eye_center[1] - left_eye_center[1]
    dX = right_eye_center[0] - left_eye_center[0]
    angle = np.degrees(np.arctan2(dY, dX))

    desired_right_eye_x = 1.0 - desired_left_eye_x
    desired_eye_dist = desired_right_eye_x - desired_left_eye_x
    current_eye_dist = np.sqrt((dX ** 2) + (dY ** 2))
    desired_dist_pixels = desired_eye_dist * target_size[0]
    scale = desired_dist_pixels / current_eye_dist

    eyes_center = ((left_eye_center[0] + right_eye_center[0]) / 2, 
                   (left_eye_center[1] + right_eye_center[1]) / 2)
    M = cv2.getRotationMatrix2D(eyes_center, angle, scale)

    desired_center = (target_size[0] * desired_left_eye_x, target_size[1] * desired_left_eye_x)
    M[0, 2] += desired_center[0] - eyes_center[0]
    M[1, 2] += desired_center[1] - eyes_center[1]

    aligned_face = cv2.warpAffine(
        image, M, target_size, 
        flags=cv2.INTER_CUBIC
    )

    return aligned_face, M, scale

# --- Integration Logic ---
def run_prediction(model, image_path):
    print(f"Loading image for prediction: {image_path}")
    
    # 1. Load the original image
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        print(f"ERROR: Could not load image at {image_path}. Please check the path.")
        return

    # Simple preprocessing: Resize and Normalize
    img_resized = cv2.resize(img_bgr, OUTPUT_SIZE)
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    X_test = img_rgb.astype('float32') / 255.0
    X_test = np.expand_dims(X_test, axis=0)

    print("Running prediction...")
    
    # 2. Predict
    Y_pred = model.predict(X_test)[0] 

    # 3. Extract Data
    landmarks_pred_normalized = Y_pred[:58]
    landmarks_pred_pixels = (landmarks_pred_normalized * OUTPUT_SIZE[0]).astype(int)
    occlusions_pred = Y_pred[58:] # These are the probabilities (0.0 to 1.0)
    
    # --- NEW: SCORING LOGIC ---
    # We count how many landmarks have an occlusion probability > 50%
    occlusion_threshold = 0.5
    total_landmarks = 29
    
    # Count points where model thinks it is hidden
    hidden_points_count = np.sum(occlusions_pred > occlusion_threshold)
    
    # Calculate Percentage (0% = Fully Visible, 100% = Fully Hidden)
    occlusion_percentage = (hidden_points_count / total_landmarks) * 100
    
    # Determine Status Label
    if occlusion_percentage <= 10:
        status = "CLEAR / VISIBLE"
        status_color = (0, 255, 0) # Green
    elif occlusion_percentage <= 40:
        status = "PARTIALLY HIDDEN"
        status_color = (0, 255, 255) # Yellow
    else:
        status = "HEAVILY OCCLUDED"
        status_color = (0, 0, 255) # Red

    # Print Score to Console
    print("\n" + "="*30)
    print(f"PREDICTION REPORT")
    print(f"Status: {status}")
    print(f"Occlusion Score: {occlusion_percentage:.2f}% (Lower is better)")
    print(f"Hidden Points: {hidden_points_count}/{total_landmarks}")
    print("="*30 + "\n")
    # --------------------------

    # 4. Visualize Results
    img_output = img_resized.copy() 
    
    x_coords = landmarks_pred_pixels[:29]
    y_coords = landmarks_pred_pixels[29:]
    
    for x, y, occ in zip(x_coords, y_coords, occlusions_pred):
        # Green for visible, Red for occluded
        if occ > occlusion_threshold:
            point_color = (0, 0, 255) # Red
            radius = 2
        else:
            point_color = (0, 255, 0) # Green
            radius = 2
        
        cv2.circle(img_output, (x, y), radius, point_color, -1)

    # 5. Draw Score on Image
    # Add a black background bar for text readability
    cv2.rectangle(img_output, (0, 0), (96, 20), (0, 0, 0), -1)
    
    # Write the status text
    display_text = f"{occlusion_percentage:.0f}% Hidden"
    cv2.putText(img_output, display_text, (5, 14), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, status_color, 1)

    print("Displaying result...")
    
    # Scale up the image 3x so it's easier to see on screen
    img_large = cv2.resize(img_output, (300, 300), interpolation=cv2.INTER_NEAREST)
    
    cv2.imshow(f'Result: {status}', img_large)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# --- Integration Logic ---

if __name__ == '__main__':
    # Define custom objects dictionary for loading
    custom_objects = {
        'mse': tf.keras.losses.MeanSquaredError(), # Map loss function
        'mae': tf.keras.metrics.MeanAbsoluteError() # Map metric
    }
    
    # 1. Load the trained model
    try:
        # Load the model, providing the custom_objects dictionary
        model = tf.keras.models.load_model(MODEL_PATH, custom_objects=custom_objects)
        print("Trained model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Please ensure face_landmark_cnn_model.h5 exists in the models folder and retry.")
        exit()

    # 2. Run prediction on the test image
    if not TEST_IMAGE_PATH.is_file():
        print("\n!!! WARNING: Test image not found !!!")
        print(f"Please place a test image (e.g., 'test_image.jpg') in the '{TEST_IMAGE_PATH.parent.name}' folder")
    else:
        run_prediction(model, TEST_IMAGE_PATH)