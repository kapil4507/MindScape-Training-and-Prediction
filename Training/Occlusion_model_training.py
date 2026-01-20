import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from pathlib import Path

# --- Configuration ---
# 1. CRITICAL: ENSURE THIS PATH MATCHES YOUR FOLDER LOCATION EXACTLY!
PROJECT_ROOT = 'C:/Users/Sidhi/Desktop/MinorProject_COFW' 
PROCESSED_DIR = Path(PROJECT_ROOT) / 'data' / '02_processed'

# Training Parameters
IMAGE_SIZE = 96
CHANNELS = 3
NUM_LANDMARKS_AND_OCCLUSIONS = 87 # (29 x 2 coords) + (29 x 1 occlusion flags)
BATCH_SIZE = 64
EPOCHS = 50 
LEARNING_RATE = 0.001

# Model Definition
def create_cnn_model():
    """
    Defines a deep CNN architecture suitable for facial landmark regression.
    """
    model = Sequential([
        # Block 1
        Conv2D(32, (3, 3), activation='relu', input_shape=(IMAGE_SIZE, IMAGE_SIZE, CHANNELS)),
        MaxPooling2D((2, 2)),
        
        # Block 2
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        # Block 3
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        # Block 4
        Conv2D(256, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        # Flatenning
        Flatten(),
        
        # Dense Layers
        Dense(512, activation='relu'),
        Dropout(0.5), # Regularization to prevent overfitting
        
        # Output Layer: predicts 87 values (58 coordinates + 29 occlusion flags)
        Dense(NUM_LANDMARKS_AND_OCCLUSIONS, activation='sigmoid') # Use sigmoid to keep normalized coords between 0 and 1
    ])
    
    # Compile the model using Adam optimizer and Mean Squared Error (MSE) loss
    model.compile(optimizer=Adam(learning_rate=LEARNING_RATE), 
                  loss='mse', 
                  metrics=['mae']) # Mean Absolute Error for better interpretability
    return model

# --- Main Training Logic ---
if __name__ == '__main__':
    print("Starting Model Training phase...")
    
    # 1. Load Data
    X_train_path = PROCESSED_DIR / 'X_train.npy'
    Y_train_path = PROCESSED_DIR / 'Y_train_landmarks_occlusion.npy'
    
    try:
        X_train = np.load(X_train_path)
        Y_train = np.load(Y_train_path)
        print(f"Data loaded: X_train shape {X_train.shape}, Y_train shape {Y_train.shape}")
    except FileNotFoundError:
        print(f"Error: Could not find processed files. Ensure data_preprocessing.py ran successfully.")
        exit()

    # 2. Normalize Image Data (Scale pixel values from 0-255 to 0-1)
    X_train = X_train.astype('float32') / 255.0
    
    # 3. Define and Compile Model
    model = create_cnn_model()
    model.summary()

    # 4. Train the Model
    print("\n--- Training Model ---")
    history = model.fit(
        X_train, Y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_split=0.1, # Use 10% of training data for validation
        verbose=1
    )

    # 5. Save the Model
    model_save_path = Path(PROJECT_ROOT) / 'models' / 'face_landmark_cnn_model.h5'
    
    # Ensure models directory exists
    model_save_path.parent.mkdir(parents=True, exist_ok=True)
    
    model.save(model_save_path)
    
    print("\n--- Model Training Complete! ---")
    print(f"Model saved successfully to: {model_save_path}")
    print("\nNext: Evaluate and Integrate the Model.")