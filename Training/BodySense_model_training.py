import os
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense, GlobalAveragePooling2D, Dropout, 
    Conv2D, MaxPooling2D, Input, Rescaling, 
    RandomFlip, RandomRotation, RandomZoom
)
from tensorflow.keras.optimizers import Adam

# ==============================================================================
# 🟢 CONFIGURATION
# ==============================================================================
DATASET_DIR = 'dataset/'   
IMG_SIZE = 224             
BATCH_SIZE = 8             
EPOCHS = 60             

def load_data_from_folders():
    print(f"--- 📂 Scanning folders in '{DATASET_DIR}' ---")
    image_data = []
    label_list = []
    
    if not os.path.exists(DATASET_DIR):
        print(f"❌ Error: Folder '{DATASET_DIR}' not found!")
        return None, None, None, None

    for folder_name in os.listdir(DATASET_DIR):
        folder_path = os.path.join(DATASET_DIR, folder_name)
        if not os.path.isdir(folder_path) or folder_name.startswith('.'): continue

        # Split folder name into labels
        current_labels = folder_name.split('_')
        print(f"   Found folder: '{folder_name}' -> Labels: {current_labels}")

        files = os.listdir(folder_path)
        for img_name in files:
            if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                try:
                    img = load_img(os.path.join(folder_path, img_name), target_size=(IMG_SIZE, IMG_SIZE))
                    img_array = img_to_array(img)
                    image_data.append(img_array)
                    label_list.append(current_labels)
                except Exception:
                    pass

    if not image_data:
        print("❌ No valid images found!")
        return None, None, None, None

    X = np.array(image_data)
    # Note: We do NOT use ResNet preprocessing here. We handle normalization inside the model.

    mlb = MultiLabelBinarizer()
    Y = mlb.fit_transform(label_list)
    
    print(f"\n✅ Loaded {len(X)} images.")
    print(f"✅ Classes: {mlb.classes_}")
    return X, Y, len(mlb.classes_), mlb.classes_

def build_custom_cnn(num_classes):
    """
    Defines a custom Convolutional Neural Network from scratch.
    Structure: [Input] -> [Augmentation] -> [Conv Blocks] -> [Dense Layers] -> [Output]
    """
    model = Sequential([
        Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
        
        # 1. Normalization (0-255 -> 0-1)
        Rescaling(1./255),

        # 2. Data Augmentation (Crucial for training from scratch!)
        # This prevents the model from just memorizing the exact pixels.
        RandomFlip("horizontal"),
        RandomRotation(0.1),
        RandomZoom(0.1),

        # 3. Convolutional Block 1 (Detects Edges/Colors)
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        MaxPooling2D((2, 2)),

        # 4. Convolutional Block 2 (Detects Shapes/Textures)
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        MaxPooling2D((2, 2)),

        # 5. Convolutional Block 3 (Detects Body Parts/Postures)
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        MaxPooling2D((2, 2)),

        # 6. Classification Head
        GlobalAveragePooling2D(), # Flattens the 3D maps into 1D vector
        Dense(128, activation='relu'),
        Dropout(0.5), # Randomly disconnects neurons to force learning
        
        # Output Layer (Sigmoid for Multi-Label)
        Dense(num_classes, activation='sigmoid')
    ])
    return model

def train_model():
    # Step 1: Load Data
    X, Y, num_classes, class_names = load_data_from_folders()
    if X is None: return

    # Step 2: Split Data
    X_train, X_val, Y_train, Y_val = train_test_split(X, Y, test_size=0.2, random_state=42)

    # Step 3: Build Custom Model
    print("\n--- 🏗️ Building Custom CNN (No Pre-training) ---")
    model = build_custom_cnn(num_classes)
    
    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    
    model.summary() # Prints the architecture to your terminal

    # Step 4: Train
    print("\n--- 🚀 Starting Training from Scratch ---")
    model.fit(X_train, Y_train, 
              validation_data=(X_val, Y_val),
              epochs=EPOCHS, 
              batch_size=BATCH_SIZE)

    # Step 5: Save
    model.save('bodysense_custom_model.keras')
    with open('class_names.txt', 'w') as f:
        f.write('\n'.join(class_names))

    print("\n🎉 SUCCESS! Custom model saved.")

if __name__ == "__main__":
    train_model()