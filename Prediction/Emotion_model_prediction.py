import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import os
from collections import Counter

model = tf.keras.models.load_model('emotion_model_upgraded.h5')
IMG_WIDTH, IMG_HEIGHT = 48, 48

class_labels = ['angry', 'happy', 'sad', 'surprise']
print("Model loaded successfully.\n")

test_images_dir = r'C:\Python Programs\Minor 1\My_Four_Images'

all_probability_predictions = []

all_label_predictions = []

print(f"--- Processing images in: {test_images_dir} ---")

for filename in os.listdir(test_images_dir):
    image_path = os.path.join(test_images_dir, filename)

    if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        continue

    try:
        test_image = image.load_img(
            image_path,
            color_mode='grayscale',
            target_size=(IMG_WIDTH, IMG_HEIGHT)
        )
        img_array = image.img_to_array(test_image)
        img_batch = np.expand_dims(img_array, axis=0)

        prediction_probs = model.predict(img_batch, verbose=0)
        
        all_probability_predictions.append(prediction_probs[0]) # [0] to get the array

        predicted_class_index = np.argmax(prediction_probs)
        predicted_emotion = class_labels[predicted_class_index]
        
        print(f"File: {filename:20}  ->  Predicted Emotion: {predicted_emotion.capitalize()}")
        all_label_predictions.append(predicted_emotion)

    except Exception as e:
        print(f"Error processing {filename}: {e}")



print("\n--- Final Aggregated Result ---")
if not all_probability_predictions:
    print("No images were found or processed.")
else:

    prediction_counts = Counter(all_label_predictions)
    mode_result, mode_count = prediction_counts.most_common(1)[0]
    print(f"Individual Predictions (Mode): {all_label_predictions}")
    print(f"The most common prediction was: {mode_result.capitalize()} ({mode_count} votes)\n")

    average_probs = np.mean(all_probability_predictions, axis=0)
    
    final_class_index = np.argmax(average_probs)
    final_result = class_labels[final_class_index]
    final_confidence = average_probs[final_class_index]
    
    print("--- Average Confidence Scores ---")
    for i, label in enumerate(class_labels):
        print(f"{label.capitalize()}: {average_probs[i]*100:6.2f}%")
        
    print("\n-----------------------------")
    print(f"😄 Resultant Emotion (from Avg. Confidence): {final_result.capitalize()}")
    print(f"(Confidence: {final_confidence*100:.2f}%)")
    print("-----------------------------")