import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array

TEST_IMAGE_PATH = 'dakota-johnson-dress-66695ecc1120a.avif'       
MODEL_FILE = 'bodysense_custom_model.keras'
LABELS_FILE = 'class_names.txt'

TRAIT_SENTIMENT = {
    'Eyes_Direct': 'Positive', 'Head_Straight': 'Positive', 'Head_Tilt': 'Positive',
    'Shoulders_Open': 'Positive', 'Shoulders_Relaxed': 'Positive',
    'Hands_Open': 'Positive', 'Hands_Relaxed': 'Positive', 'Torso_Frontal': 'Positive',
    'Hands_Gesturing': 'Positive', 'Smile': 'Positive', 'Leaning_Forward': 'Positive',

    'Eyes_Avoiding': 'Negative', 'Eyes_Downcast': 'Negative', 'Eyes_Darting': 'Negative',
    'Head_Stiff': 'Negative', 'Head_Dropped': 'Negative', 'Head_Down': 'Negative',
    'Shoulders_Raised': 'Negative', 'Shoulders_Slumped': 'Negative', 'Shoulders_Shrunk': 'Negative',
    'Hands_Clenched': 'Negative', 'Hands_Hidden': 'Negative', 'Hands_Fidgeting': 'Negative',
    'Hands_Gripping': 'Negative', 'Arms_Crossed': 'Negative', 'Torso_Turned_Away': 'Negative',
    'Torso_Hunched': 'Negative'
}

def generate_report(image_path):
    if not os.path.exists(MODEL_FILE) or not os.path.exists(LABELS_FILE):
        print("❌ Error: Model or Labels file missing.")
        return
    if not os.path.exists(image_path):
        print(f"❌ Error: Image '{image_path}' not found.")
        return

    print("⏳ Mindscape is analyzing your image...")

    model = tf.keras.models.load_model(MODEL_FILE)
    with open(LABELS_FILE, 'r') as f:
        class_names = f.read().splitlines()

    try:
      
        img = load_img(image_path, target_size=(224, 224), color_mode='rgb')
        img_array = img_to_array(img)
        img_batch = np.expand_dims(img_array, axis=0)
    except Exception as e:
        print(f"❌ Error reading image: {e}")
        return

    predictions = model.predict(img_batch, verbose=0)[0]

    positive_score = 0.0
    negative_score = 0.0
    detected_traits = []

    paired_results = list(zip(predictions, class_names))
    paired_results.sort(key=lambda x: x[0], reverse=True)

    for score, label in paired_results:
        if score > 0.15:
            sentiment = TRAIT_SENTIMENT.get(label, 'Neutral')
            
            if sentiment == 'Positive':
                positive_score += score
            elif sentiment == 'Negative':
                negative_score += score
            
            if score > 0.20:
                detected_traits.append((label, sentiment))
    total_signal = positive_score + negative_score
    
    if total_signal == 0:
        final_score = 50
    else:
        final_score = (positive_score / total_signal) * 100

    print("\n" + "="*40)
    print(f"📘  MINDSCAPE AWARENESS REPORT")
    print("="*40)

    print(f"\n📊 BODY COMFORT SCORE: {final_score:.1f}/100")
    bar_len = int(final_score // 5)
    print(f"   [{'█' * bar_len}{'.' * (20 - bar_len)}]")

    print("\n🧐 ANALYSIS:")
    
    if final_score >= 65:
        print("   You appear CAMERA COMFORTABLE & CONFIDENT.")
        print("   Your body language suggests a state of openness. The detected cues")
        print("   indicate that you feel secure in your space and willing to engage.")
        print("\n💡 MINDSCAPE INSIGHT:")
        print("   You are projecting strong self-worth. Keep nurturing this positive")
        print("   connection between your mind and body.")

    elif 40 <= final_score < 65:
        print("   You appear MODERATELY COMFORTABLE (Mixed Signals).")
        print("   Our model detects a mix of confidence and slight hesitation.")
        print("   You might be partially engaging but holding back some energy.")
        print("\n💡 MINDSCAPE INSIGHT:")
        print("   If you feel tense, try dropping your shoulders and uncrossing your")
        print("   limbs. Physical openness can often trick the mind into feeling calmer.")

    else:
        print("   You appear to have HIGH AWARENESS NEEDS (Signs of Tension).")
        print("   Your non-verbal cues suggest discomfort, withdrawal, or anxiety.")
        print("   It seems like your body is trying to protect itself or hide.")
        print("\n💡 MINDSCAPE INSIGHT:")
        print("   This posture often happens when we criticize ourselves internally.")
        print("   Remember: This image captures a moment, not your value.")
        print("   Try taking a deep breath and checking if your hands are clenched.")

    if detected_traits:
        print("\n🔍 DETECTED CUES:")
        for label, sentiment in detected_traits:
            icon = "✅" if sentiment == 'Positive' else "⚠️ "
            print(f"   {icon} {label}")
    else:
        print("\n🔍 DETECTED CUES:")
        print("   (No strong specific traits detected. Image might be unclear.)")

    print("="*40 + "\n")

if __name__ == "__main__":
    generate_report(TEST_IMAGE_PATH)