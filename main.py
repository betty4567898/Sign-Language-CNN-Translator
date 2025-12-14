import cv2
import numpy as np
import tensorflow.keras as keras
import pyttsx3
import threading

# Initialize Text-to-Speech engine
engine = pyttsx3.init()

def speak(text):
    """Function to speak text in a separate thread so video doesn't freeze"""
    try:
        engine.say(text)
        engine.runAndWait()
    except:
        # This can happen if the engine is busy or not initialized correctly
        print(f"Could not speak: {text}")
        pass

# Load the trained model
print("Loading model...")
try:
    model = keras.models.load_model('sign_cnn_model.h5')
except Exception as e:
    print(f"Error loading model: {e}")
    print("Please run train_model.py first to create 'sign_cnn_model.h5'.")
    exit()
    
label_map = {0: 'A', 1: 'B', 2: 'C'} # Must match training script

cap = cv2.VideoCapture(0)

last_prediction = ""
frame_counter = 0

print("Starting camera...")
while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)
    
    # Draw ROI
    cv2.rectangle(frame, (100, 100), (400, 400), (255, 255, 255), 2)
    
    # Preprocess ROI
    roi = frame[100:400, 100:400]
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    roi_gray_resized = cv2.resize(roi_gray, (64, 64))
    roi_normalized = roi_gray_resized / 255.0
    roi_reshaped = roi_normalized.reshape(1, 64, 64, 1)
    
    # Predict
    prediction = model.predict(roi_reshaped, verbose=0)
    class_idx = np.argmax(prediction)
    confidence = np.max(prediction)
    
    predicted_text = "Unknown"
    
    # Threshold for confidence (only show if model is 70% sure)
    if confidence > 0.7:
        predicted_text = label_map[class_idx]
        
        # Audio Logic: Speak only if the sign changes
        if predicted_text != last_prediction:
            # Run speak in a thread to prevent lag
            threading.Thread(target=speak, args=(predicted_text,)).start()
            last_prediction = predicted_text

    # --- UI / Subtitles ---
    # Display the predicted text on screen
    cv2.putText(frame, f"Translation: {predicted_text}", (10, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    # Display confidence score
    cv2.putText(frame, f"Conf: {round(float(confidence), 2)}", (10, 90), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.imshow("Sign Language Translator", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
