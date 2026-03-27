
import cv2
import numpy as np
import time
from tensorflow.keras.models import load_model
import pyttsx3

# Initialize voice engine
engine = pyttsx3.init()
engine.setProperty('rate', 150)  # Speed of speech
engine.setProperty('volume', 1.0)  # Volume 0.0-1.0


# ✅ Load your trained model
model = load_model("currency_model.keras")

# ⚡ Correct class order from training
class_names = ['10', '20', '200', '50', '500', 'background']

# --- Configuration ---
CONFIDENCE_THRESHOLD = 0.7  # Lowered to catch uncertain notes
STABLE_FRAMES = 10          # Number of consecutive frames to confirm prediction
COOLDOWN_TIME = 2           # Seconds to wait before adding same note again

# --- Initialize camera ---
cap = cv2.VideoCapture(0)

# --- Variables ---
last_prediction = None
stable_count = 0
last_added_time = 0
total_amount = 0

print("Camera started... Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Preprocess frame for model
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # Ensure RGB
    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    # Predict
    prediction = model.predict(img, verbose=0)
    confidence = np.max(prediction)
    class_index = np.argmax(prediction)
    current_prediction = class_names[class_index]

    # --- Background / low confidence ---
    if current_prediction == "background" or confidence < CONFIDENCE_THRESHOLD:
        cv2.putText(frame, "No Currency / Low Confidence",
                    (50, 50), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 0, 255), 2)
        stable_count = 0
        last_prediction = None

    else:
        # Check for stable prediction
        if current_prediction == last_prediction:
            stable_count += 1
        else:
            stable_count = 0

        last_prediction = current_prediction

        # Add amount only if stable and cooldown passed
        if stable_count > STABLE_FRAMES and (time.time() - last_added_time) > COOLDOWN_TIME:
            value = int(current_prediction)
            total_amount += value
            print(f"{value} rupees added. Total = {total_amount}")
            last_added_time = time.time()
            stable_count = 0
                # --- Voice Output ---
            engine.say(f"{value} rupees added. Total is {total_amount} rupees")
            engine.runAndWait()


        # Display prediction on frame
        cv2.putText(frame, f"{current_prediction} Rs ({confidence:.2f})",
                    (50, 50), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2)

    # Display total
    cv2.putText(frame, f"Total: {total_amount}",
                (50, 100), cv2.FONT_HERSHEY_SIMPLEX,
                1, (255, 0, 0), 2)

    # Show frame
    cv2.imshow("Currency Detector", frame)

    # Quit on Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# --- Speak final total ---
engine.say(f"Final total is {total_amount} rupees")
engine.runAndWait()

