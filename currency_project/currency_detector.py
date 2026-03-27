import cv2
import numpy as np
import tensorflow as tf
import pyttsx3

# ----------------------------
# Load Trained Model
# ----------------------------
model = tf.keras.models.load_model("currency_model.keras")

# Class labels (MUST match training folder order)
class_names = ['10','20','200','50','500','background']

# Voice engine
engine = pyttsx3.init()

# Total amount
total_amount = 0

# Stability variables
last_label = ""
same_count = 0
note_added = False

# Start camera
cap = cv2.VideoCapture(0)

print("Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ----------------------------
    # Preprocess Image
    # ----------------------------
    img = cv2.resize(frame, (224,224))
    img = img / 255.0
    img = np.reshape(img, (1,224,224,3))

    # ----------------------------
    # Predict
    # ----------------------------
    prediction = model.predict(img, verbose=0)
    class_index = np.argmax(prediction)
    confidence = np.max(prediction)
    print(prediction)


    label = class_names[class_index]

    # ----------------------------
    # Detection Logic (Stable)
    # ----------------------------
    if confidence > 0.97 and label != "background":

        if label == last_label:
            same_count += 1
        else:
            same_count = 0

        last_label = label

        # Detect only if same note appears for 15 frames
        if same_count > 15 and not note_added:
            amount = int(label)
            total_amount += amount

            text = f"Detected {amount} rupees. Total is {total_amount}"
            print(text)

            engine.say(text)
            engine.runAndWait()

            note_added = True

    else:
        # Reset when no note detected
        same_count = 0
        note_added = False

    # ----------------------------
    # Display on Screen
    # ----------------------------
    cv2.putText(frame, f"{label} ({confidence:.2f})", (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.putText(frame, f"Total: {total_amount}", (20,80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)

    cv2.imshow("Currency Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release camera
cap.release()
cv2.destroyAllWindows()
