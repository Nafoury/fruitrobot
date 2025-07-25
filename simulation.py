import cv2
import numpy as np
from tensorflow.keras.models import load_model
import tkinter as tk
from PIL import Image, ImageTk

# Load model and labels
model = load_model('model/model.keras')
labels = ["apple", "banana", "redapple"]

# Tkinter setup
window = tk.Tk()
window.title("Fruit Sorting Robot Simulation")
video_label = tk.Label(window)
video_label.pack()
result_label = tk.Label(window, text="Waiting for prediction...", font=("Arial", 20))
result_label.pack()

# Capture webcam
cap = cv2.VideoCapture(0)

def predict_and_display():
    ret, frame = cap.read()
    if not ret:
        window.after(10, predict_and_display)
        return

    # Convert to HSV for better segmentation
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Define color range for segmentation (you can fine-tune this)
    lower_color = np.array([0, 50, 50])
    upper_color = np.array([35, 255, 255])
    mask = cv2.inRange(hsv, lower_color, upper_color)

    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    fruit_box = None
    if contours:
        # Get largest contour
        contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(contour)

        # Draw bounding box
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        fruit_box = frame[y:y + h, x:x + w]

    # If fruit is detected, predict on it
    if fruit_box is not None and fruit_box.size > 0:
        resized = cv2.resize(fruit_box, (64, 64))
        normalized = np.expand_dims(resized / 255.0, axis=0)

        prediction = model.predict(normalized)
        predicted_index = np.argmax(prediction)
        confidence = np.max(prediction)
        label = labels[predicted_index]

        if confidence < 0.5:
            label_text = "❓ Low confidence"
            color = "gray"
        elif label == "apple":
            label_text = f"🍎 Apple ({confidence:.2f}) → Move to red box!"
            color = "red"
        elif label == "banana":
            label_text = f"🍌 Banana ({confidence:.2f}) → Move to yellow box!"
            color = "orange"
        elif label == "redapple":
            label_text = f"🍎 Red Apple ({confidence:.2f}) → Move to special box!"
            color = "darkred"
        else:
            label_text = "❓ Unknown"
            color = "black"

        result_label.config(text=label_text, fg=color)
    else:
        result_label.config(text="No fruit detected", fg="gray")

    # Display the updated frame
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(rgb_frame)
    imgtk = ImageTk.PhotoImage(image=img_pil)
    video_label.imgtk = imgtk
    video_label.configure(image=imgtk)

    window.after(100, predict_and_display)

# Clean up
def on_closing():
    cap.release()
    cv2.destroyAllWindows()
    window.destroy()

window.protocol("WM_DELETE_WINDOW", on_closing)
predict_and_display()
window.mainloop()
