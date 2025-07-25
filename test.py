from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

# Load your saved model
model = load_model("model/model.keras")

# Load and preprocess the image
img_path = r"D:\fruitRobot\dataset\apple_158989157.jpg"  # ✅ fixed path
img = image.load_img(img_path, target_size=(64, 64))
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Predict
prediction = model.predict(img_array)
predicted_class = np.argmax(prediction)
confidence = np.max(prediction)

# Map class index to label
class_names = ['apple', 'banana', 'redapple']  # 👈 make sure this order matches your folders!
print(f"🔍 Predicted: {class_names[predicted_class]} ({confidence:.2f})")
