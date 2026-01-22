import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import matplotlib.pyplot as plt

# Charger le modele
model = tf.keras.models.load_model("../models/vehicle_classifier3.h5")
print("Modèle chargé !\n")

# Charger l'image
img_path = "../images_test/img31.jpg"
img = image.load_img(img_path, target_size=(224, 224))
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Prédiction
prediction = model.predict(img_array, verbose=0)
predicted_value = prediction[0][0]

# Classification binaire (0 = voiture, 1 = camion)
if predicted_value < 0.5:
    predicted_class = "camoin"
    confidence = (1 - predicted_value) * 100
else:
    predicted_class = " voiture"
    confidence = predicted_value * 100

# Affichage
print(f"Prediction : {predicted_class}")
print(f"Confiance  : {confidence:.2f}%")
print(f"Valeur brute : {predicted_value:.4f}\n")

# Visualisation
plt.figure(figsize=(8, 6))
plt.imshow(img)
plt.title(f"{predicted_class} - {confidence:.1f}%", fontsize=14, fontweight='bold')
plt.axis("off")
plt.tight_layout()
plt.show()
