import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt
import os

# 1 Chargement des modèles
# ==========================
print("Chargement des modèles...")

# Niveau 2 : modèle spécialisé (types de voitures)
model_voiture = tf.keras.models.load_model("../models/cnn_voiture_types_mobilenet_224.keras")

# Classes du modèle spécialisé voiture
classes_voiture = ["Berline", "Camionnette", "Citadine", "SUV", "Sportive"]

print("Modèles chargés avec succès !\n")

# 2 Chargement de l'image
img_path = "../images_test/img5.jpg"  
img = image.load_img(img_path, target_size=(224, 224))
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

# 3 Prédiction
pred = model_voiture.predict(img_array, verbose=0)
class_index = np.argmax(pred)
confidence = np.max(pred)

# Affichage de la prédiction
predicted_class = classes_voiture[class_index]
print(f"\nAnalyse de l'image : {os.path.basename(img_path)}")
print(f"Niveau 2 (Type de voiture) : {predicted_class} ({confidence*100:.2f}%)")

# 4 Affichage de l'image avec la prédiction
plt.figure(figsize=(8, 6))
plt.imshow(img)
plt.title(f"{predicted_class} - {confidence*100:.1f}%", fontsize=14, fontweight='bold')
plt.axis("off")
plt.tight_layout()
plt.show()
