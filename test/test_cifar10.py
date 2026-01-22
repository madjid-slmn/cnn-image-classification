# 
# PROJET : Test du modele CNN entraine sur CIFAR-10
#SELMANE Madjid

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd


# 1 Chargement du modèle

model_path = "../models/cnn_cifar10_trained_88.h5"
if not os.path.exists(model_path):
    print(" Modele introuvable ! Lance d’abord le script d’entrainement.")
    exit()

model = load_model(model_path)
print(" Modele chargé avec succès !")

# 
# 2 Chargement du dataset CIFAR-10 (test)

from tensorflow.keras import datasets

(_, _), (x_test, y_test) = datasets.cifar10.load_data()

# Normalisation
x_test = x_test.astype("float32") / 255.0

# One-hot encoding (pour correspondre au modèle)
y_test = tf.keras.utils.to_categorical(y_test, 10)

# Noms des classes
class_names = [
    'avion', 'automobile', 'oiseau', 'chat', 'cerf',
    'chien', 'grenouille', 'cheval', 'bateau', 'camion'
]


# 3 Evaluation globale du modèle
results = model.evaluate(x_test, y_test, verbose=0)
loss, acc = results

print(f"\n Résultats globaux du modèle :")
print(f"   - Accuracy   : {acc*100:.2f}%")
print(f"   - Loss       : {loss:.4f}")



# 4 Rapport de classification + matrice de confusion

y_pred = model.predict(x_test, verbose=0)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = np.argmax(y_test, axis=1)

# Rapport detaillé
report = classification_report(y_true, y_pred_classes, target_names=class_names, output_dict=True)
report_df = pd.DataFrame(report).transpose()

print("\n=== Rapport de classification CIFAR-10 ===")
print(report_df[['precision', 'recall', 'f1-score']])

# Matrice de confusion
cm = confusion_matrix(y_true, y_pred_classes)
plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Prédictions')
plt.ylabel('Vérités')
plt.title(' Matrice de confusion CIFAR-10')
plt.show()

# Graphique : precision par classe
plt.figure(figsize=(10,5))
plt.bar(class_names, report_df['precision'][:-3])
plt.xticks(rotation=45)
plt.title("Precision par classe (CIFAR-10)")
plt.ylabel("Precision")
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()


# 5 Test sur une image reelle

img_path = "../images_test/img32.jpg"  
if not os.path.exists(img_path):
    print(f" Image '{img_path}' introuvable !")
else:
    img = image.load_img(img_path, target_size=(32, 32))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    pred = model.predict(img_array)
    predicted_class = np.argmax(pred[0])
    confidence = np.max(pred[0]) * 100

    print("\ Prédiction du modele :")
    print(f"Classe prédite : {class_names[predicted_class]} ({confidence:.2f}% de confiance)")

    plt.imshow(image.load_img(img_path))
    plt.title(f"{class_names[predicted_class]} ({confidence:.1f}%)")
    plt.axis("off")
    plt.show()
