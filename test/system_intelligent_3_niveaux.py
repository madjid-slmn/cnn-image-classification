# ==========================================================
# PROJET : Système intelligent à trois niveaux
# ÉTUDIANT : SELMANE Madjid
# ==========================================================

import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import os
import matplotlib.pyplot as plt

# 1. Chargement des modeles
# ==========================
print("Chargement des modèles...")

# Niveau 1 : modele géneral CIFAR-10
model_cifar = tf.keras.models.load_model("../models/cnn_cifar10_trained_88.h5")

# Niveau 2 : modele binaire (voiture vs camion)
model_binaire = tf.keras.models.load_model("../models/vehicle_classifier3.h5")

# Niveau 3 : modele specialisé (types de voitures)
model_voiture = tf.keras.models.load_model("../models/cnn_voiture_types_mobilenet_224.keras")

# Classes du modele CIFAR-10
classes_cifar10 = [
    "avion", "auto", "oiseau", "chat", "cerf",
    "chien", "grenouille", "cheval", "bateau", "camion"
]

# Classes du modèle spécialisé voiture
classes_voiture = ["Berline", "Camionnette", "Citadine", "SUV", "Sportive"]

print("Modèles chargés avec succès !\n")


# 2. Fonction de prediction niveau 1 (CIFAR-10)
def predict_cifar10(img_path):
    img = image.load_img(img_path, target_size=(32, 32))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    pred = model_cifar.predict(img_array, verbose=0)
    class_index = np.argmax(pred)
    confidence = np.max(pred)

    return classes_cifar10[class_index], confidence


# 3. Fonction de prediction niveau 2 (Voiture vs Camion)
def predict_binaire(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    pred = model_binaire.predict(img_array, verbose=0)
    predicted_value = pred[0][0]

    # Classification binaire (0 = camion, 1 = voiture)
    if predicted_value < 0.5:
        return "camion", (1 - predicted_value) * 100
    else:
        return "voiture", predicted_value * 100


# 4. Fonction de prediction niveau 3 (Type de voiture)
def predict_voiture_type(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    pred = model_voiture.predict(img_array, verbose=0)
    class_index = np.argmax(pred)
    confidence = np.max(pred)

    return classes_voiture[class_index], confidence


# 5. Fonction principale du system
def system_intelligent(img_path):
    print(f"\n Analyse de l'image : {os.path.basename(img_path)}")
    print("="*60)

    # etape 1 : Prediction générale CIFAR-10
    classe1, conf1 = predict_cifar10(img_path)
    print(f" Niveau 1 (CIFAR-10) : {classe1} ({conf1*100:.2f}%)")

    # etape 2 : Verification binaire si auto ou camion détecté
    if classe1 == "auto" or classe1 == "camion":
        classe_binaire, conf_binaire = predict_binaire(img_path)
        print(f" Niveau 2 (Binaire)  : {classe_binaire} ({conf_binaire:.2f}%)")

        # etape 3 : Si c'est une voiture, predire le type
        if classe_binaire == "voiture":
            classe_type, conf_type = predict_voiture_type(img_path)
            print(f" Niveau 3 (Type)     : {classe_type} ({conf_type*100:.2f}%)")
            print("==========================================================================")
            print(f" RESULTAT FINAL : {classe_type} (Voiture)")
            return classe1, conf1, classe_binaire, conf_binaire, classe_type, conf_type
        else:
            # C'est un camion
            print("===================================================================================")
            print(f"RESULTAT FINAL : Camion")
            return classe1, conf1, classe_binaire, conf_binaire, None, None
    else:
        # Ce n'est ni une auto ni un camion
        print(f"  Pas de vehicule detecté  Prédiction finale : {classe1}")
        print("="*60)
        return classe1, conf1, None, None, None, None


# 6. Test  sur une image donnee
if __name__ == "__main__":
    print("Système intelligent à trois niveaux prêt !\n")

    # chemin vers l'image
    img_path = "../images_test/img14.jpg"

    # Exécution de la fonction principale pour obtenir les résultats
    classe1, conf1, classe_binaire, conf_binaire, classe_type, conf_type = system_intelligent(img_path)

    # Affichage de l'image après la prédiction
    img = image.load_img(img_path)
    plt.figure(figsize=(8, 6))
    
    # Vérifier si la classe_type ou conf_type existe avant d'afficher
    if classe_type and conf_type:  # Si le type de voiture est défini
        title = f"{classe_type}"
    elif classe_binaire and conf_binaire:  # Si le résultat est "voiture" ou "camion"
        title = f"{classe_binaire}"
    else:  # Si aucun véhicule n'est détecté
        title = f"{classe1}"
    plt.imshow(img)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.axis("off")
    plt.tight_layout()
    plt.show()
