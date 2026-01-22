# 🧠 Classification d'Images avec CNN
## Système Intelligent à Trois Niveaux
---

## 📌 Description

Ce projet implémente un **système intelligent de classification d'images** basé sur des **réseaux de neurones convolutifs (CNN)**. Le système fonctionne en **trois niveaux hiérarchiques** pour classifier progressivement les images avec une précision croissante :

1. **Niveau 1 : Classification générale** — Utilise le dataset **CIFAR-10** pour classifier les images parmi 10 catégories (avion, voiture, chat, etc.)
2. **Niveau 2 : Distinction binaire** — Différencie les **voitures** des **camions** pour affiner la classification
3. **Niveau 3 : Classification des types de voitures** — Identifie le type spécifique : **Berline, Camionnette, Citadine, SUV, Sportive**

**Projet réalisé dans le cadre du Master 1 Informatique – Image et Big Data (M1 IBD)**  
📚 Module : **Recherche en Big Data**

---

## 👤 Auteur

- **Nom** : SELMANE Madjid  
- **Niveau** : Master 1 IBD  
- **Année universitaire** : 2025–2026  

---

## 🎯 Objectifs du Projet

- Développer un système de classification hiérarchique performant
- Utiliser le **Transfer Learning** avec MobileNetV2
- Combiner plusieurs modèles CNN spécialisés
- Atteindre une précision élevée grâce à la spécialisation progressive

---

## 📁 Structure du Projet
```
.
├── train/                          # Scripts d'entraînement des modèles
│   ├── cnn_cifar_10.py            # Entraînement modèle CIFAR-10
│   ├── vehiculeclasifeir3.py      # Entraînement voiture vs camion
│   └── train_voiture_types3.py    # Entraînement types de voitures
│
├── models/                         # Modèles entraînés
│   ├── cnn_cifar10_trained_88.h5           # Modèle CIFAR-10 (88% précision)
│   ├── vehicle_classifier3.h5              # Modèle voiture/camion
│   └── cnn_voiture_types_mobilenet_224.keras  # Modèle types de voitures
│
├── test/                           # Scripts de test
│   ├── system_intelligent_3_niveaux.py  # Système complet 3 niveaux
│   ├── test_cifar10.py                  # Test modèle CIFAR-10
│   ├── test_vehicule_classifier.py      # Test voiture/camion
│   └── test_train_voiture.py            # Test types de voitures
│
├── images_test/                    # Images de test
│   └── img*.jpg                    # Exemples d'images
│
├── rapport/                        # Documentation
│   ├── CNN_rapport.pdf             # Rapport du projet
│   └── CNN_presentation.pdf        # Présentation
│
└── README.md                       # Ce fichier
```

---

## 🚀 Installation

### Prérequis

- Python 3.8+
- TensorFlow 2.x
- NumPy
- Matplotlib
- scikit-learn

### Installation des dépendances
```bash
pip install tensorflow numpy matplotlib scikit-learn seaborn
```

---

## ▶️ Utilisation

### 1️⃣ Tester le système intelligent complet

Naviguez vers le dossier `test/` et exécutez :
```bash
cd test/
python3 system_intelligent_3_niveaux.py
```

Le système analysera automatiquement une image en passant par les trois niveaux de classification.

### 2️⃣ Changer l'image de test

Dans le fichier `system_intelligent_3_niveaux.py`, modifiez la ligne :
```python
img_path = "../images_test/img31.jpg"
```

Remplacez par le chemin de votre image.

### 3️⃣ Tester les modèles individuellement

**Test CIFAR-10 :**
```bash
python3 test_cifar10.py
```

**Test Voiture vs Camion :**
```bash
python3 test_vehicule_classifier.py
```

**Test Types de Voitures :**
```bash
python3 test_train_voiture.py
```

---

## 📊 Résultats

### Modèle 1 : CIFAR-10
- **Précision** : ~88%
- **Architecture** : CNN custom avec 3 blocs de convolution
- **Dataset** : CIFAR-10 (60 000 images, 10 classes)

### Modèle 2 : Voiture vs Camion
- **Architecture** : MobileNetV2 + Transfer Learning
- **Entraînement** : 2 phases (tête + fine-tuning)

### Modèle 3 : Types de Voitures
- **Classes** : Berline, Camionnette, Citadine, SUV, Sportive
- **Architecture** : MobileNetV2 pré-entraîné
- **Dataset** : Stanford Cars (filtré)

---

## 📦 Datasets

⚠️ **Les datasets ne sont pas inclus dans ce dépôt en raison de leur taille.**

📥 **Accès aux datasets via Google Drive :**

🔗 [Télécharger les datasets](https://drive.google.com/drive/folders/1U7ujGOxa3BM7PMB18vFKO1tp4QuK9dKZ?usp=sharing)

**Datasets utilisés :**
- **CIFAR-10** : Classification générale (10 classes)
- **Custom Dataset** : Voitures et camions
- **Stanford Cars** : Types de voitures (5 classes sélectionnées)

**Note :** Ces datasets sont uniquement nécessaires pour **réentraîner** les modèles. Les modèles pré-entraînés sont déjà disponibles dans le dossier `models/`.

---

## 🛠️ Technologies Utilisées

- **TensorFlow / Keras** : Framework de deep learning
- **MobileNetV2** : Architecture de Transfer Learning
- **NumPy** : Calculs numériques
- **Matplotlib / Seaborn** : Visualisation
- **scikit-learn** : Métriques d'évaluation

---

## 📈 Architecture du Système
```
┌─────────────────────────────────────────────────┐
│  Image d'entrée                                 │
└─────────────────┬───────────────────────────────┘
                  │
        ┌─────────▼─────────┐
        │   NIVEAU 1        │
        │   CNN CIFAR-10    │
        │   (10 classes)    │
        └─────────┬─────────┘
                  │
          ┌───────▼────────┐
          │ Voiture/Camion?│
          └───────┬────────┘
                  │
          ┌───────▼─────────┐
          │   NIVEAU 2      │
          │ Voiture/Camion  │
          │   (Binaire)     │
          └───────┬─────────┘
                  │
          ┌───────▼────────┐
          │   Si Voiture   │
          └───────┬────────┘
                  │
          ┌───────▼─────────┐
          │   NIVEAU 3      │
          │  Type Voiture   │
          │   (5 classes)   │
          └─────────────────┘
```

---

## 📝 Rapport et Présentation

Les documents suivants sont disponibles dans le dossier `rapport/` :

- 📄 **CNN_rapport.pdf** : Rapport détaillé du projet
- 📊 **CNN_presentation.pdf** : Présentation du projet

---

## 🔍 Fonctionnement Technique

### Transfer Learning avec MobileNetV2

Le système utilise le **Transfer Learning** pour les niveaux 2 et 3 :

1. **Backbone pré-entraîné** : MobileNetV2 (ImageNet)
2. **Phase 1** : Entraînement de la tête seule (backbone gelé)
3. **Phase 2** : Fine-tuning des 50 dernières couches

### Avantages
- ✅ Précision élevée avec peu de données
- ✅ Temps d'entraînement réduit
- ✅ Bonne généralisation

---

## 📧 Contact

Pour toute question concernant ce projet :

- **Auteur** : SELMANE Madjid
- **Email** : madjidselmane003@gmail.com
- **LinkedIn** :https://www.linkedin.com/in/madjid-selmane-b4a14b352/


---

**⭐ Si ce projet vous a été utile, n'hésitez pas à le star sur GitHub !**
