# ==========================================================
# PROJET : CNN - Classification Voiture vs Camion
# SELMANE Madjid
# ==========================================================

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
import matplotlib.pyplot as plt
import numpy as np

# 1. Chargement du modele MobileNetV2 pré-entrainé
print(" Chargement de MobileNetV2 (poids ImageNet, 224x224)...")

base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

# Geler toutes les couches
for layer in base_model.layers:
    layer.trainable = False

# 2. Tete de classification (binaire: voiture vs camion)
x = layers.GlobalAveragePooling2D()(base_model.output)
x = layers.Dense(128, activation='relu')(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.5)(x)
outputs = layers.Dense(1, activation='sigmoid')(x)  # Sortie binaire

model = models.Model(inputs=base_model.input, outputs=outputs)
model.summary()

# 3. Preparation des données
train_dir = "data"
img_size = (224, 224)
batch_size = 32

datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=30,
    zoom_range=0.4,
    width_shift_range=0.25,
    height_shift_range=0.25,
    brightness_range=[0.6, 1.4],
    horizontal_flip=True,
    shear_range=0.2
)

train_data = datagen.flow_from_directory(
    train_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='binary',  # Classification binaire
    subset='training'
)

val_data = datagen.flow_from_directory(
    train_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='binary',
    subset='validation'
)

print("Classes detectées :", train_data.class_indices)

# 4. Compilation (phase 1)
optimizer = optimizers.Adam(learning_rate=1e-4)

model.compile(
    optimizer=optimizer,
    loss='binary_crossentropy',  # Loss binaire
    metrics=['accuracy']
)

lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1)
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

# 5. Phase 1 : entrainement de la tête
print("\nPhase 1 : Entrainement de la tête dense (backbone gelé)...\n")
history1 = model.fit(
    train_data,
    validation_data=val_data,
    epochs=20,
    callbacks=[lr_scheduler, early_stop],
    verbose=1
)

# 6. Phase 2 : fine-tuning partiel du backbone
print("\n Phase 2 : Degel des 50 dernières couches...\n")
for layer in base_model.layers[-50:]:
    layer.trainable = True

model.compile(
    optimizer=optimizers.Adam(learning_rate=1e-5),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history2 = model.fit(
    train_data,
    validation_data=val_data,
    epochs=15,
    callbacks=[lr_scheduler, early_stop],
    verbose=1
)

# 7. Fusion des historiques
history = {
    'accuracy': history1.history['accuracy'] + history2.history['accuracy'],
    'val_accuracy': history1.history['val_accuracy'] + history2.history['val_accuracy'],
    'loss': history1.history['loss'] + history2.history['loss'],
    'val_loss': history1.history['val_loss'] + history2.history['val_loss']
}

# 8. Visualisation
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history['accuracy'], label='Train')
plt.plot(history['val_accuracy'], label='Validation')
plt.title("Precision (Voiture vs Camion)")
plt.xlabel("Epoques")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history['loss'], label='Train')
plt.plot(history['val_loss'], label='Validation')
plt.title("Perte (Voiture vs Camion)")
plt.xlabel("Epoques")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.show()

# 9. Sauvegarde du modèle
model.save("../models/vehicle_classifier3.h5")  
print("\n Modèle final sauvegardé sous 'vehicle_classifier.h5'")
