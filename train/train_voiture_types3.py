# ==========================================================
# PROJET : CNN - Classification des types de voitures (Niveau 3)
# SELMANE Madjid
# ==========================================================

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
import matplotlib.pyplot as plt
import numpy as np
import os


# 1 Chargement du modele MobileNetV2 pre-entraine

print(" Chargement de MobileNetV2 (poids ImageNet, 224x224)...")

base_model = MobileNetV2(
    input_shape=(224, 224, 3),   #  taille d’origine MobileNetV2
    include_top=False,
    weights="imagenet"
)

# On gele toutes les couches d’abord
for layer in base_model.layers:
    layer.trainable = False


# 2 Tete de classification (5 classes)

x = layers.GlobalAveragePooling2D()(base_model.output)
x = layers.Dense(256, activation='relu')(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.5)(x)
x = layers.Dense(128, activation='relu')(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.4)(x)
x = layers.Dense(64, activation='relu')(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(5, activation='softmax')(x)

model = models.Model(inputs=base_model.input, outputs=outputs)
model.summary()


# 3 Preparation des données

train_dir = "car_body_types_5classes"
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
    class_mode='categorical',
    subset='training'
)

val_data = datagen.flow_from_directory(
    train_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation'
)

print("Classes détectées :", train_data.class_indices)


# 4 Compilation (phase 1)

optimizer = optimizers.Adam(learning_rate=5e-5)

model.compile(
    optimizer=optimizer,
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, verbose=1)
early_stop = EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)


# 5 Phase 1 : entrainement de la tete

print("\n Phase 1 : Entraînement de la tête dense (backbone gelé)...\n")
history1 = model.fit(
    train_data,
    validation_data=val_data,
    epochs=25,
    callbacks=[lr_scheduler, early_stop],
    verbose=1
)


# 6 Phase 2 : fine-tuning partiel du backbone

print("\n Phase 2 : Degel des 80 dernieres couches...\n")
for layer in base_model.layers[-80:]:
    layer.trainable = True

model.compile(
    optimizer=optimizers.Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history2 = model.fit(
    train_data,
    validation_data=val_data,
    epochs=20,
    callbacks=[lr_scheduler, early_stop],
    verbose=1
)


# 7 Fusion des historiques

history = {
    'accuracy': history1.history['accuracy'] + history2.history['accuracy'],
    'val_accuracy': history1.history['val_accuracy'] + history2.history['val_accuracy'],
    'loss': history1.history['loss'] + history2.history['loss'],
    'val_loss': history1.history['val_loss'] + history2.history['val_loss']
}


# 8 Visualisation
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(history['accuracy'], label='Train')
plt.plot(history['val_accuracy'], label='Validation')
plt.title("Precision (Types de voitures)")
plt.xlabel("Epoques")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1,2,2)
plt.plot(history['loss'], label='Train')
plt.plot(history['val_loss'], label='Validation')
plt.title("Perte (Types de voitures)")
plt.xlabel("Epoques")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.show()


# 9 Sauvegarde du modele

model.save("../models/cnn_voiture_types_mobilenet_224.keras")
np.save('history_voiture_types.npy', history)
print("\n Modle final sauvegarde sous 'cnn_voiture_types_mobilenet_224.keras'")
