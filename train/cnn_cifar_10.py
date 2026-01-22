# ==========================================================
# PROJET : CNN - Classification d’images avec CIFAR-10
#SELMANE Madjid
 


import tensorflow as tf
from tensorflow.keras import datasets, layers, models
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPool2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import numpy as np

# 1Chargement du dataset CIFAR-10

(x_train, y_train), (x_test, y_test) = datasets.cifar10.load_data()

print("Taille du dataset d'entraînement :", x_train.shape)
print("Taille du dataset de test :", x_test.shape)

# Normalisation
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Conversion des labels en one-hot encoding (car categorical_crossentropy)
y_train = tf.keras.utils.to_categorical(y_train, 10)
y_test = tf.keras.utils.to_categorical(y_test, 10)

# 
# 2 Modele CNN ameliore 
INPUT_SHAPE = (32, 32, 3)
KERNEL_SIZE = (3, 3)

model = Sequential()

# Bloc 1
model.add(Conv2D(32, KERNEL_SIZE, activation='relu', input_shape=INPUT_SHAPE, padding='same'))
model.add(BatchNormalization())
model.add(Conv2D(32, KERNEL_SIZE, activation='relu', padding='same'))
model.add(BatchNormalization())
model.add(MaxPool2D(pool_size=(2, 2)))
model.add(Dropout(0.25))

# Bloc 2
model.add(Conv2D(64, KERNEL_SIZE, activation='relu', padding='same'))
model.add(BatchNormalization())
model.add(Conv2D(64, KERNEL_SIZE, activation='relu', padding='same'))
model.add(BatchNormalization())
model.add(MaxPool2D(pool_size=(2, 2)))
model.add(Dropout(0.25))

# Bloc 3
model.add(Conv2D(128, KERNEL_SIZE, activation='relu', padding='same'))
model.add(BatchNormalization())
model.add(Conv2D(128, KERNEL_SIZE, activation='relu', padding='same'))
model.add(BatchNormalization())
model.add(MaxPool2D(pool_size=(2, 2)))
model.add(Dropout(0.25))

# Couches finales (Dense)
model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.25))
model.add(Dense(10, activation='softmax'))

# Resume du modele
model.summary()


# 3 Compilation

METRICS = [
    'accuracy',
    tf.keras.metrics.Precision(name='precision'),
    tf.keras.metrics.Recall(name='recall')
]

model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=METRICS
)


# 4 Callbacks

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1
)
early_stop = EarlyStopping(
    monitor='val_loss', patience=8, restore_best_weights=True
)


# 5 Data Augmentation

datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)
datagen.fit(x_train)

# 6 Entrainement

history = model.fit(
    datagen.flow(x_train, y_train, batch_size=64),
    validation_data=(x_test, y_test),
    epochs=40,
    callbacks=[reduce_lr, early_stop],
    verbose=1
)


# 7 Visualisation des resultats

plt.figure(figsize=(12,5))

# Précision
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Entrainement')
plt.plot(history.history['val_accuracy'], label='Validation')
plt.title("Evolution de la precision (CIFAR-10)")
plt.xlabel("Epoques")
plt.ylabel("Précision")
plt.legend()

# Perte
plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Entrainement')
plt.plot(history.history['val_loss'], label='Validation')
plt.title("Evolution de la perte (CIFAR-10)")
plt.xlabel("Epoques")
plt.ylabel("Perte (Loss)")
plt.legend()

plt.show()


# 8 Sauvegarde

model.save("../models/cnn_cifar10_trained_88.h5")
np.save("history_cifar10_88.npy", history.history)
print(" Modele sauvegarde sous 'cnn_cifar10_trained_88.h5'")
