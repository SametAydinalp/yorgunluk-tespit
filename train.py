import os
import numpy as np
import tensorflow as tf
import keras
from keras import layers, models

from tensorflow.keras.preprocessing.image import ImageDataGenerator # type: ignore
import matplotlib.pyplot as plt


if not hasattr(np, "object"): np.object = object


TRAIN_PATH = "data/train"
VAL_PATH = "data/val"
MODEL_PATH = "models/drowsiness_weights.weights.h5"
IMG_SIZE = (64, 64)
BATCH_SIZE = 32
EPOCHS = 5 

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    TRAIN_PATH, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='binary'
)

val_gen = val_datagen.flow_from_directory(
    VAL_PATH, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='binary'
)

def build_model():
    model = models.Sequential([
        layers.Input(shape=(64, 64, 3)),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.GlobalAveragePooling2D(),
        
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid') 
    ])
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

if __name__ == "__main__":
    if not os.path.exists("models"): os.makedirs("models")
    
    print("--- MANYAK EĞİTİM VE GRAFİK RAPORLAMA BAŞLIYOR ---")
    model = build_model()
    
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        steps_per_epoch=500,  
        validation_steps=100  
    )
    
    
    model.save_weights(MODEL_PATH)
    print(f"\nİşlem Tamam! Ağırlıklar 'mühürlendi': {MODEL_PATH}")


    print("\nGrafikler oluşturuluyor ve kaydediliyor...")
    
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(len(acc))

    plt.figure(figsize=(14, 6))

    
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Eğitim Başarısı (Train Acc)', marker='o', color='green')
    plt.plot(epochs_range, val_acc, label='Doğrulama Başarısı (Val Acc)', marker='x', color='blue')
    plt.title('Model Doğruluğu (Accuracy)')
    plt.xlabel('Epoch')
    plt.ylabel('Doğruluk Oranı')
    plt.legend(loc='lower right')
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Eğitim Kaybı (Train Loss)', marker='o', color='orange')
    plt.plot(epochs_range, val_loss, label='Doğrulama Kaybı (Val Loss)', marker='x', color='red')
    plt.title('Model Kaybı (Loss)')
    plt.xlabel('Epoch')
    plt.ylabel('Kayıp Değeri')
    plt.legend(loc='upper right')
    plt.grid(True)

    plt.tight_layout()
    plt.savefig("training_report.png") 
    print("Rapor görseli 'training_report.png' olarak kaydedildi!")
    plt.show()