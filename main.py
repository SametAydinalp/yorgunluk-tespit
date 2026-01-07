import cv2
import numpy as np
import tensorflow as tf
import keras
from keras import layers, models
import winsound
import os
import threading # DONMAYI ÖNLEYEN KRİTİK KÜTÜPHANE

# --- 1. MODEL KURULUMU (DEĞİŞMEDİ) ---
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
    return model

model = build_model()
weights_path = "models/drowsiness_weights.h5"
if os.path.exists(weights_path):
    model.load_weights(weights_path)
    print("Sistem Optimize Edildi: Donma Sorunu Giderildi.")
else:
    print("HATA: Ağırlık dosyası bulunamadı!")
    exit()

# --- 2. DONMAYI ÖNLEYEN ARKA PLAN ALARM SİSTEMİ ---
alarm_on = False
def play_alarm():
    global alarm_on
    alarm_on = True
    # Korkunç ve delici ses dizisi
    winsound.Beep(3000, 200)
    winsound.Beep(4000, 200)
    winsound.Beep(2500, 200)
    alarm_on = False

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

cap = cv2.VideoCapture(0)
sleepy_frames = 0 
last_prediction = 0.5 

while True:
    ret, frame = cap.read()
    if not ret: break
    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    faces = face_cascade.detectMultiScale(gray, 1.1, 7)
    current_status = "Uyanik"
    eyes_found = False
    prediction_score = 0.0
    
    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]
        
        # Göz yakalamayı daha agresif yaptık (minSize küçültüldü)
        eyes = eye_cascade.detectMultiScale(roi_gray, 1.05, 8, minSize=(30, 30))
        
        for (ex, ey, ew, eh) in eyes:
            eyes_found = True
            eye_img = roi_color[ey:ey+eh, ex:ex+ew]
            eye_img = cv2.resize(eye_img, (64, 64)) / 255.0
            eye_img = np.expand_dims(eye_img, axis=0)
            
            # Tahmin
            res = model.predict(eye_img, verbose=0)[0][0]
            prediction_score = res
            last_prediction = res
            
            # EŞİK DEĞERİ (0.4): Kapalı demeye çok daha meyilli yaptık
            if res > 0.40: 
                current_status = "Uykulu"
                color = (0, 0, 255)
            else:
                current_status = "Uyanik"
                color = (0, 255, 0)
                
            cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), color, 2)

    # HAFIZA MANTIĞI: Göz kaybolsa bile uykulu saymaya devam et
    if len(faces) > 0 and not eyes_found:
        if last_prediction > 0.40:
            current_status = "Uykulu"

    # ALARM TETİKLEME (DONMAYI ÖNLEYEN THREADING)
    if current_status == "Uykulu":
        sleepy_frames += 1
    else:
        sleepy_frames = 0

    if sleepy_frames > 6: # Çok hızlı tepki (yaklaşık 0.5 saniye)
        cv2.putText(frame, "!!! TEHLIKE !!!", (100, 200), 1, 4, (0, 0, 255), 6)
        # Eğer alarm zaten çalmıyorsa yeni bir ses kanalı aç
        if not alarm_on:
            threading.Thread(target=play_alarm, daemon=True).start()

    # PROFESYONEL BİLGİ PANELİ
    cv2.rectangle(frame, (0,0), (350, 85), (0,0,0), -1)
    cv2.putText(frame, f"DURUM: {current_status}", (10, 35), 1, 1.6, (255, 255, 255), 2)
    cv2.putText(frame, f"SKOR: {prediction_score:.2f} | SAYAC: {sleepy_frames}", (10, 70), 1, 1.1, (0, 255, 255), 1)
    
    cv2.imshow("Drowsiness Detection PRO v4.0", frame)
    
    if cv2.waitKey(1) == 27: break

cap.release()
cv2.destroyAllWindows()