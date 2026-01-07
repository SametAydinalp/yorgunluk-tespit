# 🚗 Sürücü Yorgunluk Tespit Sistemi 

Bu proje, derin öğrenme ve bilgisayarlı görü tekniklerini kullanarak gerçek zamanlı bir yorgunluk tespit sistemi sunmaktadır. Sistem, sürücünün göz durumunu (açık/kapalı) analiz ederek, olası bir uyku durumunda kullanıcıyı yüksek sesli bir siren ile uyarmak üzere tasarlanmıştır.

---

## 📊 1. Veri Seti Açıklaması (Dataset)
Proje eğitiminde Kaggle üzerinde paylaşılan **MRL Eye Dataset** kullanılmıştır. 
* **Toplam Veri:** Eğitim ve test aşamalarında yaklaşık 68.000 görüntü işlenmiştir.
* **Eğitim Seti (Train):** 50.937 görüntü.
* **Doğrulama Seti (Validation):** 16.980 görüntü.
* **Sınıflandırma:** Veriler `awake` (Açık - 0) ve `sleepy` (Kapalı - 1) olarak iki sınıfa ayrılmıştır.
* **Önişleme:** Görüntüler $64 \times 64$ çözünürlüğe getirilmiş ve normalizasyon işlemi uygulanmıştır.

---

## 🧠 2. Model Mimarisi (Architecture)
Model, görüntüden öznitelik çıkarımı yapmak için optimize edilmiş bir **Evrişimli Sinir Ağı (CNN)** mimarisine sahiptir. 

| Katman | Detay | Fonksiyon |
| :--- | :--- | :--- |
| **Input Layer** | $64 \times 64 \times 3$ | RGB görüntü girişi. |
| **Conv2D + BatchNormalization** | 32, 64, 128 Filtre | Kenar tespiti ve eğitim kararlılığı. |
| **MaxPooling2D** | $2 \times 2$ | Boyut küçültme ve öznitelik belirginleştirme. |
| **GlobalAveragePooling2D** | - | Overfitting (aşırı öğrenme) riskini azaltma. |
| **Dense + Dropout (0.5)** | 64 Ünite | Sınıflandırma kararı ve nöron seyreltme. |
| **Output (Sigmoid)** | 1 Ünite | Olasılık tabanlı ikili sınıflandırma. |



---

## 📈 3. Eğitim Sonuçları ve Başarı Metrikleri
Model, Kaggle veri seti üzerinde yüksek kararlılıkla eğitilmiştir. 

* **Final Accuracy (Doğruluk):** **%92.37**.
* **Final Loss (Kayıp):** **0.1971**.
* **Eğitim Süreci:** Toplam 5 Epoch üzerinden gerçekleştirilen eğitimde, her epoch yaklaşık 500 adımda tamamlanmıştır.

### Başarı Grafikleri
Aşağıdaki grafikte eğitim sürecindeki $Accuracy$ ve $Loss$ değişimleri görülmektedir:
![Eğitim Raporu](training_report.png) 
*(Not: Bu grafik `train.py` çıktısı olarak otomatik üretilmiştir)*.

---

## ⚙️ 4. Teknik Özellikler ve Optimizasyonlar
Sistemin profesyonel bir seviyeye ulaşması için aşağıdaki teknik iyileştirmeler uygulanmıştır:

* **Multi-Threading Alarm:** Ses çalma işlemi (winsound), ana görüntü akışını dondurmaması için `threading` kütüphanesi ile arka planda çalıştırılır.
* **Agresif Panik Sireni:** Kullanıcıyı uyandırmak için 400Hz ve 3500Hz arasında hızla değişen yüksek frekanslı bir siren algoritması geliştirilmiştir.
* **Mantıksal Hafıza:** Gözün anlık olarak tespitten kaçtığı (flickering) durumlarda sistem son tahmini hatırlayarak alarmın kesilmesini önler.
* **Dinamik Eşik Değeri:** Karar verme eşiği $0.45$ olarak belirlenerek "güvenlik öncelikli" bir yapı kurulmuştur.

---

## 🛠️ 5. Kurulum ve Kullanım (Installation)

1. Gerekli kütüphaneleri yükleyin:
   pip install -r requirements.txt
   python train.py
   python main.py