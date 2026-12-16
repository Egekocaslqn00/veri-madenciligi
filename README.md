# Veri Madenciliği

Bu depo, Iris çiçeği veri seti üzerinde basit bir sınıflandırma çalışması içerir. Amaç; veriyi incelemek, eğitim/test kümelerine ayırmak, K-en Yakın Komşu (KNN) modeli kurmak ve sonuçları değerlendirmektir.

## Gereksinimler

- Python 3.9 veya üzeri
- `requirements.txt` içindeki paketler

## Kurulum ve çalıştırma

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Veri seti scikit-learn ile birlikte gelir; ayrıca bir dosya indirmeniz gerekmez.

## Proje akışı

1. Iris veri seti pandas tablosuna aktarılır ve temel bilgiler yazdırılır.
2. Veriler eğitim ve test kümelerine ayrılır.
3. Özellikler ölçeklenip KNN sınıflandırıcısı eğitilir.
4. Doğruluk, sınıflandırma raporu ve karmaşıklık matrisi ekrana yazdırılır.

## Dosyalar

- `main.py`: Veri hazırlama, model eğitimi ve değerlendirme kodu
- `requirements.txt`: Gerekli Python paketleri

Eğitim amaçlı sade bir örnektir; sonuçlar tek başına gerçek dünyada karar vermek için kullanılmamalıdır.
