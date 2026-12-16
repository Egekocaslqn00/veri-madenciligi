# Veri Madenciliği

## Proje nedir?

Bu proje, veri madenciliğinin temel adımlarını küçük ve çalıştırması kolay bir örnek üzerinden gösterir. Iris çiçeği veri setindeki ölçümler kullanılarak bir çiçeğin hangi türe ait olduğu tahmin edilir. Bu, etiketleri bilinen örneklerden öğrenip yeni örnekleri sınıflandıran bir makine öğrenmesi problemidir.

Iris veri setinde 150 çiçek gözlemi bulunur. Her gözlem için çanak yaprak (sepal) ve taç yaprak (petal) uzunluğu ile genişliği olmak üzere dört ölçüm vardır. Tahmin edilen türler `setosa`, `versicolor` ve `virginica`'dır. Veri seti scikit-learn ile birlikte geldiği için ayrıca dosya indirmeniz gerekmez.

## Bu çalışmada neler yapıldı?

- Veri seti yüklendi, pandas tablosuna aktarıldı ve örnek satırlar ile temel bilgiler ekrana yazdırıldı.
- Veriler, sınıfların oranı korunacak şekilde eğitim (%75) ve test (%25) kümelerine ayrıldı.
- Ölçüm değerleri StandardScaler ile ölçeklendirildi. Bu, uzaklık hesabına dayanan KNN yönteminde farklı ölçü birimlerinin etkisini azaltır.
- K-en Yakın Komşu (KNN) sınıflandırıcısı, 5 komşu kullanacak şekilde eğitildi. KNN, yeni bir örneği özellikleri en çok benzeyen eğitim örneklerinin sınıflarına göre tahmin eder.
- Model, eğitim sırasında görmediği test verisi üzerinde doğruluk, precision, recall, F1 skoru ve karmaşıklık matrisiyle değerlendirildi.
- Deneyin tekrar çalıştırıldığında aynı veri bölünmesini kullanması için sabit bir rastgelelik değeri belirlendi.

Bu ayarlarla örnek çalıştırmada test doğruluğu yaklaşık **%92,11** olmuştur. Bu değer yalnızca belirtilen veri bölünmesi ve model ayarları için geçerlidir; tek başına modelin her veri üzerinde aynı başarıyı göstereceği anlamına gelmez.

## Veri madenciliği adımları

1. **Veriyi anlama:** Örnekler ve özellikler incelenir.
2. **Veriyi hazırlama:** Özellikler ve hedef sınıf ayrılır; veri eğitim ve test kümelerine bölünür.
3. **Modelleme:** Ölçekleme ve KNN sınıflandırması bir işlem hattında uygulanır.
4. **Değerlendirme:** Tahminler gerçek sınıflarla karşılaştırılır ve metrikler raporlanır.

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

## Dosyalar

- `main.py`: Veri yükleme, hazırlama, model eğitimi ve değerlendirme kodu
- `requirements.txt`: Gerekli Python paketleri
- `.gitignore`: Sanal ortam ve geçici dosyaları Git dışında tutan kurallar

Bu depo eğitim amaçlı sade bir örnektir; çıktılar gerçek dünyada tek başına karar vermek için kullanılmamalıdır.
