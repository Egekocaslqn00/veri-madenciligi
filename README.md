# Veri Madenciliği: Günlük Satış Tahmini

## Proje nedir?

Bu proje, geçmiş satışlardan yararlanarak **günlük satış miktarını tahmin etmeyi** gösteren bir zaman serisi veri madenciliği örneğidir. Üç yıllık, tekrar üretilebilir **sentetik** perakende verisi oluşturur; takvim, kampanya ve fiyat bilgilerini geçmiş satış ölçümleriyle birleştirerek tahmin modellerini karşılaştırır.

Veriler simülasyonla üretildiği için herhangi bir mağazanın gerçek satış kayıtlarını temsil etmez. Veri dosyasını önceden indirmeniz gerekmez.

## Neler yapılıyor?

1. Günlük satışlar; hafta içi/sonu, yıllık mevsimsellik, kampanya, fiyat endeksi, büyüme eğilimi ve rastgele dalgalanma etkileriyle simüle edilir.
2. Tarih alanından haftanın günü, ay ve mevsimsel döngüyü temsil eden sinüs/kosinüs özellikleri çıkarılır.
3. Geçmiş satışlardan 1, 7, 14 ve 28 günlük gecikmeler ile önceki 7 ve 28 günün hareketli ortalamaları hesaplanır. Gelecek verinin sızmaması için bu özellikler yalnızca geçmiş gözlemlerden oluşturulur.
4. Veriler karıştırılmadan zaman sırasına göre eğitim (%80) ve test (%20) dönemlerine ayrılır.
5. Random Forest ve HistGradientBoosting modelleri, `TimeSeriesSplit` ile 5 parçalı zaman sıralı çapraz doğrulamada denenir. `GridSearchCV` her model için hiperparametreleri MAE'ye göre seçer.
6. En iyi makine öğrenmesi modeli, basit “önceki gün” ve “geçen haftanın aynı günü” tahminleriyle, ayrılmış test döneminde karşılaştırılır.
7. MAE, RMSE ve MAPE hata ölçüleri raporlanır; sentetik veri, model karşılaştırması ve test tahminleri CSV olarak kaydedilir.

## Kullanılan veri madenciliği algoritmaları

- **Random Forest Regresyonu (ana algoritma):** Farklı örnekler ve özellik alt kümeleriyle çok sayıda karar ağacı kurar; ağaçların tahminlerini birleştirerek sayısal satış miktarını tahmin eder. Bu çalışmadaki son testte çapraz doğrulamayla seçilen model Random Forest oldu.
- **HistGradientBoosting Regresyonu (karşılaştırma algoritması):** Karar ağaçlarını ardışık olarak kurar; her yeni ağaç önceki adımların tahmin hatalarını azaltmaya çalışır.
- **Naif ve mevsimsel naif yöntemler (baz çizgiler):** Sırasıyla bir önceki günün satışını ve geçen haftanın aynı günündeki satışı tahmin olarak kullanır. Makine öğrenmesi modellerinin basit kurallara kıyasla fayda sağlayıp sağlamadığını kontrol etmek için kullanılır.

Makine öğrenmesi algoritmalarının hiperparametreleri `GridSearchCV` ile aranır. Eğitim verisinde beş parçalı `TimeSeriesSplit` kullanılır; böylece doğrulama sırasında geçmişten geleceğe doğru ilerlenir ve zaman sırası korunur. Seçim ölçütü ortalama mutlak hata (MAE)'dir.

### Tahmin varsayımı

Bu örnek **bir gün sonrası için kayan tahmin** yaklaşımını kullanır: her gün tahmin yapılırken önceki günlerin gerçekleşmiş satışlarının bilindiği varsayılır. Kampanya ve fiyat bilgileri de tahmin anında biliniyor kabul edilir. Bir ay gibi uzun gelecek dönemleri, ara günlerin gerçek satışları olmadan tahmin etmek farklı bir problem olur.

## Kurulum ve çalıştırma

- Python 3.9 veya üzeri gerekir.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Çalıştırma sonunda terminalde modellerin hata karşılaştırması gösterilir ve aşağıdaki dosyalar `outputs/` klasöründe oluşur:

- `synthetic_daily_sales.csv`: Üretilen örnek günlük satış verisi
- `model_comparison.csv`: Test dönemindeki modeller ve hata ölçüleri
- `test_predictions.csv`: Gerçek test satışları, seçilen modelin tahmini ve iki basit kıyas tahmini

## Hata ölçüleri

- **MAE:** Tahminlerin gerçek değerlerden ortalama mutlak farkı; satış birimi cinsindendir.
- **RMSE:** Büyük tahmin hatalarını daha fazla cezalandıran hata ölçüsü.
- **MAPE:** Hatanın gerçek satışa göre yüzde cinsinden ortalaması.

Bu değerlerde daha düşük sonuç daha iyidir. Proje eğitim amaçlıdır; sentetik verideki performans gerçek bir satış tahmini başarısı olarak yorumlanmamalıdır.

## Dosyalar

- `main.py`: Veri üretimi, özellik çıkarımı, model araması ve tahmin değerlendirmesi
- `requirements.txt`: Gerekli Python paketleri
- `.gitignore`: Sanal ortamı ve otomatik üretilen çıktıları Git dışında tutan kurallar
