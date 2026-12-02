## Proje Hakkında
Nesne Tabanlı Programlama (YMH 219) dersi kapsamında C# ve Windows Forms kullanılarak geliştirilmiş; etiketli görüntü veri setinden yerel model eğitimi gerçekleştiren ve seçilen tekli görüntüleri ya da klasör içeriklerini sınıflandırarak olasılık skorlarını raporlayan masaüstü uygulamasıdır.

## Kullanılan Teknolojiler ve NuGet Paketleri
- C# / .NET 8.0
- Windows Forms
- `Microsoft.ML`
- `Microsoft.ML.ImageAnalytics`
- `Microsoft.ML.Vision`
- `SciSharp.TensorFlow.Redist`
- Visual Studio 2022

## Veri Seti ve Eğitim Ortamı Bilgileri
- **Veri Seti:** Kaggle *Dogs vs. Cats* veri setinden seçilen etiketli alt küme (`cats`, `dogs` — 2 kategori, yatay aynalama veri artırma ile 2 kat eğitim örneği)
- **Öznitelik Çıkarımı ve Algoritma:** Merkez kırpma (`Center Crop`, %80) + $64 \times 64$ gri tonlama + 576 boyutlu HOG (Yönlü Gradyan Histogramları) şekil öznitelikleri ve L2 düzenlileştirmeli `LbfgsMaximumEntropy` çok sınıflı sınıflandırıcı
- **Eğitim Ortamı:** Yerel CPU (Windows 10/11, .NET 8.0)

## Kurulum ve Çalıştırma Adımları
1. Depoyu klonlayın:
   ```bash
   git clone https://github.com/GurkanBugdaycioglu/YMH219-ImageClassifier.git
2. YMH219-ImageClassifier.sln dosyasını Visual Studio ile açın.
3. NuGet paketlerinin geri yüklendiğinden emin olun ve projeyi F5 ile başlatın.
4. Uygulama dizinindeki Dataset/ klasörü altına kategori alt klasörlerini (Dataset\cats, Dataset\dogs) yerleştirip Modeli Eğit ve Kaydet butonuna basın.
5. Görüntü Seç ve Tahmin Et veya Klasörü Toplu Tahmin Et butonlarıyla test görsellerini sınıflandırın.

## Ekran Görüntüleri
| Uygulama Açıldığında | Tahminler |
| :---: | :---: |
| ![Uygulama Açıldığında](Screenshots/1.PNG) | ![Tahminler](Screenshots/2.PNG) |

## Geliştirici Bilgileri
- **Adı Soyadı:** Gürkan Buğdaycıoğlu
- **Öğrenci Numarası:** 200541048