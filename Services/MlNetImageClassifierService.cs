using System;
using System.Collections.Generic;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using Microsoft.ML;
using Microsoft.ML.Data;
using YMH219_ImageClassifier.Models;

namespace YMH219_ImageClassifier.Services;

public class MlNetImageClassifierService : IImageClassifierService
{
    private static readonly string[] SupportedExtensions = { ".jpg", ".jpeg", ".png", ".bmp" };

    private readonly MLContext _mlContext;
    private readonly object _predictLock = new();
    private ITransformer? _trainedModel;
    private PredictionEngine<ImageInputData, ImagePredictionOutput>? _predictionEngine;
    private string[] _classLabels = Array.Empty<string>();

    public string ModelFilePath { get; }
    public string DefaultDatasetDirectory { get; }
    public bool IsModelLoaded => _predictionEngine != null;
    public IReadOnlyList<string> Categories => _classLabels;

    public MlNetImageClassifierService()
    {
        _mlContext = new MLContext(seed: 42);

        string baseDir = AppDomain.CurrentDomain.BaseDirectory;
        string modelDir = Path.Combine(baseDir, "Model");
        Directory.CreateDirectory(modelDir);

        ModelFilePath = Path.Combine(modelDir, "image_classifier_model.zip");
        DefaultDatasetDirectory = Path.Combine(baseDir, "Dataset");
        Directory.CreateDirectory(DefaultDatasetDirectory);
    }

    public bool TryLoadExistingModel()
    {
        if (!File.Exists(ModelFilePath))
            return false;

        try
        {
            lock (_predictLock)
            {
                _predictionEngine?.Dispose();
                _predictionEngine = null;

                _trainedModel = _mlContext.Model.Load(ModelFilePath, out DataViewSchema _);
                _predictionEngine = _mlContext.Model.CreatePredictionEngine<ImageInputData, ImagePredictionOutput>(_trainedModel);
                _classLabels = ExtractClassLabels(_predictionEngine.OutputSchema);
            }

            return true;
        }
        catch
        {
            lock (_predictLock)
            {
                _predictionEngine?.Dispose();
                _predictionEngine = null;
                _trainedModel = null;
                _classLabels = Array.Empty<string>();
            }
            return false;
        }
    }

    public Task TrainAndSaveModelAsync(string datasetDirectory, Action<string>? onProgress = null)
    {
        return Task.Run(() =>
        {
            if (string.IsNullOrWhiteSpace(datasetDirectory) || !Directory.Exists(datasetDirectory))
                throw new DirectoryNotFoundException($"Veri seti klasörü bulunamadı:\n{datasetDirectory}");

            var fileEntries = LoadDatasetEntries(datasetDirectory, out int categoryCount);

            if (categoryCount < 2)
                throw new InvalidOperationException(
                    "Model eğitimi için veri seti klasöründe en az 2 farklı kategori alt klasörü bulunmalıdır.");

            if (fileEntries.Count < 4)
                throw new InvalidOperationException(
                    "Sağlıklı bir eğitim için toplamda en az 4 etiketli görüntü ekleyin.");

            onProgress?.Invoke($"HOG kenar/şekil öznitelikleri çıkarılıyor ({fileEntries.Count} görsel x 2 yön)...");

            var trainingSamples = new List<ImageInputData>(fileEntries.Count * 2);
            foreach (var (path, label) in fileEntries)
            {
                using var bmp = LoadCenterCropped64(path);
                trainingSamples.Add(new ImageInputData
                {
                    ImagePath = path,
                    Label = label,
                    Features = ExtractHogFeatures(bmp)
                });

                // Yatay aynalama ile veri artırma
                bmp.RotateFlip(RotateFlipType.RotateNoneFlipX);
                trainingSamples.Add(new ImageInputData
                {
                    ImagePath = path,
                    Label = label,
                    Features = ExtractHogFeatures(bmp)
                });
            }

            onProgress?.Invoke($"ML.NET modeli eğitiliyor ({trainingSamples.Count} örnek, {categoryCount} kategori)...");

            IDataView rawData = _mlContext.Data.LoadFromEnumerable(trainingSamples);
            IDataView shuffledData = _mlContext.Data.ShuffleRows(rawData, seed: 42);

            var pipeline = _mlContext.Transforms.Conversion
                .MapValueToKey(outputColumnName: "LabelKey", inputColumnName: nameof(ImageInputData.Label))
                .Append(_mlContext.MulticlassClassification.Trainers.LbfgsMaximumEntropy(
                    labelColumnName: "LabelKey",
                    featureColumnName: nameof(ImageInputData.Features),
                    l2Regularization: 0.5f,
                    l1Regularization: 0.05f))
                .Append(_mlContext.Transforms.Conversion.MapKeyToValue(
                    outputColumnName: "PredictedLabel",
                    inputColumnName: "PredictedLabel"));

            ITransformer model = pipeline.Fit(shuffledData);
            _mlContext.Model.Save(model, shuffledData.Schema, ModelFilePath);

            lock (_predictLock)
            {
                _predictionEngine?.Dispose();
                _trainedModel = model;
                _predictionEngine = _mlContext.Model.CreatePredictionEngine<ImageInputData, ImagePredictionOutput>(_trainedModel);
                _classLabels = ExtractClassLabels(_predictionEngine.OutputSchema);
            }

            onProgress?.Invoke($"Eğitim tamamlandı! {categoryCount} kategori, {trainingSamples.Count} HOG örneğiyle model hazır.");
        });
    }

    public ClassificationResult ClassifyImage(string imagePath)
    {
        if (string.IsNullOrWhiteSpace(imagePath) || !File.Exists(imagePath))
            throw new FileNotFoundException("Sınıflandırılacak görüntü dosyası bulunamadı.", imagePath);

        string ext = Path.GetExtension(imagePath).ToLowerInvariant();
        if (!SupportedExtensions.Contains(ext))
            throw new NotSupportedException($"Desteklenmeyen dosya uzantısı: {ext}");

        lock (_predictLock)
        {
            if (_predictionEngine == null)
                throw new InvalidOperationException("Henüz eğitilmiş veya yüklenmiş bir ML.NET modeli bulunmuyor.");

            string fullPath = Path.GetFullPath(imagePath);
            using var bmp = LoadCenterCropped64(fullPath);

            var input = new ImageInputData
            {
                ImagePath = fullPath,
                Features = ExtractHogFeatures(bmp)
            };

            ImagePredictionOutput prediction = _predictionEngine.Predict(input);

            var allScores = new List<ClassScoreItem>();
            float[] scores = prediction.Score ?? Array.Empty<float>();

            for (int i = 0; i < scores.Length; i++)
            {
                string label = i < _classLabels.Length ? _classLabels[i] : $"Sınıf_{i + 1}";
                double percent = Math.Clamp(scores[i] * 100.0, 0.0, 100.0);
                allScores.Add(new ClassScoreItem(label, percent));
            }

            double topConfidence = allScores.Count > 0 ? allScores.Max(s => s.ConfidencePercent) : 0.0;

            return new ClassificationResult(
                imagePath: imagePath,
                predictedCategory: prediction.PredictedLabel,
                topConfidencePercent: topConfidence,
                allScores: allScores);
        }
    }

    public List<ClassificationResult> ClassifyFolder(string folderPath)
    {
        if (string.IsNullOrWhiteSpace(folderPath) || !Directory.Exists(folderPath))
            throw new DirectoryNotFoundException($"Analiz edilecek klasör bulunamadı:\n{folderPath}");

        var imageFiles = Directory.GetFiles(folderPath)
            .Where(f => SupportedExtensions.Contains(Path.GetExtension(f).ToLowerInvariant()))
            .OrderBy(f => f, StringComparer.OrdinalIgnoreCase)
            .ToList();

        if (imageFiles.Count == 0)
            throw new InvalidOperationException("Seçilen klasörde desteklenen bir görüntü dosyası (.jpg, .png, .bmp) bulunamadı.");

        var results = new List<ClassificationResult>(imageFiles.Count);
        foreach (string file in imageFiles)
        {
            results.Add(ClassifyImage(file));
        }

        return results;
    }

    /// <summary>
    /// Arka plan gürültüsünü azaltmak için merkezdeki %80'lik alanı kırpar ve 64x64 boyutuna getirir.
    /// </summary>
    private static Bitmap LoadCenterCropped64(string imagePath)
    {
        using var fs = new FileStream(imagePath, FileMode.Open, FileAccess.Read);
        using var src = new Bitmap(fs);

        int cropSize = (int)(Math.Min(src.Width, src.Height) * 0.8);
        cropSize = Math.Max(cropSize, 16);
        int cropX = (src.Width - cropSize) / 2;
        int cropY = (src.Height - cropSize) / 2;

        var dest = new Bitmap(64, 64);
        using (var g = Graphics.FromImage(dest))
        {
            g.InterpolationMode = System.Drawing.Drawing2D.InterpolationMode.HighQualityBicubic;
            g.DrawImage(src, new Rectangle(0, 0, 64, 64), new Rectangle(cropX, cropY, cropSize, cropSize), GraphicsUnit.Pixel);
        }
        return dest;
    }

    /// <summary>
    /// 64x64 görüntüden 8x8 hücreler ve 9 yönelim kutusu ile 576 boyutlu L2-normalize HOG vektörü üretir.
    /// </summary>
    private static float[] ExtractHogFeatures(Bitmap bmp)
    {
        const int size = 64;
        const int cellSize = 8;
        const int bins = 9;
        int grid = size / cellSize; // 8x8 hücre

        float[,] gray = new float[size, size];
        for (int y = 0; y < size; y++)
        {
            for (int x = 0; x < size; x++)
            {
                Color c = bmp.GetPixel(x, y);
                gray[y, x] = (0.299f * c.R + 0.587f * c.G + 0.114f * c.B) / 255f;
            }
        }

        float[] features = new float[grid * grid * bins]; // 8 * 8 * 9 = 576

        for (int cy = 0; cy < grid; cy++)
        {
            for (int cx = 0; cx < grid; cx++)
            {
                int offset = (cy * grid + cx) * bins;
                float normSq = 1e-6f;

                for (int dy = 0; dy < cellSize; dy++)
                {
                    int y = cy * cellSize + dy;
                    int yPrev = Math.Max(0, y - 1);
                    int yNext = Math.Min(size - 1, y + 1);

                    for (int dx = 0; dx < cellSize; dx++)
                    {
                        int x = cx * cellSize + dx;
                        int xPrev = Math.Max(0, x - 1);
                        int xNext = Math.Min(size - 1, x + 1);

                        float gx = gray[y, xNext] - gray[y, xPrev];
                        float gy = gray[yNext, x] - gray[yPrev, x];

                        float mag = MathF.Sqrt(gx * gx + gy * gy);
                        float angle = MathF.Atan2(gy, gx) * (180f / MathF.PI);
                        if (angle < 0) angle += 180f;

                        int bin = Math.Min(bins - 1, (int)(angle / (180f / bins)));
                        features[offset + bin] += mag;
                    }
                }

                // Hücre içi L2 normalizasyonu (ışık değişimlerine dayanıklılık için)
                for (int b = 0; b < bins; b++)
                    normSq += features[offset + b] * features[offset + b];

                float invNorm = 1f / MathF.Sqrt(normSq);
                for (int b = 0; b < bins; b++)
                    features[offset + b] *= invNorm;
            }
        }

        return features;
    }

    private static List<(string Path, string Label)> LoadDatasetEntries(string datasetDirectory, out int categoryCount)
    {
        var entries = new List<(string, string)>();
        var categoryDirs = Directory.GetDirectories(datasetDirectory)
            .OrderBy(d => d, StringComparer.OrdinalIgnoreCase)
            .ToArray();

        int validCategories = 0;
        foreach (string dir in categoryDirs)
        {
            string label = Path.GetFileName(dir);
            var files = Directory.GetFiles(dir)
                .Where(f => SupportedExtensions.Contains(Path.GetExtension(f).ToLowerInvariant()))
                .ToArray();

            if (files.Length == 0) continue;

            validCategories++;
            foreach (string file in files)
            {
                entries.Add((Path.GetFullPath(file), label));
            }
        }

        categoryCount = validCategories;
        return entries;
    }

    private static string[] ExtractClassLabels(DataViewSchema schema)
    {
        var scoreColumn = schema.GetColumnOrNull("Score");
        if (scoreColumn == null) return Array.Empty<string>();

        var slotNames = new VBuffer<ReadOnlyMemory<char>>();
        scoreColumn.Value.GetSlotNames(ref slotNames);

        return slotNames.DenseValues()
            .Select(v => v.ToString())
            .ToArray();
    }

    public void Dispose()
    {
        lock (_predictLock)
        {
            _predictionEngine?.Dispose();
            _predictionEngine = null;
        }
    }
}