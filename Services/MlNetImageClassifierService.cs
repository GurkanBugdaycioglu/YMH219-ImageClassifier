using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Vision;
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

            var samples = LoadDatasetFromDirectory(datasetDirectory, out int categoryCount);

            if (categoryCount < 2)
                throw new InvalidOperationException(
                    "Model eğitimi için veri seti klasöründe en az 2 farklı kategori alt klasörü bulunmalıdır.\n" +
                    "Örnek yapı:\nDataset\\Kedi\\1.jpg\nDataset\\Kopek\\1.jpg");

            if (samples.Count < 4)
                throw new InvalidOperationException(
                    "Sağlıklı bir eğitim için toplamda en az 4 etiketli görüntü (kategori başına en az 2 örnek) ekleyin.");

            onProgress?.Invoke($"Veri seti yüklendi: {categoryCount} kategori, {samples.Count} görüntü. Pipeline hazırlanıyor...");

            IDataView rawData = _mlContext.Data.LoadFromEnumerable(samples);
            IDataView shuffledData = _mlContext.Data.ShuffleRows(rawData, seed: 42);

            var pipeline = _mlContext.Transforms.Conversion
                .MapValueToKey(outputColumnName: "LabelKey", inputColumnName: nameof(ImageInputData.Label))
                .Append(_mlContext.Transforms.LoadRawImageBytes(
                    outputColumnName: "Image",
                    imageFolder: string.Empty,
                    inputColumnName: nameof(ImageInputData.ImagePath)))
                .Append(_mlContext.MulticlassClassification.Trainers.ImageClassification(
                    new ImageClassificationTrainer.Options
                    {
                        FeatureColumnName = "Image",
                        LabelColumnName = "LabelKey",
                        Arch = ImageClassificationTrainer.Architecture.MobilenetV2,
                        Epoch = 25,
                        BatchSize = Math.Min(10, samples.Count),
                        LearningRate = 0.01f,
                        ReuseTrainSetBottleneckCachedValues = false,
                        MetricsCallback = metrics =>
                        {
                            if (metrics.Train != null)
                            {
                                onProgress?.Invoke(
                                    $"Eğitim sürüyor... Epoch: {metrics.Train.Epoch} | Doğruluk: %{metrics.Train.Accuracy * 100:F1}");
                            }
                        }
                    }))
                .Append(_mlContext.Transforms.Conversion.MapKeyToValue(
                    outputColumnName: "PredictedLabel",
                    inputColumnName: "PredictedLabel"));

            onProgress?.Invoke("Transfer öğrenme (MobilenetV2) modeli eğitiliyor, lütfen bekleyin...");
            ITransformer model = pipeline.Fit(shuffledData);

            onProgress?.Invoke("Eğitilen model diske kaydediliyor...");
            _mlContext.Model.Save(model, shuffledData.Schema, ModelFilePath);

            lock (_predictLock)
            {
                _predictionEngine?.Dispose();
                _trainedModel = model;
                _predictionEngine = _mlContext.Model.CreatePredictionEngine<ImageInputData, ImagePredictionOutput>(_trainedModel);
                _classLabels = ExtractClassLabels(_predictionEngine.OutputSchema);
            }

            onProgress?.Invoke($"Eğitim tamamlandı! {categoryCount} kategori ile model hazır.");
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

            var input = new ImageInputData { ImagePath = Path.GetFullPath(imagePath) };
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

    private static List<ImageInputData> LoadDatasetFromDirectory(string datasetDirectory, out int categoryCount)
    {
        var samples = new List<ImageInputData>();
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
                samples.Add(new ImageInputData
                {
                    ImagePath = Path.GetFullPath(file),
                    Label = label
                });
            }
        }

        categoryCount = validCategories;
        return samples;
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