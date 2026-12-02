using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using YMH219_ImageClassifier.Models;

namespace YMH219_ImageClassifier.Services;

public interface IImageClassifierService : IDisposable
{
    string ModelFilePath { get; }
    string DefaultDatasetDirectory { get; }
    bool IsModelLoaded { get; }
    IReadOnlyList<string> Categories { get; }

    bool TryLoadExistingModel();
    Task TrainAndSaveModelAsync(string datasetDirectory, Action<string>? onProgress = null);
    ClassificationResult ClassifyImage(string imagePath);
    List<ClassificationResult> ClassifyFolder(string folderPath);
}