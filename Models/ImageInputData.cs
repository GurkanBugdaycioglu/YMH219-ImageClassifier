using Microsoft.ML.Data;

namespace YMH219_ImageClassifier.Models;

public class ImageInputData
{
    [LoadColumn(0)]
    public string ImagePath { get; set; } = string.Empty;

    [LoadColumn(1)]
    public string Label { get; set; } = string.Empty;
}