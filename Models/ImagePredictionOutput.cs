using System;
using Microsoft.ML.Data;

namespace YMH219_ImageClassifier.Models;

public class ImagePredictionOutput
{
    [ColumnName("PredictedLabel")]
    public string PredictedLabel { get; set; } = string.Empty;

    [ColumnName("Score")]
    public float[] Score { get; set; } = Array.Empty<float>();
}