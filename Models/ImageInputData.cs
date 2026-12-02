using Microsoft.ML.Data;

namespace YMH219_ImageClassifier.Models;

public class ImageInputData
{
    public string ImagePath { get; set; } = string.Empty;
    public string Label { get; set; } = string.Empty;

    [VectorType(576)]
    public float[] Features { get; set; } = new float[576];
}