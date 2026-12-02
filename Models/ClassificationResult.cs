using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;

namespace YMH219_ImageClassifier.Models;

public record ClassScoreItem(string Category, double ConfidencePercent);

public class ClassificationResult
{
    public string ImagePath { get; }
    public string FileName => Path.GetFileName(ImagePath);
    public string PredictedCategory { get; }
    public double TopConfidencePercent { get; }
    public IReadOnlyList<ClassScoreItem> AllScores { get; }
    public DateTime EvaluatedAt { get; }

    public ClassificationResult(
        string imagePath,
        string predictedCategory,
        double topConfidencePercent,
        IEnumerable<ClassScoreItem> allScores)
    {
        ImagePath = imagePath;
        PredictedCategory = predictedCategory;
        TopConfidencePercent = topConfidencePercent;
        AllScores = allScores
            .OrderByDescending(s => s.ConfidencePercent)
            .ToList()
            .AsReadOnly();
        EvaluatedAt = DateTime.Now;
    }

    public override string ToString()
    {
        return $"{FileName}  ->  {PredictedCategory} (%{TopConfidencePercent:F1})";
    }
}