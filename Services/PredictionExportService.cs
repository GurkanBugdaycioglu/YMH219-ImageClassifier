using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using YMH219_ImageClassifier.Models;

namespace YMH219_ImageClassifier.Services;

public class PredictionExportService
{
    public void ExportToCsv(IReadOnlyCollection<ClassificationResult> results, string destinationPath)
    {
        if (results == null || results.Count == 0)
            throw new ArgumentException("Dışa aktarılacak tahmin sonucu bulunamadı.", nameof(results));

        if (string.IsNullOrWhiteSpace(destinationPath))
            throw new ArgumentException("Hedef dosya yolu boş olamaz.", nameof(destinationPath));

        EnsureDirectoryExists(destinationPath);

        using var writer = new StreamWriter(destinationPath, append: false, new UTF8Encoding(encoderShouldEmitUTF8Identifier: true));
        writer.WriteLine("DosyaAdi;TahminEdilenKategori;GuvenSkoruYuzde;TumSinifSkorlari;DegerlendirmeZamani");

        foreach (var item in results)
        {
            string allScoresText = string.Join(" | ",
                item.AllScores.Select(s => $"{s.Category}: %{s.ConfidencePercent.ToString("F1", CultureInfo.InvariantCulture)}"));

            string confidence = item.TopConfidencePercent.ToString("F2", CultureInfo.InvariantCulture);
            writer.WriteLine(
                $"{EscapeCsv(item.FileName)};{EscapeCsv(item.PredictedCategory)};{confidence};{EscapeCsv(allScoresText)};{item.EvaluatedAt:dd.MM.yyyy HH:mm:ss}");
        }
    }

    public void ExportToTextReport(IReadOnlyCollection<ClassificationResult> results, string destinationPath)
    {
        if (results == null || results.Count == 0)
            throw new ArgumentException("Dışa aktarılacak tahmin sonucu bulunamadı.", nameof(results));

        if (string.IsNullOrWhiteSpace(destinationPath))
            throw new ArgumentException("Hedef dosya yolu boş olamaz.", nameof(destinationPath));

        EnsureDirectoryExists(destinationPath);

        using var writer = new StreamWriter(destinationPath, append: false, Encoding.UTF8);
        writer.WriteLine("GÖRÜNTÜ SINIFLANDIRMA TAHMİN RAPORU");
        writer.WriteLine($"Rapor Tarihi : {DateTime.Now:dd.MM.yyyy HH:mm:ss}");
        writer.WriteLine($"Toplam Kayıt : {results.Count}");
        writer.WriteLine(new string('=', 65));
        writer.WriteLine();

        int index = 1;
        foreach (var item in results)
        {
            writer.WriteLine($"[{index++}] Dosya: {item.FileName}");
            writer.WriteLine($"    Tam Yol          : {item.ImagePath}");
            writer.WriteLine($"    Tahmin Kategorisi: {item.PredictedCategory} (%{item.TopConfidencePercent:F2})");
            writer.WriteLine("    Sınıf Olasılıkları:");

            foreach (var score in item.AllScores)
            {
                writer.WriteLine($"      - {score.Category,-20}: %{score.ConfidencePercent:F2}");
            }

            writer.WriteLine(new string('-', 65));
        }
    }

    private static void EnsureDirectoryExists(string filePath)
    {
        string? directory = Path.GetDirectoryName(filePath);
        if (!string.IsNullOrEmpty(directory))
        {
            Directory.CreateDirectory(directory);
        }
    }

    private static string EscapeCsv(string value)
    {
        if (value.Contains(';') || value.Contains('"') || value.Contains('\n'))
        {
            return $"\"{value.Replace("\"", "\"\"")}\"";
        }
        return value;
    }
}