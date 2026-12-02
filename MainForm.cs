using System;
using System.Collections.Generic;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Windows.Forms;
using YMH219_ImageClassifier.Models;
using YMH219_ImageClassifier.Services;

namespace YMH219_ImageClassifier;

public partial class MainForm : Form
{
    private readonly IImageClassifierService _classifierService;
    private readonly PredictionExportService _exportService = new();
    private readonly List<ClassificationResult> _evaluationHistory = new();
    private Label _lblStatus = null!;
    private TextBox _txtDatasetPath = null!;
    private Button _btnBrowseDataset = null!;
    private Button _btnTrainModel = null!;
    private Label _lblModelInfo = null!;
    private PictureBox _picPreview = null!;
    private Button _btnSelectImage = null!;
    private Button _btnClassifyFolder = null!;
    private Label _lblPredictedCategory = null!;
    private Label _lblConfidence = null!;
    private ListBox _lstClassScores = null!;
    private ListBox _lstHistory = null!;
    private Button _btnExportResults = null!;
    private Button _btnClearHistory = null!;

    public MainForm()
    {
        InitializeComponent();
        _classifierService = new MlNetImageClassifierService();

        SetupForm();
        InitializeControls();
        InitializeModelState();
    }

    private void SetupForm()
    {
        this.Text = "ML.NET Görüntü Sınıflandırma Uygulaması";
        this.ClientSize = new Size(980, 640);
        this.FormBorderStyle = FormBorderStyle.FixedSingle;
        this.MaximizeBox = false;
        this.StartPosition = FormStartPosition.CenterScreen;
    }

    private void InitializeControls()
    {
        _lblStatus = new Label
        {
            Location = new Point(16, 12),
            Size = new Size(948, 30),
            Font = new Font("Segoe UI", 9.5f, FontStyle.Bold),
            TextAlign = ContentAlignment.MiddleLeft,
            BackColor = Color.FromArgb(240, 242, 245),
            Padding = new Padding(8, 0, 0, 0),
            Text = "DURUM: Başlatılıyor..."
        };

        var grpTrain = new GroupBox
        {
            Text = "Model Eğitimi",
            Location = new Point(16, 50),
            Size = new Size(948, 92),
            Font = new Font("Segoe UI", 9.5f, FontStyle.Bold)
        };

        var lblDataset = new Label
        {
            Text = "Veri Seti Klasörü:",
            Location = new Point(14, 28),
            Size = new Size(115, 22),
            Font = new Font("Segoe UI", 9f)
        };

        _txtDatasetPath = new TextBox
        {
            Location = new Point(132, 25),
            Size = new Size(495, 25),
            Font = new Font("Segoe UI", 9f),
            Text = _classifierService.DefaultDatasetDirectory
        };

        _btnBrowseDataset = new Button
        {
            Text = "Klasör Seç...",
            Location = new Point(636, 24),
            Size = new Size(115, 28),
            Font = new Font("Segoe UI", 9f)
        };
        _btnBrowseDataset.Click += BtnBrowseDataset_Click;

        _btnTrainModel = new Button
        {
            Text = "Modeli Eğit ve Kaydet",
            Location = new Point(760, 22),
            Size = new Size(174, 32),
            BackColor = Color.FromArgb(0, 121, 107),
            ForeColor = Color.White,
            FlatStyle = FlatStyle.Flat,
            Font = new Font("Segoe UI", 9f, FontStyle.Bold)
        };
        _btnTrainModel.Click += BtnTrainModel_Click;

        _lblModelInfo = new Label
        {
            Location = new Point(14, 60),
            Size = new Size(918, 22),
            Font = new Font("Segoe UI", 8.5f),
            ForeColor = Color.DimGray,
            Text = "Model Durumu: Kontrol ediliyor..."
        };

        grpTrain.Controls.AddRange(new Control[]
        {
            lblDataset, _txtDatasetPath, _btnBrowseDataset, _btnTrainModel, _lblModelInfo
        });

        var grpPreview = new GroupBox
        {
            Text = "Görüntü Önizleme ve Tahmin Sonucu",
            Location = new Point(16, 152),
            Size = new Size(520, 472),
            Font = new Font("Segoe UI", 9.5f, FontStyle.Bold)
        };

        _picPreview = new PictureBox
        {
            Location = new Point(14, 28),
            Size = new Size(492, 310),
            BackColor = Color.FromArgb(28, 30, 34),
            BorderStyle = BorderStyle.FixedSingle,
            SizeMode = PictureBoxSizeMode.Zoom
        };

        _lblPredictedCategory = new Label
        {
            Location = new Point(14, 348),
            Size = new Size(492, 32),
            Font = new Font("Segoe UI", 12f, FontStyle.Bold),
            ForeColor = Color.FromArgb(25, 118, 210),
            Text = "Tahmin Edilen Kategori: -"
        };

        _lblConfidence = new Label
        {
            Location = new Point(14, 382),
            Size = new Size(492, 24),
            Font = new Font("Segoe UI", 10f),
            ForeColor = Color.FromArgb(46, 125, 50),
            Text = "Güven Skoru (Olasılık): -"
        };

        _btnSelectImage = new Button
        {
            Text = "Görüntü Seç ve Tahmin Et",
            Location = new Point(14, 418),
            Size = new Size(240, 38),
            BackColor = Color.FromArgb(25, 118, 210),
            ForeColor = Color.White,
            FlatStyle = FlatStyle.Flat,
            Font = new Font("Segoe UI", 9f, FontStyle.Bold)
        };
        _btnSelectImage.Click += BtnSelectImage_Click;

        _btnClassifyFolder = new Button
        {
            Text = "Klasörü Toplu Tahmin Et",
            Location = new Point(266, 418),
            Size = new Size(240, 38),
            BackColor = Color.FromArgb(55, 71, 79),
            ForeColor = Color.White,
            FlatStyle = FlatStyle.Flat,
            Font = new Font("Segoe UI", 9f, FontStyle.Bold)
        };
        _btnClassifyFolder.Click += BtnClassifyFolder_Click;

        grpPreview.Controls.AddRange(new Control[]
        {
            _picPreview, _lblPredictedCategory, _lblConfidence, _btnSelectImage, _btnClassifyFolder
        });

        var grpScores = new GroupBox
        {
            Text = "Tüm Sınıfların Güven Skorları",
            Location = new Point(550, 152),
            Size = new Size(414, 195),
            Font = new Font("Segoe UI", 9.5f, FontStyle.Bold)
        };

        _lstClassScores = new ListBox
        {
            Location = new Point(12, 26),
            Size = new Size(390, 155),
            Font = new Font("Consolas", 9.5f),
            HorizontalScrollbar = true
        };

        grpScores.Controls.Add(_lstClassScores);

        var grpHistory = new GroupBox
        {
            Text = "Tahmin Geçmişi ve Toplu Analiz Sonuçları",
            Location = new Point(550, 356),
            Size = new Size(414, 268),
            Font = new Font("Segoe UI", 9.5f, FontStyle.Bold)
        };

        _lstHistory = new ListBox
        {
            Location = new Point(12, 26),
            Size = new Size(390, 185),
            Font = new Font("Consolas", 9f),
            HorizontalScrollbar = true
        };
        _lstHistory.SelectedIndexChanged += LstHistory_SelectedIndexChanged;

        _btnExportResults = new Button
        {
            Text = "Sonuçları Kaydet (.csv / .txt)",
            Location = new Point(12, 220),
            Size = new Size(245, 34),
            BackColor = Color.FromArgb(46, 125, 50),
            ForeColor = Color.White,
            FlatStyle = FlatStyle.Flat,
            Font = new Font("Segoe UI", 9f, FontStyle.Bold)
        };
        _btnExportResults.Click += BtnExportResults_Click;

        _btnClearHistory = new Button
        {
            Text = "Listeyi Temizle",
            Location = new Point(267, 220),
            Size = new Size(135, 34),
            Font = new Font("Segoe UI", 9f)
        };
        _btnClearHistory.Click += (s, e) =>
        {
            _evaluationHistory.Clear();
            _lstHistory.Items.Clear();
            UpdateStatus("Tahmin geçmişi temizlendi.", Color.FromArgb(60, 60, 60));
        };

        grpHistory.Controls.AddRange(new Control[]
        {
            _lstHistory, _btnExportResults, _btnClearHistory
        });

        this.Controls.AddRange(new Control[]
        {
            _lblStatus, grpTrain, grpPreview, grpScores, grpHistory
        });
    }

    private void InitializeModelState()
    {
        if (_classifierService.TryLoadExistingModel())
        {
            RefreshModelSummary();
            UpdateStatus("Hazır: Kayıtlı ML.NET modeli yüklendi.", Color.FromArgb(46, 125, 50));
        }
        else
        {
            _lblModelInfo.Text = "Model Durumu: Henüz eğitilmiş model (.zip) bulunamadı. Veri seti klasörünü seçip 'Modeli Eğit ve Kaydet' butonuna basın.";
            UpdateStatus("Uyarı: Eğitilmiş model bulunamadı. Önce modeli eğitin.", Color.FromArgb(198, 40, 40));
        }
    }

    private void BtnBrowseDataset_Click(object? sender, EventArgs e)
    {
        using var dialog = new FolderBrowserDialog
        {
            Description = "Kategori alt klasörlerini içeren eğitim veri seti klasörünü seçin",
            UseDescriptionForTitle = true,
            SelectedPath = Directory.Exists(_txtDatasetPath.Text)
                ? _txtDatasetPath.Text
                : _classifierService.DefaultDatasetDirectory
        };

        if (dialog.ShowDialog() == DialogResult.OK)
        {
            _txtDatasetPath.Text = dialog.SelectedPath;
        }
    }

    private async void BtnTrainModel_Click(object? sender, EventArgs e)
    {
        string datasetDir = _txtDatasetPath.Text.Trim();
        SetBusyState(true);

        try
        {
            await _classifierService.TrainAndSaveModelAsync(datasetDir, progressMsg =>
            {
                RunOnUiThread(() => UpdateStatus(progressMsg, Color.FromArgb(25, 118, 210)));
            });

            RefreshModelSummary();
            UpdateStatus("Model başarıyla eğitildi ve diske kaydedildi.", Color.FromArgb(46, 125, 50));
            MessageBox.Show(
                $"Model eğitimi tamamlandı!\nKategoriler: {string.Join(", ", _classifierService.Categories)}\nModel Dosyası: {_classifierService.ModelFilePath}",
                "Eğitim Tamamlandı",
                MessageBoxButtons.OK,
                MessageBoxIcon.Information);
        }
        catch (Exception ex)
        {
            UpdateStatus("Hata: Model eğitimi başarısız oldu.", Color.FromArgb(198, 40, 40));
            MessageBox.Show($"Model eğitilirken hata oluştu:\n\n{ex.Message}", "Eğitim Hatası", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
        finally
        {
            SetBusyState(false);
        }
    }

    private void BtnSelectImage_Click(object? sender, EventArgs e)
    {
        if (!_classifierService.IsModelLoaded)
        {
            MessageBox.Show("Tahmin yapmadan önce lütfen veri seti klasöründen modeli eğitin.", "Model Hazır Değil", MessageBoxButtons.OK, MessageBoxIcon.Warning);
            return;
        }

        using var dialog = new OpenFileDialog
        {
            Title = "Sınıflandırılacak Görüntüyü Seçin",
            Filter = "Görüntü Dosyaları (*.jpg;*.jpeg;*.png;*.bmp)|*.jpg;*.jpeg;*.png;*.bmp"
        };

        if (dialog.ShowDialog() != DialogResult.OK) return;

        try
        {
            var result = _classifierService.ClassifyImage(dialog.FileName);
            DisplayResult(result);

            _evaluationHistory.Insert(0, result);
            _lstHistory.Items.Insert(0, result);
            _lstHistory.SelectedIndex = 0;

            UpdateStatus($"Tahmin tamamlandı: {result.FileName} -> {result.PredictedCategory} (%{result.TopConfidencePercent:F1})", Color.FromArgb(46, 125, 50));
        }
        catch (Exception ex)
        {
            UpdateStatus("Hata: Görüntü sınıflandırılamadı.", Color.FromArgb(198, 40, 40));
            MessageBox.Show($"Görüntü işlenirken hata oluştu:\n{ex.Message}", "Tahmin Hatası", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
    }

    private void BtnClassifyFolder_Click(object? sender, EventArgs e)
    {
        if (!_classifierService.IsModelLoaded)
        {
            MessageBox.Show("Toplu tahmin yapmadan önce lütfen modeli eğitin.", "Model Hazır Değil", MessageBoxButtons.OK, MessageBoxIcon.Warning);
            return;
        }

        using var dialog = new FolderBrowserDialog
        {
            Description = "İçindeki tüm görüntülerin sınıflandırılacağı klasörü seçin",
            UseDescriptionForTitle = true
        };

        if (dialog.ShowDialog() != DialogResult.OK) return;

        try
        {
            var results = _classifierService.ClassifyFolder(dialog.SelectedPath);
            foreach (var item in results.AsEnumerable().Reverse())
            {
                _evaluationHistory.Insert(0, item);
                _lstHistory.Items.Insert(0, item);
            }

            if (_lstHistory.Items.Count > 0)
            {
                _lstHistory.SelectedIndex = 0;
            }

            UpdateStatus($"Toplu tahmin tamamlandı: {results.Count} görüntü sınıflandırıldı.", Color.FromArgb(46, 125, 50));
            MessageBox.Show($"{results.Count} adet görüntü başarıyla sınıflandırıldı ve sağ alttaki listeye eklendi.", "Toplu Tahmin Tamamlandı", MessageBoxButtons.OK, MessageBoxIcon.Information);
        }
        catch (Exception ex)
        {
            UpdateStatus("Hata: Klasör analizi başarısız.", Color.FromArgb(198, 40, 40));
            MessageBox.Show($"Klasör analiz edilirken hata oluştu:\n{ex.Message}", "Toplu Tahmin Hatası", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
    }

    private void LstHistory_SelectedIndexChanged(object? sender, EventArgs e)
    {
        if (_lstHistory.SelectedItem is ClassificationResult selected)
        {
            DisplayResult(selected);
        }
    }

    private void BtnExportResults_Click(object? sender, EventArgs e)
    {
        if (_evaluationHistory.Count == 0)
        {
            MessageBox.Show("Dışa aktarılacak tahmin sonucu bulunmuyor.", "Bilgi", MessageBoxButtons.OK, MessageBoxIcon.Information);
            return;
        }

        using var dialog = new SaveFileDialog
        {
            Title = "Tahmin Sonuçlarını Kaydet",
            Filter = "CSV Dosyası (*.csv)|*.csv|Metin Raporu (*.txt)|*.txt",
            FileName = $"tahmin_sonuclari_{DateTime.Now:yyyyMMdd_HHmmss}"
        };

        if (dialog.ShowDialog() != DialogResult.OK) return;

        try
        {
            string ext = Path.GetExtension(dialog.FileName).ToLowerInvariant();
            if (ext == ".txt")
                _exportService.ExportToTextReport(_evaluationHistory, dialog.FileName);
            else
                _exportService.ExportToCsv(_evaluationHistory, dialog.FileName);

            UpdateStatus($"Sonuçlar kaydedildi: {Path.GetFileName(dialog.FileName)}", Color.FromArgb(46, 125, 50));
            MessageBox.Show("Tahmin sonuçları başarıyla dosyaya aktarıldı.", "Dışa Aktarım Tamamlandı", MessageBoxButtons.OK, MessageBoxIcon.Information);
        }
        catch (Exception ex)
        {
            MessageBox.Show($"Dosya kaydedilirken hata oluştu:\n{ex.Message}", "Kayıt Hatası", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
    }

    private void DisplayResult(ClassificationResult result)
    {
        LoadPreviewImageSafely(result.ImagePath);

        _lblPredictedCategory.Text = $"Tahmin Edilen Kategori: {result.PredictedCategory}";
        _lblConfidence.Text = $"Güven Skoru (Olasılık): %{result.TopConfidencePercent:F2}";

        _lstClassScores.Items.Clear();
        foreach (var score in result.AllScores)
        {
            string bar = new string('█', (int)Math.Round(score.ConfidencePercent / 5.0));
            _lstClassScores.Items.Add($"{score.Category,-16} : %{score.ConfidencePercent,6:F2}  {bar}");
        }
    }

    private void LoadPreviewImageSafely(string imagePath)
    {
        var oldImage = _picPreview.Image;
        _picPreview.Image = null;
        oldImage?.Dispose();

        if (!File.Exists(imagePath)) return;

        using var fs = new FileStream(imagePath, FileMode.Open, FileAccess.Read);
        using var tempImg = Image.FromStream(fs);
        _picPreview.Image = new Bitmap(tempImg);
    }

    private void RefreshModelSummary()
    {
        int count = _classifierService.Categories.Count;
        string names = count > 0 ? string.Join(", ", _classifierService.Categories) : "Yok";
        _lblModelInfo.Text = $"Model Hazır | Kategori Sayısı: {count} ({names}) | Dosya: {Path.GetFileName(_classifierService.ModelFilePath)}";
    }

    private void SetBusyState(bool isBusy)
    {
        _btnTrainModel.Enabled = !isBusy;
        _btnBrowseDataset.Enabled = !isBusy;
        _btnSelectImage.Enabled = !isBusy;
        _btnClassifyFolder.Enabled = !isBusy;
        Cursor = isBusy ? Cursors.WaitCursor : Cursors.Default;
    }

    private void UpdateStatus(string message, Color color)
    {
        _lblStatus.Text = $"● {message}";
        _lblStatus.ForeColor = color;
    }

    private void RunOnUiThread(Action action)
    {
        if (IsDisposed) return;
        if (InvokeRequired)
        {
            BeginInvoke(action);
            return;
        }
        action();
    }

    protected override void OnFormClosing(FormClosingEventArgs e)
    {
        _picPreview.Image?.Dispose();
        _classifierService.Dispose();
        base.OnFormClosing(e);
    }
}