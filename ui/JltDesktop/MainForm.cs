using System.ComponentModel;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Globalization;
using System.Reflection;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace JltDesktop;

internal sealed class SimpleBar : Control
{
    private double _value;

    [DesignerSerializationVisibility(DesignerSerializationVisibility.Hidden)]
    public Color FillColor { get; set; } = Color.FromArgb(40, 120, 210);

    [DesignerSerializationVisibility(DesignerSerializationVisibility.Hidden)]
    public double Value
    {
        get => _value;
        set
        {
            var clamped = Math.Clamp(value, 0.0, 100.0);
            if (Math.Abs(clamped - _value) > 0.01)
            {
                _value = clamped;
                Invalidate();
            }
        }
    }

    public SimpleBar()
    {
        SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
        Height = 20;
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        var g = e.Graphics;
        var rect = new Rectangle(0, 0, Width - 1, Height - 1);

        using (var bg = new SolidBrush(Color.FromArgb(232, 234, 237)))
            g.FillRectangle(bg, rect);

        int fillW = (int)Math.Round((Width - 2) * (_value / 100.0));
        if (fillW > 0)
        {
            using var fg = new SolidBrush(FillColor);
            g.FillRectangle(fg, 1, 1, fillW, Height - 2);
        }

        using var border = new Pen(Color.FromArgb(180, 185, 192));
        g.DrawRectangle(border, rect);

        var text = $"{_value:F1}%";
        var textColor = _value >= 52 ? Color.White : Color.FromArgb(30, 30, 30);
        TextRenderer.DrawText(g, text, new Font("Segoe UI", 8.5f), rect, textColor,
            TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter);
    }
}

public sealed class MainForm : Form
{
    private static readonly string[] SupportedExts = [".epub", ".pdf", ".txt", ".md"];

    private readonly PythonBridge _bridge;
    private readonly SystemMonitor _sysMon = new();
    private readonly System.Windows.Forms.Timer _telemetryTimer = new();
    private readonly System.Windows.Forms.Timer _clockTimer = new();
    private bool _telemetryBusy;
    private readonly List<(string Time, string Level, string Msg)> _logHistory = new();
    private string? _selectedFile;
    private bool _isDraggingOver;

    // Live job timing state
    private bool _jobActive;
    private DateTime? _jobStartedUtc;
    private DateTime? _stageStartedUtc;
    private double? _lastInspectEstSec;
    private double? _lastTotalEtaSec;
    private DateTime _lastTotalEtaAtUtc;
    private double? _lastStageEtaSec;
    private DateTime _lastStageEtaAtUtc;
    private int _lastStageDone;
    private int _lastStageTotal;
    private double _lastTps;
    private double _finalTotalElapsedSec;
    private bool _jobCompletedOk;
    private bool _jobPausedByBudget;
    private double? _sessionBudgetSec;

    // Header & Telemetry
    private readonly Label _lblOllamaStatus = new();
    private readonly Label _lblRamText = new();
    private readonly SimpleBar _barRam = new();
    private readonly Label _lblGpuText = new();
    private readonly SimpleBar _barGpu = new();
    private readonly Label _lblVramText = new();
    private readonly SimpleBar _barVram = new();
    private readonly Label _lblGpuName = new();

    // Input & Options
    private readonly Panel _dropPanel = new();
    private readonly Label _lblDropTitle = new();
    private readonly Label _lblDropSub = new();
    private readonly TextBox _txtChapters = new();
    private readonly TextBox _txtSkip = new();
    private readonly ComboBox _cmbGlossary = new();
    private readonly CheckBox _chkBilingual = new();
    private readonly CheckBox _chkFresh = new();
    private readonly Button _btnStart = new();
    private readonly Button _btnGlossaryOnly = new();
    private readonly Button _btnStop = new();
    private readonly Button _btnBench = new();
    private readonly ComboBox _cmbGpuCap = new();
    private readonly ComboBox _cmbTimeLimit = new();

    // Progress & Active Step Indicator
    private readonly FlowLayoutPanel _stepStrip = new();
    private readonly List<(string StageKey, Label Pill)> _stepLabels = new();
    private readonly Label _lblStage = new();
    private readonly Label _lblModel = new();
    private readonly SimpleBar _barOverall = new();
    private readonly SimpleBar _barStage = new();
    private readonly Label _lblTotalTime = new();
    private readonly Label _lblMetrics = new();

    // Logs
    private readonly RichTextBox _rtbLogs = new();
    private readonly ComboBox _cmbLogFilter = new();
    private readonly CheckBox _chkAutoScroll = new();

    // Outputs
    private readonly ListView _lvOutputs = new();
    private readonly Button _btnSaveAs = new();
    private readonly Button _btnOpenFile = new();
    private readonly Button _btnOpenFolder = new();

    public MainForm(string repoRoot)
    {
        _bridge = new PythonBridge(repoRoot);
        _bridge.OnEvent += evt => BeginInvoke(() => HandleEvent(evt));
        _bridge.OnLog += (lvl, msg) => BeginInvoke(() => AppendLog(lvl, msg));
        _bridge.OnExited += code => BeginInvoke(() => HandleProcessExited(code));

        Text = "JP-EN Book Translator";
        MinimumSize = new Size(920, 760);
        Size = new Size(1040, 840);
        StartPosition = FormStartPosition.CenterScreen;
        Font = new Font("Segoe UI", 9f);
        var appIcon = LoadAppIcon(repoRoot);
        if (appIcon != null) Icon = appIcon;

        _clockTimer.Interval = 1000;
        _clockTimer.Tick += (_, _) => UpdateTimingLabels();

        BuildLayout();
        LoadGlossaries();
        RefreshOutputList();

        Shown += async (_, _) =>
        {
            await RefreshOllamaStatusAsync();
            StartTelemetryLoop();
        };
        FormClosing += async (_, e) =>
        {
            if (_bridge.IsRunning)
            {
                var ans = MessageBox.Show(
                    "A translation is currently running. Stop it and save completed chunks before closing?",
                    "Translation Running", MessageBoxButtons.YesNo, MessageBoxIcon.Warning);
                if (ans == DialogResult.No) { e.Cancel = true; return; }
                await _bridge.StopAsync();
            }
            _clockTimer.Stop();
            _telemetryTimer.Stop();
            _sysMon.Dispose();
            _bridge.Dispose();
        };
    }

    private static Icon? LoadAppIcon(string repoRoot)
    {
        try
        {
            var asm = Assembly.GetExecutingAssembly();
            using var stream = asm.GetManifestResourceStream("JltDesktop.jp_logo.ico");
            if (stream != null) return new Icon(stream);
        }
        catch { }

        try
        {
            var filePath = Path.Combine(repoRoot, "assets", "jp_logo.ico");
            if (File.Exists(filePath)) return new Icon(filePath);
        }
        catch { }

        try
        {
            var exe = Environment.ProcessPath;
            if (!string.IsNullOrEmpty(exe) && File.Exists(exe))
                return Icon.ExtractAssociatedIcon(exe);
        }
        catch { }

        return null;
    }

    private void BuildLayout()
    {
        var root = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            Padding = new Padding(10),
            ColumnCount = 1,
            RowCount = 6
        };
        root.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        root.RowStyles.Add(new RowStyle(SizeType.Absolute, 34));   // Top bar
        root.RowStyles.Add(new RowStyle(SizeType.Absolute, 64));   // RAM / GPU / VRAM
        root.RowStyles.Add(new RowStyle(SizeType.Absolute, 154));  // Drop zone + options
        root.RowStyles.Add(new RowStyle(SizeType.Absolute, 182));  // Progress + active stage + total elapsed/ETA
        root.RowStyles.Add(new RowStyle(SizeType.Percent, 64));    // Live Logs (primary focus)
        root.RowStyles.Add(new RowStyle(SizeType.Percent, 36));    // Outputs

        root.Controls.Add(BuildTopBar(), 0, 0);
        root.Controls.Add(BuildTelemetryGroup(), 0, 1);
        root.Controls.Add(BuildInputGroup(), 0, 2);
        root.Controls.Add(BuildProgressGroup(), 0, 3);
        root.Controls.Add(BuildLogsGroup(), 0, 4);
        root.Controls.Add(BuildOutputsGroup(), 0, 5);

        Controls.Add(root);
    }

    private Control BuildTopBar()
    {
        var panel = new Panel { Dock = DockStyle.Fill };

        _lblOllamaStatus.Text = "Ollama: checking...";
        _lblOllamaStatus.AutoSize = true;
        _lblOllamaStatus.Font = new Font("Segoe UI", 9f, FontStyle.Bold);
        _lblOllamaStatus.Location = new Point(2, 7);

        var right = new FlowLayoutPanel
        {
            Dock = DockStyle.Right,
            AutoSize = true,
            FlowDirection = FlowDirection.LeftToRight,
            WrapContents = false
        };

        var lblLimit = new Label { Text = "Time Limit:", AutoSize = true, Margin = new Padding(0, 6, 4, 0) };
        _cmbTimeLimit.DropDownStyle = ComboBoxStyle.DropDown;
        _cmbTimeLimit.Width = 96;
        _cmbTimeLimit.Margin = new Padding(0, 2, 8, 0);
        _cmbTimeLimit.Items.AddRange(new object[]
        {
            "Unlimited",
            "0.5h (30m)",
            "1h",
            "2h",
            "3h",
            "4h",
            "6h",
            "8h"
        });
        _cmbTimeLimit.SelectedIndex = 0;

        var lblCap = new Label { Text = "GPU Cap:", AutoSize = true, Margin = new Padding(0, 6, 4, 0) };
        _cmbGpuCap.DropDownStyle = ComboBoxStyle.DropDownList;
        _cmbGpuCap.Width = 138;
        _cmbGpuCap.Margin = new Padding(0, 2, 8, 0);
        _cmbGpuCap.Items.AddRange(new object[]
        {
            new GpuCapChoice("65% (Ultra Smooth)", 65),
            new GpuCapChoice("80% (Balanced)", 80),
            new GpuCapChoice("90% (Fast)", 90),
            new GpuCapChoice("100% (Max Speed)", 100)
        });
        _cmbGpuCap.SelectedIndex = 1; // Default: 80% (leaves display & browser headroom)

        var btnCheck = new Button { Text = "Check Ollama", Width = 92, Height = 26 };
        btnCheck.Click += async (_, _) => await RefreshOllamaStatusAsync();

        _btnBench.Text = "GPU Bench";
        _btnBench.Width = 80;
        _btnBench.Height = 26;
        _btnBench.Click += (_, _) => LaunchBench();

        var btnConfig = new Button { Text = "Open config.yaml", Width = 110, Height = 26 };
        btnConfig.Click += (_, _) => OpenPath(Path.Combine(_bridge.RepoRoot, "config.yaml"));

        right.Controls.Add(lblLimit);
        right.Controls.Add(_cmbTimeLimit);
        right.Controls.Add(lblCap);
        right.Controls.Add(_cmbGpuCap);
        right.Controls.Add(btnCheck);
        right.Controls.Add(_btnBench);
        right.Controls.Add(btnConfig);

        panel.Controls.Add(_lblOllamaStatus);
        panel.Controls.Add(right);
        return panel;
    }

    private Control BuildTelemetryGroup()
    {
        var box = new GroupBox { Text = "System Usage", Dock = DockStyle.Fill, Padding = new Padding(8, 4, 8, 6) };
        var grid = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 4, RowCount = 2 };
        grid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 27));
        grid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 23));
        grid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 27));
        grid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 23));
        grid.RowStyles.Add(new RowStyle(SizeType.Absolute, 18));
        grid.RowStyles.Add(new RowStyle(SizeType.Absolute, 20));

        _lblRamText.Text = "RAM: -";
        _lblRamText.Dock = DockStyle.Fill;
        _lblGpuText.Text = "GPU: -";
        _lblGpuText.Dock = DockStyle.Fill;
        _lblVramText.Text = "VRAM: -";
        _lblVramText.Dock = DockStyle.Fill;

        _lblGpuName.Text = "";
        _lblGpuName.Dock = DockStyle.Fill;
        _lblGpuName.ForeColor = SystemColors.GrayText;
        _lblGpuName.TextAlign = ContentAlignment.MiddleRight;

        _barRam.Dock = DockStyle.Fill;
        _barRam.Margin = new Padding(0, 1, 12, 0);
        _barGpu.Dock = DockStyle.Fill;
        _barGpu.Margin = new Padding(0, 1, 12, 0);
        _barVram.Dock = DockStyle.Fill;
        _barVram.Margin = new Padding(0, 1, 12, 0);

        grid.Controls.Add(_lblRamText, 0, 0);
        grid.Controls.Add(_lblGpuText, 1, 0);
        grid.Controls.Add(_lblVramText, 2, 0);
        grid.Controls.Add(_lblGpuName, 3, 0);
        grid.SetRowSpan(_lblGpuName, 2);

        grid.Controls.Add(_barRam, 0, 1);
        grid.Controls.Add(_barGpu, 1, 1);
        grid.Controls.Add(_barVram, 2, 1);

        box.Controls.Add(grid);
        return box;
    }

    private Control BuildInputGroup()
    {
        var box = new GroupBox { Text = "Input File", Dock = DockStyle.Fill, Padding = new Padding(8, 4, 8, 6) };
        var grid = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 1, RowCount = 2 };
        grid.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        grid.RowStyles.Add(new RowStyle(SizeType.Absolute, 36));

        _dropPanel.Dock = DockStyle.Fill;
        _dropPanel.AllowDrop = true;
        _dropPanel.Cursor = Cursors.Hand;
        _dropPanel.BackColor = Color.White;
        _dropPanel.Margin = new Padding(0, 2, 0, 6);
        _dropPanel.Paint += DropPanel_Paint;
        _dropPanel.DragEnter += DropPanel_DragEnter;
        _dropPanel.DragLeave += (_, _) => { _isDraggingOver = false; _dropPanel.Invalidate(); };
        _dropPanel.DragDrop += DropPanel_DragDrop;
        _dropPanel.Click += (_, _) => BrowseForInputFile();

        _lblDropTitle.Text = "Drop a Japanese .epub, .pdf, or .txt file here (or click to browse)";
        _lblDropTitle.Font = new Font("Segoe UI", 10f, FontStyle.Bold);
        _lblDropTitle.Dock = DockStyle.Top;
        _lblDropTitle.Height = 42;
        _lblDropTitle.Padding = new Padding(0, 14, 0, 0);
        _lblDropTitle.TextAlign = ContentAlignment.BottomCenter;
        _lblDropTitle.Click += (_, _) => BrowseForInputFile();

        _lblDropSub.Text = "No file selected.";
        _lblDropSub.ForeColor = SystemColors.GrayText;
        _lblDropSub.Dock = DockStyle.Fill;
        _lblDropSub.TextAlign = ContentAlignment.TopCenter;
        _lblDropSub.Padding = new Padding(8, 4, 8, 0);
        _lblDropSub.Click += (_, _) => BrowseForInputFile();

        _dropPanel.Controls.Add(_lblDropSub);
        _dropPanel.Controls.Add(_lblDropTitle);

        var bar = new FlowLayoutPanel
        {
            Dock = DockStyle.Fill,
            FlowDirection = FlowDirection.LeftToRight,
            WrapContents = false,
            Padding = new Padding(0, 3, 0, 0)
        };

        var lblCh = new Label { Text = "Chapters:", AutoSize = true, Margin = new Padding(0, 6, 4, 0) };
        _txtChapters.Width = 54;
        _txtChapters.PlaceholderText = "all";
        _txtChapters.Margin = new Padding(0, 3, 8, 0);

        var lblSkip = new Label { Text = "Skip:", AutoSize = true, Margin = new Padding(0, 6, 4, 0) };
        _txtSkip.Width = 50;
        _txtSkip.PlaceholderText = "1,2";
        _txtSkip.Margin = new Padding(0, 3, 8, 0);

        var lblGl = new Label { Text = "Glossary:", AutoSize = true, Margin = new Padding(0, 6, 4, 0) };
        _cmbGlossary.Width = 155;
        _cmbGlossary.DropDownStyle = ComboBoxStyle.DropDownList;
        _cmbGlossary.Margin = new Padding(0, 2, 8, 0);

        _chkBilingual.Text = "Review YAML";
        _chkBilingual.AutoSize = true;
        _chkBilingual.Checked = true;
        _chkBilingual.Margin = new Padding(0, 5, 6, 0);

        _chkFresh.Text = "Fresh";
        _chkFresh.AutoSize = true;
        _chkFresh.Margin = new Padding(0, 5, 10, 0);

        _btnStart.Text = "Start Translation";
        _btnStart.Width = 116;
        _btnStart.Height = 27;
        _btnStart.Enabled = false;
        _btnStart.Click += (_, _) => LaunchJob(glossaryOnly: false);

        _btnGlossaryOnly.Text = "Mine Glossary";
        _btnGlossaryOnly.Width = 96;
        _btnGlossaryOnly.Height = 27;
        _btnGlossaryOnly.Enabled = false;
        _btnGlossaryOnly.Click += (_, _) => LaunchJob(glossaryOnly: true);

        _btnStop.Text = "Stop";
        _btnStop.Width = 64;
        _btnStop.Height = 27;
        _btnStop.Enabled = false;
        _btnStop.Click += async (_, _) => await _bridge.StopAsync();

        bar.Controls.AddRange(new Control[]
        {
            lblCh, _txtChapters, lblSkip, _txtSkip, lblGl, _cmbGlossary, _chkBilingual, _chkFresh,
            _btnStart, _btnGlossaryOnly, _btnStop
        });

        grid.Controls.Add(_dropPanel, 0, 0);
        grid.Controls.Add(bar, 0, 1);
        box.Controls.Add(grid);
        return box;
    }

    private Control BuildProgressGroup()
    {
        var box = new GroupBox { Text = "Translation Progress", Dock = DockStyle.Fill, Padding = new Padding(8, 4, 8, 6) };
        var grid = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 2, RowCount = 6 };
        grid.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 105));
        grid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        grid.RowStyles.Add(new RowStyle(SizeType.Absolute, 30)); // Active stage/model strip
        grid.RowStyles.Add(new RowStyle(SizeType.Absolute, 22)); // Current stage text + model
        grid.RowStyles.Add(new RowStyle(SizeType.Absolute, 26)); // Overall bar
        grid.RowStyles.Add(new RowStyle(SizeType.Absolute, 26)); // Current stage bar
        grid.RowStyles.Add(new RowStyle(SizeType.Absolute, 24)); // Total Elapsed & Expected Until Done
        grid.RowStyles.Add(new RowStyle(SizeType.Absolute, 22)); // Stage Chunks / Speed / Stage Elapsed & ETA

        _stepStrip.Dock = DockStyle.Fill;
        _stepStrip.FlowDirection = FlowDirection.LeftToRight;
        _stepStrip.WrapContents = false;
        _stepStrip.AutoScroll = true;
        BuildStepLabels(new[]
        {
            "Glossary Mining",
            "Translate (fidelity)",
            "Translate (literary)",
            "Judge & Synthesize",
            "Editorial Pass"
        });
        grid.Controls.Add(_stepStrip, 0, 0);
        grid.SetColumnSpan(_stepStrip, 2);

        var infoRow = new Panel { Dock = DockStyle.Fill };
        _lblStage.Text = "Status: Idle";
        _lblStage.Font = new Font("Segoe UI", 9f, FontStyle.Bold);
        _lblStage.AutoSize = true;
        _lblStage.Location = new Point(0, 2);

        _lblModel.Text = "";
        _lblModel.Dock = DockStyle.Right;
        _lblModel.AutoSize = true;
        _lblModel.ForeColor = Color.FromArgb(30, 90, 170);
        infoRow.Controls.Add(_lblStage);
        infoRow.Controls.Add(_lblModel);
        grid.Controls.Add(infoRow, 0, 1);
        grid.SetColumnSpan(infoRow, 2);

        grid.Controls.Add(new Label { Text = "Overall:", Dock = DockStyle.Fill, TextAlign = ContentAlignment.MiddleLeft }, 0, 2);
        _barOverall.Dock = DockStyle.Fill;
        _barOverall.FillColor = Color.FromArgb(46, 145, 72);
        _barOverall.Margin = new Padding(0, 3, 0, 3);
        grid.Controls.Add(_barOverall, 1, 2);

        grid.Controls.Add(new Label { Text = "Current Stage:", Dock = DockStyle.Fill, TextAlign = ContentAlignment.MiddleLeft }, 0, 3);
        _barStage.Dock = DockStyle.Fill;
        _barStage.FillColor = Color.FromArgb(40, 120, 210);
        _barStage.Margin = new Padding(0, 3, 0, 3);
        grid.Controls.Add(_barStage, 1, 3);

        _lblTotalTime.Text = "Total Elapsed: 00:00  |  Expected Until Done: -";
        _lblTotalTime.Font = new Font("Consolas", 9f, FontStyle.Bold);
        _lblTotalTime.ForeColor = Color.FromArgb(20, 75, 145);
        _lblTotalTime.Dock = DockStyle.Fill;
        _lblTotalTime.TextAlign = ContentAlignment.MiddleLeft;
        grid.Controls.Add(_lblTotalTime, 0, 4);
        grid.SetColumnSpan(_lblTotalTime, 2);

        _lblMetrics.Text = "Stage Chunks: 0 / 0  |  Speed: -  |  Stage Elapsed: 00:00  |  Stage ETA: -";
        _lblMetrics.Font = new Font("Consolas", 8.5f);
        _lblMetrics.ForeColor = Color.FromArgb(65, 65, 70);
        _lblMetrics.Dock = DockStyle.Fill;
        _lblMetrics.TextAlign = ContentAlignment.MiddleLeft;
        grid.Controls.Add(_lblMetrics, 0, 5);
        grid.SetColumnSpan(_lblMetrics, 2);

        box.Controls.Add(grid);
        return box;
    }

    private Control BuildLogsGroup()
    {
        var box = new GroupBox { Text = "Live Logs (Translations, Cross-Check, Merges, Edits & QA)", Dock = DockStyle.Fill, Padding = new Padding(8, 4, 8, 6) };
        var grid = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 1, RowCount = 2 };
        grid.RowStyles.Add(new RowStyle(SizeType.Absolute, 28));
        grid.RowStyles.Add(new RowStyle(SizeType.Percent, 100));

        var bar = new FlowLayoutPanel
        {
            Dock = DockStyle.Fill,
            FlowDirection = FlowDirection.RightToLeft,
            WrapContents = false
        };

        var btnClear = new Button { Text = "Clear", Width = 60, Height = 23 };
        btnClear.Click += (_, _) => { _logHistory.Clear(); _rtbLogs.Clear(); };

        var btnCopy = new Button { Text = "Copy", Width = 60, Height = 23 };
        btnCopy.Click += (_, _) => { if (!string.IsNullOrEmpty(_rtbLogs.Text)) Clipboard.SetText(_rtbLogs.Text); };

        _chkAutoScroll.Text = "Auto-scroll";
        _chkAutoScroll.AutoSize = true;
        _chkAutoScroll.Checked = true;
        _chkAutoScroll.Margin = new Padding(8, 4, 4, 0);

        _cmbLogFilter.DropDownStyle = ComboBoxStyle.DropDownList;
        _cmbLogFilter.Width = 210;
        _cmbLogFilter.Margin = new Padding(6, 1, 6, 0);
        _cmbLogFilter.Items.AddRange(new object[]
        {
            "All Logs (Full Detail)",
            "Translations (T1 & T2)",
            "Cross-Check & Merge (Judge)",
            "Edits & Replacements",
            "Glossary & Knowledge Base",
            "QA, Warnings & Errors"
        });
        _cmbLogFilter.SelectedIndex = 0;
        _cmbLogFilter.SelectedIndexChanged += (_, _) => RebuildLogView();

        var lblFilter = new Label { Text = "Filter:", AutoSize = true, Margin = new Padding(8, 5, 2, 0) };

        bar.Controls.AddRange(new Control[] { btnClear, btnCopy, _chkAutoScroll, _cmbLogFilter, lblFilter });

        _rtbLogs.Dock = DockStyle.Fill;
        _rtbLogs.ReadOnly = true;
        _rtbLogs.BackColor = Color.White;
        _rtbLogs.ForeColor = Color.FromArgb(30, 30, 30);
        _rtbLogs.Font = new Font("Consolas", 8.5f);
        _rtbLogs.WordWrap = true;

        grid.Controls.Add(bar, 0, 0);
        grid.Controls.Add(_rtbLogs, 0, 1);
        box.Controls.Add(grid);
        return box;
    }

    private Control BuildOutputsGroup()
    {
        var box = new GroupBox { Text = "Output Files", Dock = DockStyle.Fill, Padding = new Padding(8, 4, 8, 6) };
        var grid = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 1, RowCount = 2 };
        grid.RowStyles.Add(new RowStyle(SizeType.Absolute, 30));
        grid.RowStyles.Add(new RowStyle(SizeType.Percent, 100));

        var bar = new FlowLayoutPanel
        {
            Dock = DockStyle.Fill,
            FlowDirection = FlowDirection.LeftToRight,
            WrapContents = false
        };

        _btnSaveAs.Text = "Save As (Download)...";
        _btnSaveAs.Width = 145;
        _btnSaveAs.Height = 25;
        _btnSaveAs.Enabled = false;
        _btnSaveAs.Click += (_, _) => DownloadSelectedOutput();

        _btnOpenFile.Text = "Open File";
        _btnOpenFile.Width = 82;
        _btnOpenFile.Height = 25;
        _btnOpenFile.Enabled = false;
        _btnOpenFile.Click += (_, _) => OpenSelectedOutput(folderOnly: false);

        _btnOpenFolder.Text = "Open Folder";
        _btnOpenFolder.Width = 92;
        _btnOpenFolder.Height = 25;
        _btnOpenFolder.Enabled = false;
        _btnOpenFolder.Click += (_, _) => OpenSelectedOutput(folderOnly: true);

        var btnRefresh = new Button { Text = "Refresh", Width = 70, Height = 25 };
        btnRefresh.Click += (_, _) => RefreshOutputList();

        bar.Controls.AddRange(new Control[] { _btnSaveAs, _btnOpenFile, _btnOpenFolder, btnRefresh });

        _lvOutputs.Dock = DockStyle.Fill;
        _lvOutputs.View = View.Details;
        _lvOutputs.FullRowSelect = true;
        _lvOutputs.MultiSelect = false;
        _lvOutputs.GridLines = true;
        _lvOutputs.Columns.Add("Type", 130);
        _lvOutputs.Columns.Add("File Name", 310);
        _lvOutputs.Columns.Add("Size", 80);
        _lvOutputs.Columns.Add("Modified", 130);
        _lvOutputs.Columns.Add("Path", 340);
        _lvOutputs.SelectedIndexChanged += (_, _) => UpdateOutputButtons();
        _lvOutputs.DoubleClick += (_, _) => OpenSelectedOutput(folderOnly: false);

        grid.Controls.Add(bar, 0, 0);
        grid.Controls.Add(_lvOutputs, 0, 1);
        box.Controls.Add(grid);
        return box;
    }

    // Active pipeline step indicator
    private static string StageDisplayName(string stageKey) => stageKey switch
    {
        "Glossary Mining" => "Glossary",
        "Translate (fidelity)" => "Translation 1 (Fidelity)",
        "Translate (literary)" => "Translation 2 (Literary)",
        "Translate (balanced)" => "Translation 3 (Balanced)",
        "Judge & Synthesize" => "Judge (Cross-Check & Merge)",
        "Editorial Pass" => "Editor (Polish & Replace)",
        _ => stageKey
    };

    private void BuildStepLabels(IEnumerable<string> stageKeys)
    {
        _stepStrip.SuspendLayout();
        _stepStrip.Controls.Clear();
        _stepLabels.Clear();

        int idx = 0;
        foreach (var key in stageKeys)
        {
            if (idx > 0)
            {
                _stepStrip.Controls.Add(new Label
                {
                    Text = ">",
                    AutoSize = true,
                    ForeColor = SystemColors.GrayText,
                    Margin = new Padding(3, 5, 3, 0)
                });
            }
            var lbl = new Label
            {
                Text = StageDisplayName(key),
                AutoSize = true,
                Padding = new Padding(6, 3, 6, 3),
                Margin = new Padding(0, 1, 0, 1),
                BackColor = Color.FromArgb(236, 238, 242),
                ForeColor = Color.FromArgb(90, 95, 105),
                BorderStyle = BorderStyle.FixedSingle
            };
            _stepStrip.Controls.Add(lbl);
            _stepLabels.Add((key, lbl));
            idx++;
        }
        _stepStrip.ResumeLayout();
    }

    private void SetStepState(string stageKey, string state)
    {
        foreach (var (key, lbl) in _stepLabels)
        {
            if (!string.Equals(key, stageKey, StringComparison.OrdinalIgnoreCase)) continue;
            var name = StageDisplayName(key);
            switch (state)
            {
                case "running":
                    lbl.Text = $"[RUNNING] {name}";
                    lbl.BackColor = Color.FromArgb(40, 120, 210);
                    lbl.ForeColor = Color.White;
                    lbl.Font = new Font("Segoe UI", 8.5f, FontStyle.Bold);
                    break;
                case "done":
                    lbl.Text = $"[DONE] {name}";
                    lbl.BackColor = Color.FromArgb(215, 240, 220);
                    lbl.ForeColor = Color.FromArgb(25, 105, 45);
                    lbl.Font = new Font("Segoe UI", 8.5f);
                    break;
                default:
                    lbl.Text = name;
                    lbl.BackColor = Color.FromArgb(236, 238, 242);
                    lbl.ForeColor = Color.FromArgb(90, 95, 105);
                    lbl.Font = new Font("Segoe UI", 8.5f);
                    break;
            }
        }
    }

    // Live hardware telemetry loop
    private void StartTelemetryLoop()
    {
        _telemetryTimer.Interval = 1500;
        _telemetryTimer.Tick += async (_, _) => await PollTelemetryAsync();
        _telemetryTimer.Start();
        _ = PollTelemetryAsync();
    }

    private async Task PollTelemetryAsync()
    {
        if (_telemetryBusy || IsDisposed) return;
        _telemetryBusy = true;
        try
        {
            var s = await Task.Run(() => _sysMon.Sample());
            if (IsDisposed) return;

            _lblRamText.Text = $"RAM: {s.RamUsedGb:F1} / {s.RamTotalGb:F1} GB ({s.RamPct:F0}%)";
            _barRam.Value = s.RamPct;
            _barRam.FillColor = s.RamPct >= 90 ? Color.FromArgb(200, 50, 50) : (s.RamPct >= 75 ? Color.FromArgb(205, 140, 20) : Color.FromArgb(40, 120, 210));

            _lblGpuText.Text = $"GPU: {s.GpuPct:F0}%";
            _barGpu.Value = s.GpuPct;
            _barGpu.FillColor = Color.FromArgb(46, 145, 72);

            var vramFree = Math.Max(0.0, s.VramTotalGb - s.VramUsedGb);
            _lblVramText.Text = $"VRAM: {s.VramUsedGb:F1} / {s.VramTotalGb:F1} GB ({vramFree:F1} GB free)";
            _barVram.Value = s.VramPct;
            _barVram.FillColor = vramFree < 1.5 ? Color.FromArgb(200, 50, 50) : (vramFree < 2.2 ? Color.FromArgb(205, 140, 20) : Color.FromArgb(110, 85, 185));

            _lblGpuName.Text = s.GpuName;
        }
        catch { }
        finally
        {
            _telemetryBusy = false;
        }
    }

    // Drag and drop + file selection
    private void DropPanel_Paint(object? sender, PaintEventArgs e)
    {
        var borderColor = _isDraggingOver ? Color.FromArgb(40, 120, 210) : (_selectedFile != null ? Color.FromArgb(46, 145, 72) : Color.FromArgb(165, 170, 178));
        using var pen = new Pen(borderColor, _isDraggingOver ? 2f : 1.5f) { DashStyle = DashStyle.Dash };
        e.Graphics.DrawRectangle(pen, 2, 2, _dropPanel.Width - 5, _dropPanel.Height - 5);
    }

    private void DropPanel_DragEnter(object? sender, DragEventArgs e)
    {
        if (e.Data?.GetDataPresent(DataFormats.FileDrop) == true &&
            e.Data.GetData(DataFormats.FileDrop) is string[] files &&
            files.Length > 0 && IsSupportedFile(files[0]))
        {
            e.Effect = DragDropEffects.Copy;
            _isDraggingOver = true;
            _dropPanel.Invalidate();
        }
        else
        {
            e.Effect = DragDropEffects.None;
        }
    }

    private async void DropPanel_DragDrop(object? sender, DragEventArgs e)
    {
        _isDraggingOver = false;
        _dropPanel.Invalidate();
        if (e.Data?.GetData(DataFormats.FileDrop) is string[] files && files.Length > 0 && IsSupportedFile(files[0]))
            await SelectInputFileAsync(files[0]);
    }

    private async void BrowseForInputFile()
    {
        if (_bridge.IsRunning) return;
        using var dlg = new OpenFileDialog
        {
            Title = "Select a Japanese Book or Document",
            Filter = "Supported Files (*.epub;*.pdf;*.txt;*.md)|*.epub;*.pdf;*.txt;*.md|All Files (*.*)|*.*"
        };
        var booksDir = Path.Combine(_bridge.RepoRoot, "books");
        if (Directory.Exists(booksDir)) dlg.InitialDirectory = booksDir;
        if (dlg.ShowDialog(this) == DialogResult.OK)
            await SelectInputFileAsync(dlg.FileName);
    }

    private async Task SelectInputFileAsync(string path)
    {
        _selectedFile = path;
        _lblDropTitle.Text = Path.GetFileName(path);
        _lblDropSub.Text = "Inspecting document...";
        _dropPanel.Invalidate();
        UpdateRunButtons();

        AppendLog("INFO", $"Selected file: {path}");
        try
        {
            var info = await _bridge.InspectFileAsync(path, _txtChapters.Text, _txtSkip.Text);
            if (info != null)
            {
                _lastInspectEstSec = info.EstMinutes > 0 ? info.EstMinutes * 60.0 : null;
                var est = info.EstMinutes >= 60 ? $"{info.EstMinutes / 60.0:F1} h" : $"{info.EstMinutes:F0} min";
                _lblDropSub.Text = $"{info.Title} | {info.Chapters} chapters | {info.Chunks} chunks | {info.Chars:N0} JP chars | Est: ~{est}";
                AppendLog("STAGE", $"Inspected '{info.Title}': {info.Chapters} chapters, {info.Blocks} sentences/units, {info.Chunks} chunks, {info.Chars:N0} JP chars (est ~{est}).");
                foreach (var ch in info.ChapterList.Take(20))
                    AppendLog("INFO", $"  Ch.{ch.Idx}: {ch.Title} ({ch.Chars:N0} chars)");
                if (info.ChapterList.Count > 20)
                    AppendLog("INFO", $"  ... +{info.ChapterList.Count - 20} more chapter(s)");
            }
            else
            {
                _lastInspectEstSec = null;
                _lblDropSub.Text = path;
            }
        }
        catch (Exception ex)
        {
            _lblDropSub.Text = path;
            AppendLog("WARNING", $"Inspect failed: {ex.Message}");
        }
    }

    private static bool IsSupportedFile(string path)
        => File.Exists(path) && SupportedExts.Contains(Path.GetExtension(path).ToLowerInvariant());

    private void LaunchBench()
    {
        if (_bridge.IsRunning) return;
        _barOverall.Value = 0;
        _barStage.Value = 0;
        _lblStage.Text = "Running GPU hardware validation (bench)...";
        _lblModel.Text = "";

        var now = DateTime.UtcNow;
        _jobActive = true;
        _jobCompletedOk = false;
        _jobPausedByBudget = false;
        _sessionBudgetSec = null;
        _jobStartedUtc = now;
        _stageStartedUtc = now;
        _finalTotalElapsedSec = 0;
        _lastStageDone = 0;
        _lastStageTotal = 0;
        _lastTps = 0;
        _lastStageEtaSec = null;
        _lastTotalEtaSec = null;
        _clockTimer.Start();
        UpdateTimingLabels();

        try
        {
            _bridge.StartBench();
            UpdateRunButtons();
        }
        catch (Exception ex)
        {
            _jobActive = false;
            _clockTimer.Stop();
            AppendLog("ERROR", ex.Message);
        }
    }

    // Job launch & IPC events
    private void LaunchJob(bool glossaryOnly)
    {
        if (string.IsNullOrEmpty(_selectedFile)) return;
        _barOverall.Value = 0;
        _barStage.Value = 0;
        _lblStage.Text = glossaryOnly ? "Starting glossary mining..." : "Starting translation...";
        _lblModel.Text = "";

        var now = DateTime.UtcNow;
        double maxHours = glossaryOnly ? 0.0 : ParseTimeLimitHours(_cmbTimeLimit.Text);
        _jobActive = true;
        _jobCompletedOk = false;
        _jobPausedByBudget = false;
        _sessionBudgetSec = maxHours > 0 ? maxHours * 3600.0 : null;
        _jobStartedUtc = now;
        _stageStartedUtc = now;
        _finalTotalElapsedSec = 0;
        _lastStageDone = 0;
        _lastStageTotal = 0;
        _lastTps = 0;
        _lastStageEtaSec = null;
        _lastTotalEtaSec = glossaryOnly ? null : _lastInspectEstSec;
        _lastTotalEtaAtUtc = now;
        _clockTimer.Start();
        UpdateTimingLabels();

        string? glossaryArg = null;
        if (_cmbGlossary.SelectedItem is GlossaryChoice gc)
            glossaryArg = gc.ArgValue;

        int maxGpuPct = _cmbGpuCap.SelectedItem is GpuCapChoice cap ? cap.Pct : 80;

        try
        {
            _bridge.StartTranslation(
                _selectedFile,
                _txtChapters.Text,
                _txtSkip.Text,
                glossaryArg,
                _chkBilingual.Checked,
                glossaryOnly,
                _chkFresh.Checked,
                maxGpuPct,
                maxHours
            );
            UpdateRunButtons();
        }
        catch (Exception ex)
        {
            _jobActive = false;
            _clockTimer.Stop();
            AppendLog("ERROR", ex.Message);
        }
    }

    private void UpdateTimingLabels()
    {
        if (IsDisposed) return;

        var now = DateTime.UtcNow;
        double totalElapsed = _jobActive && _jobStartedUtc.HasValue
            ? Math.Max(0, (now - _jobStartedUtc.Value).TotalSeconds)
            : _finalTotalElapsedSec;

        string totalEtaDisplay;
        if (_jobPausedByBudget && !_jobActive)
        {
            _lblTotalTime.Text = $"Total Elapsed: {FormatDuration(totalElapsed)}  |  Session Paused (Time Limit Reached — Ready to Resume)";
        }
        else if (_jobActive && _sessionBudgetSec.HasValue && _sessionBudgetSec.Value > 0)
        {
            var sessionRem = Math.Max(0.0, _sessionBudgetSec.Value - totalElapsed);
            var stopLocal = DateTime.Now.AddSeconds(sessionRem);
            string bookEta = "-";
            if (_lastTotalEtaSec.HasValue)
            {
                var since = (now - _lastTotalEtaAtUtc).TotalSeconds;
                var rem = Math.Max(1.0, _lastTotalEtaSec.Value - Math.Max(0.0, since));
                bookEta = FormatDuration(rem);
            }
            _lblTotalTime.Text = $"Total Elapsed: {FormatDuration(totalElapsed)}  |  Session Left: {FormatDuration(sessionRem)} (stops ~{stopLocal:HH:mm})  |  Full Book ETA: {bookEta}";
        }
        else
        {
            if (_jobCompletedOk && !_jobActive)
            {
                totalEtaDisplay = "00:00 (Done)";
            }
            else if (_jobActive && _lastTotalEtaSec.HasValue)
            {
                var since = (now - _lastTotalEtaAtUtc).TotalSeconds;
                var rem = Math.Max(1.0, _lastTotalEtaSec.Value - Math.Max(0.0, since));
                var finishLocal = DateTime.Now.AddSeconds(rem);
                totalEtaDisplay = $"{FormatDuration(rem)} (est. done ~{finishLocal:HH:mm})";
            }
            else
            {
                totalEtaDisplay = "-";
            }

            _lblTotalTime.Text = $"Total Elapsed: {FormatDuration(totalElapsed)}  |  Expected Until Done: {totalEtaDisplay}";
        }

        double stageElapsed = _jobActive && _stageStartedUtc.HasValue
            ? Math.Max(0, (now - _stageStartedUtc.Value).TotalSeconds)
            : 0;
        string stageEtaStr;
        if (_jobCompletedOk && !_jobActive)
        {
            stageEtaStr = "00:00";
        }
        else if (_jobActive && _lastStageEtaSec.HasValue)
        {
            var since = (now - _lastStageEtaAtUtc).TotalSeconds;
            var rem = Math.Max(0.0, _lastStageEtaSec.Value - Math.Max(0.0, since));
            stageEtaStr = FormatDuration(rem);
        }
        else
        {
            stageEtaStr = "-";
        }

        var speedStr = _lastTps > 0 ? $"{_lastTps:F1} tok/s" : "-";
        _lblMetrics.Text = $"Stage Chunks: {_lastStageDone} / {_lastStageTotal}  |  Speed: {speedStr}  |  Stage Elapsed: {FormatDuration(stageElapsed)}  |  Stage ETA: {stageEtaStr}";
    }

    private void HandleEvent(PipelineEvent evt)
    {
        var d = evt.Data;
        var now = DateTime.UtcNow;
        switch (evt.Type)
        {
            case "plan":
            {
                if (d.TryGetProperty("stages", out var stArr) && stArr.ValueKind == JsonValueKind.Array)
                {
                    var list = new List<string>();
                    foreach (var el in stArr.EnumerateArray())
                    {
                        var s = el.GetString();
                        if (!string.IsNullOrEmpty(s)) list.Add(s);
                    }
                    if (list.Count > 0) BuildStepLabels(list);
                }
                var estTot = GetNullableDbl(d, "est_total_s");
                if (estTot.HasValue)
                {
                    _lastTotalEtaSec = estTot.Value;
                    _lastTotalEtaAtUtc = now;
                }
                UpdateTimingLabels();
                break;
            }
            case "project":
            {
                AppendLog("STAGE", $"Project '{GetStr(d, "name")}': {GetInt(d, "chapters")} chapters, {GetInt(d, "chunks")} chunks, {GetInt(d, "chars"):N0} JP chars.");
                break;
            }
            case "budget":
            {
                var lim = GetNullableDbl(d, "limit_s");
                _sessionBudgetSec = (lim.HasValue && lim.Value > 0) ? lim.Value : null;
                UpdateTimingLabels();
                break;
            }
            case "model":
            {
                var action = GetStr(d, "action");
                var tag = GetStr(d, "tag");
                if (action == "load")
                {
                    var vram = GetDbl(d, "vram_gb");
                    var tot = GetDbl(d, "total_gb");
                    var pct = GetDbl(d, "gpu_pct");
                    var ctx = GetInt(d, "num_ctx");
                    _lblModel.Text = $"Model: {tag} ({vram:F1}/{tot:F1} GiB, {pct:F0}% GPU, ctx {ctx})";
                    AppendLog("INFO", $"Loaded {tag} ({vram:F1}/{tot:F1} GiB, {pct:F0}% GPU, num_ctx={ctx}).");
                }
                else
                {
                    _lblModel.Text = "";
                }
                break;
            }
            case "stage_start":
            {
                var idx = GetInt(d, "stage_index");
                var stot = GetInt(d, "stage_total");
                var label = GetStr(d, "label");
                var total = GetInt(d, "total");
                var done = GetInt(d, "done");
                SetStepState(label, "running");
                _lblStage.Text = $"Stage {idx}/{stot}: {StageDisplayName(label)}";
                _barStage.Value = total > 0 ? done * 100.0 / total : 0;
                _barOverall.Value = GetDbl(d, "overall_pct");
                _stageStartedUtc = now;
                _lastStageDone = done;
                _lastStageTotal = total;
                _lastStageEtaSec = null;
                var totEta = GetNullableDbl(d, "total_eta_s");
                if (totEta.HasValue)
                {
                    _lastTotalEtaSec = totEta.Value;
                    _lastTotalEtaAtUtc = now;
                }
                UpdateTimingLabels();
                AppendLog("STAGE", $"Stage {idx}/{stot}: {StageDisplayName(label)} ({done}/{total})");
                break;
            }
            case "progress":
            {
                var done = GetInt(d, "done");
                var total = GetInt(d, "total");
                var stagePct = GetDbl(d, "stage_pct");
                var overallPct = GetDbl(d, "overall_pct");
                var tps = GetDbl(d, "tps");
                var stageElapsed = GetDbl(d, "elapsed_s");
                var stageEta = GetNullableDbl(d, "eta_s");
                var totalEta = GetNullableDbl(d, "total_eta_s");

                _barStage.Value = stagePct;
                _barOverall.Value = overallPct;
                _lastStageDone = done;
                _lastStageTotal = total;
                _lastTps = tps;
                _stageStartedUtc = now.AddSeconds(-Math.Max(0, stageElapsed));
                if (stageEta.HasValue)
                {
                    _lastStageEtaSec = stageEta.Value;
                    _lastStageEtaAtUtc = now;
                }
                if (totalEta.HasValue)
                {
                    _lastTotalEtaSec = totalEta.Value;
                    _lastTotalEtaAtUtc = now;
                }
                UpdateTimingLabels();
                break;
            }
            case "stage_skip":
            {
                var label = GetStr(d, "label");
                SetStepState(label, "done");
                _barOverall.Value = GetDbl(d, "overall_pct");
                AppendLog("INFO", $"Skipped completed stage: {StageDisplayName(label)}");
                break;
            }
            case "stage_done":
            {
                var label = GetStr(d, "label");
                SetStepState(label, "done");
                _barStage.Value = 100;
                _barOverall.Value = GetDbl(d, "overall_pct");
                var totalEta = GetNullableDbl(d, "total_eta_s");
                if (totalEta.HasValue)
                {
                    _lastTotalEtaSec = totalEta.Value;
                    _lastTotalEtaAtUtc = now;
                }
                UpdateTimingLabels();
                AppendLog("STAGE", $"Finished stage: {StageDisplayName(label)}");
                break;
            }
            case "output":
            {
                var path = GetStr(d, "path");
                var kind = GetStr(d, "kind");
                var label = GetStr(d, "label");
                AddOrUpdateOutputItem(kind, path);
                AppendLog("SUCCESS", $"Output ready: {label} -> {path}");
                break;
            }
            case "log":
            {
                AppendLog(GetStr(d, "level", "INFO"), GetStr(d, "msg"));
                break;
            }
            case "error":
            {
                AppendLog("ERROR", GetStr(d, "msg"));
                break;
            }
            case "done":
            {
                var ok = d.TryGetProperty("ok", out var okEl) && okEl.GetBoolean();
                var paused = GetStr(d, "paused");
                if (_jobStartedUtc.HasValue)
                    _finalTotalElapsedSec = Math.Max(0, (now - _jobStartedUtc.Value).TotalSeconds);
                _jobActive = false;
                _clockTimer.Stop();
                if (ok && paused == "time_budget")
                {
                    _jobCompletedOk = false;
                    _jobPausedByBudget = true;
                    _lblStage.Text = "Paused (Time Limit Reached) — Progress Saved (Click Start to Resume)";
                    AppendLog("SUCCESS", $"Time budget reached after {FormatDuration(_finalTotalElapsedSec)}. All completed chunks & learned knowledge are saved — click 'Start Translation' anytime to resume right where you left off.");
                }
                else if (ok)
                {
                    _jobCompletedOk = true;
                    _jobPausedByBudget = false;
                    _barOverall.Value = 100;
                    _barStage.Value = 100;
                    _lblStage.Text = "Completed";
                    AppendLog("SUCCESS", $"Translation finished in {FormatDuration(_finalTotalElapsedSec)}.");
                }
                else
                {
                    _jobPausedByBudget = false;
                    _lblStage.Text = "Stopped with errors";
                }
                UpdateTimingLabels();
                RefreshOutputList();
                break;
            }
        }
    }

    private void HandleProcessExited(int exitCode)
    {
        if (_jobActive && _jobStartedUtc.HasValue)
            _finalTotalElapsedSec = Math.Max(0, (DateTime.UtcNow - _jobStartedUtc.Value).TotalSeconds);
        _jobActive = false;
        _clockTimer.Stop();
        UpdateTimingLabels();
        UpdateRunButtons();
        _lblModel.Text = "";
        if (exitCode != 0)
        {
            _lblStage.Text = $"Stopped (exit code {exitCode}) - checkpoint saved";
            AppendLog("WARNING", $"Process exited with code {exitCode}. Completed chunks are saved and will resume next time.");
        }
        RefreshOutputList();
    }

    // Outputs & Download
    private void RefreshOutputList()
    {
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (ListViewItem item in _lvOutputs.Items)
            if (item.Tag is string p && File.Exists(p)) seen.Add(p);

        var outDir = Path.Combine(_bridge.RepoRoot, "output");
        if (Directory.Exists(outDir))
        {
            var files = Directory.GetFiles(outDir, "*.docx")
                .Where(f => !f.EndsWith("_review.docx", StringComparison.OrdinalIgnoreCase))
                .Concat(Directory.GetFiles(outDir, "*_review.yaml"))
                .Concat(Directory.GetFiles(outDir, "*_review.json"))
                .OrderByDescending(File.GetLastWriteTime);
            foreach (var f in files)
            {
                if (!seen.Add(f)) continue;
                var kind = f.EndsWith("_review.yaml", StringComparison.OrdinalIgnoreCase) ? "review_yaml"
                    : f.EndsWith("_review.json", StringComparison.OrdinalIgnoreCase) ? "review_json"
                    : "docx";
                AddOrUpdateOutputItem(kind, f);
            }
        }
        var kbDir = Path.Combine(_bridge.RepoRoot, "data", "knowledge");
        if (Directory.Exists(kbDir))
        {
            foreach (var (name, kind) in new[] { ("phrase_memory.yaml", "kb_phrases"), ("learned_glossary.yaml", "kb_glossary") })
            {
                var p = Path.Combine(kbDir, name);
                if (File.Exists(p) && seen.Add(p))
                    AddOrUpdateOutputItem(kind, p);
            }
        }
        UpdateOutputButtons();
    }

    private void AddOrUpdateOutputItem(string kind, string fullPath)
    {
        if (!File.Exists(fullPath)) return;
        var fi = new FileInfo(fullPath);
        var typeLabel = kind switch
        {
            "docx" => "DOCX Manuscript",
            "review_yaml" => "Review Trace (YAML)",
            "review_json" => "Review Trace (JSON)",
            "review_docx" => "Bilingual Review",
            "review_md" => "QA Report (MD)",
            "glossary" => "Glossary (YAML)",
            "kb_phrases" => "KB Phrase Memory",
            "kb_glossary" => "KB Learned Glossary",
            _ => "Output File"
        };

        foreach (ListViewItem existing in _lvOutputs.Items)
        {
            if (existing.Tag is string p && string.Equals(p, fullPath, StringComparison.OrdinalIgnoreCase))
            {
                existing.SubItems[2].Text = FormatBytes(fi.Length);
                existing.SubItems[3].Text = fi.LastWriteTime.ToString("yyyy-MM-dd HH:mm");
                return;
            }
        }

        var item = new ListViewItem(typeLabel) { Tag = fullPath };
        item.SubItems.Add(fi.Name);
        item.SubItems.Add(FormatBytes(fi.Length));
        item.SubItems.Add(fi.LastWriteTime.ToString("yyyy-MM-dd HH:mm"));
        item.SubItems.Add(fullPath);
        _lvOutputs.Items.Insert(0, item);
        item.Selected = true;
        UpdateOutputButtons();
    }

    private void DownloadSelectedOutput()
    {
        if (_lvOutputs.SelectedItems.Count == 0 || _lvOutputs.SelectedItems[0].Tag is not string src || !File.Exists(src))
            return;

        var ext = Path.GetExtension(src);
        using var dlg = new SaveFileDialog
        {
            Title = "Save File",
            FileName = Path.GetFileName(src),
            InitialDirectory = Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory),
            Filter = ext.Equals(".docx", StringComparison.OrdinalIgnoreCase)
                ? "Word Document (*.docx)|*.docx|All Files (*.*)|*.*"
                : $"File (*{ext})|*{ext}|All Files (*.*)|*.*"
        };

        if (dlg.ShowDialog(this) == DialogResult.OK)
        {
            try
            {
                File.Copy(src, dlg.FileName, overwrite: true);
                AppendLog("SUCCESS", $"Saved copy to: {dlg.FileName}");
            }
            catch (Exception ex)
            {
                AppendLog("ERROR", $"Save failed: {ex.Message}");
                MessageBox.Show($"Could not save file:\n{ex.Message}", "Save Error", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }
    }

    private void OpenSelectedOutput(bool folderOnly)
    {
        if (_lvOutputs.SelectedItems.Count == 0 || _lvOutputs.SelectedItems[0].Tag is not string path || !File.Exists(path))
            return;
        if (folderOnly)
            Process.Start(new ProcessStartInfo("explorer.exe", $"/select,\"{path}\"") { UseShellExecute = true });
        else
            OpenPath(path);
    }

    // Glossaries & Ollama check
    private sealed record GlossaryChoice(string Label, string? ArgValue)
    {
        public override string ToString() => Label;
    }

    private sealed record GpuCapChoice(string Label, int Pct)
    {
        public override string ToString() => Label;
    }

    private void LoadGlossaries()
    {
        _cmbGlossary.Items.Clear();
        _cmbGlossary.Items.Add(new GlossaryChoice("(From config.yaml)", null));
        _cmbGlossary.Items.Add(new GlossaryChoice("(None)", "none"));
        var gdir = Path.Combine(_bridge.RepoRoot, "data", "glossaries");
        if (Directory.Exists(gdir))
        {
            foreach (var f in Directory.GetFiles(gdir, "*.yaml").OrderBy(x => x))
                _cmbGlossary.Items.Add(new GlossaryChoice(Path.GetFileName(f), Path.GetRelativePath(_bridge.RepoRoot, f)));
        }
        _cmbGlossary.SelectedIndex = 0;
    }

    private async Task RefreshOllamaStatusAsync()
    {
        var (ok, info) = await _bridge.CheckOllamaAsync();
        _lblOllamaStatus.Text = ok ? $"{info} (Ready)" : $"Ollama: {info}";
        _lblOllamaStatus.ForeColor = ok ? Color.FromArgb(25, 115, 45) : Color.FromArgb(190, 40, 40);
    }

    // Logs
    private bool MatchesLogFilter(string normLevel) => _cmbLogFilter.SelectedIndex switch
    {
        1 => normLevel is "T1" or "T2" or "T3" or "STAGE" or "SUCCESS",
        2 => normLevel is "JUDGE" or "MERGE" or "QA" or "STAGE" or "SUCCESS",
        3 => normLevel is "EDIT" or "MERGE" or "QA" or "STAGE" or "SUCCESS",
        4 => normLevel is "GLOSSARY" or "KB" or "STAGE" or "SUCCESS",
        5 => normLevel is "QA" or "WARNING" or "ERROR" or "CRITICAL",
        _ => true
    };

    private void AppendLog(string level, string message)
    {
        var ts = DateTime.Now.ToString("HH:mm:ss");
        var norm = level.ToUpperInvariant();
        _logHistory.Add((ts, norm, message));
        if (_logHistory.Count > 15000) _logHistory.RemoveRange(0, 1000);
        if (!MatchesLogFilter(norm))
            return;
        WriteColoredLog(ts, norm, message);
        // Trim RichTextBox occasionally on very long books so UI stays snappy
        if (_rtbLogs.Lines.Length > 12000)
        {
            _rtbLogs.ReadOnly = false;
            var cutIdx = _rtbLogs.GetFirstCharIndexFromLine(2000);
            if (cutIdx > 0)
            {
                _rtbLogs.Select(0, cutIdx);
                _rtbLogs.SelectedText = "";
            }
            _rtbLogs.ReadOnly = true;
        }
    }

    private void RebuildLogView()
    {
        _rtbLogs.SuspendLayout();
        _rtbLogs.Clear();
        foreach (var (ts, lvl, msg) in _logHistory)
        {
            if (!MatchesLogFilter(lvl))
                continue;
            WriteColoredLog(ts, lvl, msg);
        }
        _rtbLogs.ResumeLayout();
    }

    private void WriteColoredLog(string ts, string lvl, string msg)
    {
        var color = lvl switch
        {
            "ERROR" or "CRITICAL" => Color.FromArgb(190, 35, 35),
            "WARNING" => Color.FromArgb(175, 100, 0),
            "QA" => Color.FromArgb(160, 100, 0),
            "SUCCESS" => Color.FromArgb(25, 115, 45),
            "STAGE" => Color.FromArgb(25, 90, 175),
            "GLOSSARY" => Color.FromArgb(15, 120, 130),
            "KB" => Color.FromArgb(0, 130, 95),
            "T1" => Color.FromArgb(0, 105, 145),
            "T2" => Color.FromArgb(95, 50, 165),
            "T3" => Color.FromArgb(45, 95, 145),
            "JUDGE" => Color.FromArgb(145, 30, 115),
            "MERGE" => Color.FromArgb(15, 120, 75),
            "EDIT" => Color.FromArgb(175, 80, 15),
            _ => Color.FromArgb(45, 45, 45)
        };
        _rtbLogs.SelectionStart = _rtbLogs.TextLength;
        _rtbLogs.SelectionLength = 0;
        _rtbLogs.SelectionColor = Color.Gray;
        _rtbLogs.AppendText($"[{ts}] ");
        _rtbLogs.SelectionColor = color;
        _rtbLogs.AppendText($"[{lvl}] {msg}{Environment.NewLine}");
        if (_chkAutoScroll.Checked)
        {
            _rtbLogs.SelectionStart = _rtbLogs.TextLength;
            _rtbLogs.ScrollToCaret();
        }
    }

    // Helpers
    private void UpdateRunButtons()
    {
        bool busy = _bridge.IsRunning;
        bool hasFile = !string.IsNullOrEmpty(_selectedFile);
        _btnStart.Enabled = hasFile && !busy;
        _btnGlossaryOnly.Enabled = hasFile && !busy;
        _btnBench.Enabled = !busy;
        _btnStop.Enabled = busy;
        _cmbTimeLimit.Enabled = !busy;
        _cmbGpuCap.Enabled = !busy;
        _txtChapters.Enabled = !busy;
        _txtSkip.Enabled = !busy;
        _cmbGlossary.Enabled = !busy;
        _chkBilingual.Enabled = !busy;
        _chkFresh.Enabled = !busy;
    }

    private void UpdateOutputButtons()
    {
        bool sel = _lvOutputs.SelectedItems.Count > 0;
        _btnSaveAs.Enabled = sel;
        _btnOpenFile.Enabled = sel;
        _btnOpenFolder.Enabled = sel;
    }

    private static void OpenPath(string path)
    {
        if (!File.Exists(path) && !Directory.Exists(path)) return;
        Process.Start(new ProcessStartInfo(path) { UseShellExecute = true });
    }

    private static string GetStr(JsonElement e, string key, string fallback = "")
        => e.TryGetProperty(key, out var p) && p.ValueKind == JsonValueKind.String ? p.GetString() ?? fallback : fallback;

    private static int GetInt(JsonElement e, string key)
        => e.TryGetProperty(key, out var p) && p.ValueKind == JsonValueKind.Number ? p.GetInt32() : 0;

    private static double GetDbl(JsonElement e, string key)
        => e.TryGetProperty(key, out var p) && p.ValueKind == JsonValueKind.Number ? p.GetDouble() : 0.0;

    private static double? GetNullableDbl(JsonElement e, string key)
        => e.TryGetProperty(key, out var p) && p.ValueKind == JsonValueKind.Number ? p.GetDouble() : null;

    private double ParseTimeLimitHours(string raw)
    {
        var s = (raw ?? "").Trim().ToLowerInvariant();
        if (string.IsNullOrEmpty(s) || s.StartsWith("unlim") || s == "none" || s == "0" || s == "0h")
            return 0.0;
        var m = Regex.Match(s, @"^(\d+(?:[.,]\d+)?)\s*(m|min|mins|minute|minutes|h|hr|hrs|hour|hours)?");
        if (m.Success && double.TryParse(m.Groups[1].Value.Replace(',', '.'), NumberStyles.Float, CultureInfo.InvariantCulture, out var val) && val > 0)
        {
            var unit = m.Groups[2].Value;
            if (unit.StartsWith("m"))
                return val / 60.0;
            return val;
        }
        AppendLog("WARNING", $"Could not parse Time Limit '{raw}' — running without a time limit.");
        return 0.0;
    }

    private static string FormatDuration(double seconds)
    {
        var ts = TimeSpan.FromSeconds(Math.Max(0, seconds));
        return ts.TotalHours >= 1 ? $"{(int)ts.TotalHours:D2}:{ts.Minutes:D2}:{ts.Seconds:D2}" : $"{ts.Minutes:D2}:{ts.Seconds:D2}";
    }

    private static string FormatBytes(long bytes) => bytes switch
    {
        >= 1024 * 1024 => $"{bytes / (1024.0 * 1024.0):F2} MB",
        >= 1024 => $"{bytes / 1024.0:F1} KB",
        _ => $"{bytes} B"
    };
}
