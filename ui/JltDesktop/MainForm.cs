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
        Height = 19;
        MinimumSize = new Size(40, 18);
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        var g = e.Graphics;
        var rect = new Rectangle(0, 0, Math.Max(1, Width - 1), Math.Max(1, Height - 1));

        using (var bg = new SolidBrush(Color.FromArgb(232, 234, 237)))
            g.FillRectangle(bg, rect);

        int fillW = (int)Math.Round(Math.Max(0, Width - 2) * (_value / 100.0));
        if (fillW > 0)
        {
            using var fg = new SolidBrush(FillColor);
            g.FillRectangle(fg, 1, 1, fillW, Math.Max(1, Height - 2));
        }

        using var border = new Pen(Color.FromArgb(180, 185, 192));
        g.DrawRectangle(border, rect);

        var text = $"{_value:F1}%";
        var textColor = _value >= 52 ? Color.White : Color.FromArgb(30, 30, 30);
        TextRenderer.DrawText(g, text, Font, rect, textColor,
            TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.SingleLine);
    }
}

public sealed class MainForm : Form
{
    private static readonly string[] SupportedExts = [".epub", ".pdf", ".txt", ".md"];
    private static readonly string[] DefaultPipelineStages =
    [
        "Glossary Mining",
        "Translate (fidelity)",
        "Translate (literary)",
        "Translate (balanced)",
        "Judge & Synthesize",
        "Editorial Pass"
    ];

    private readonly PythonBridge _bridge;
    private readonly SystemMonitor _sysMon = new();
    private readonly System.Windows.Forms.Timer _telemetryTimer = new();
    private readonly System.Windows.Forms.Timer _clockTimer = new();
    private readonly ToolTip _toolTip = new();
    private bool _telemetryBusy;
    private readonly List<(string Time, string Level, string Msg)> _logHistory = new();
    private readonly string _logsDir;
    private string? _sessionLogPath;
    private StreamWriter? _sessionLogWriter;
    private StreamWriter? _latestLogWriter;
    private readonly object _logFileLock = new();
    private string? _selectedFile;
    private bool _isDraggingOver;

    // Responsive layout state
    private Panel _container = null!;
    private Panel _topHost = null!;
    private Panel _pnlTopBar = null!;
    private FlowLayoutPanel _topRightFlow = null!;
    private GroupBox _grpTelemetry = null!;
    private GroupBox _grpInput = null!;
    private FlowLayoutPanel _inputBarFlow = null!;
    private GroupBox _grpProgress = null!;
    private readonly SplitContainer _splitMain = new();
    private GroupBox _grpOutputs = null!;
    private GroupBox _grpLogs = null!;
    private double _splitRatio = 0.54;
    private bool _updatingSplitter;
    private bool _updatingColumns;
    private bool _relayoutGuard;

    // Cached fonts (avoid GDI handle leaks on repaint/state change)
    private readonly Font _fontNormal = new("Segoe UI", 9f);
    private readonly Font _fontBold = new("Segoe UI", 9f, FontStyle.Bold);
    private readonly Font _fontSmall = new("Segoe UI", 8.5f);
    private readonly Font _fontSmallBold = new("Segoe UI", 8.5f, FontStyle.Bold);
    private readonly Font _fontDropTitle = new("Segoe UI", 9.5f, FontStyle.Bold);
    private readonly Font _fontStartBtn = new("Segoe UI", 9.5f, FontStyle.Bold);
    private readonly Font _fontMonoBold = new("Consolas", 8.75f, FontStyle.Bold);
    private readonly Font _fontMono = new("Consolas", 8.5f);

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

    // Live learning state (this pass + local KB totals)
    private int _passBookTerms;
    private int _passMinedTerms;
    private int _passKbTermsAdded;
    private int _passKbTermsRefined;
    private int _passKbTermsVerified;
    private int _passKbPhrasesAdded;
    private int _passKbPhrasesRefined;
    private int _passKbPhrasesVerified;
    private bool _passKbCommitted;
    private int _kbTotalTerms;
    private int _kbTotalPhrases;

    // Header & Telemetry
    private readonly Label _lblOllamaStatus = new();
    private readonly Label _lblCpuText = new();
    private readonly SimpleBar _barCpu = new();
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
    private readonly Label _lblLearned = new();

    // Logs
    private readonly RichTextBox _rtbLogs = new();
    private readonly ComboBox _cmbLogFilter = new();
    private readonly CheckBox _chkAutoScroll = new();

    // Outputs
    private readonly ListView _lvOutputs = new();
    private readonly Button _btnSaveAs = new();
    private readonly Button _btnOpenFile = new();
    private readonly Button _btnOpenFolder = new();

    public MainForm(string repoRoot, bool enableFileLogging = true)
    {
        _bridge = new PythonBridge(repoRoot);
        _logsDir = Path.Combine(repoRoot, "logs");
        if (enableFileLogging)
            InitSessionLogFiles();
        _bridge.OnEvent += evt => BeginInvoke(() => HandleEvent(evt));
        _bridge.OnLog += (lvl, msg) => BeginInvoke(() => AppendLog(lvl, msg));
        _bridge.OnExited += code => BeginInvoke(() => HandleProcessExited(code));

        AutoScaleMode = AutoScaleMode.Dpi;
        DoubleBuffered = true;
        Text = "JP-EN Book Translator";
        Font = _fontNormal;
        StartPosition = FormStartPosition.CenterScreen;

        var wa = Screen.FromPoint(Cursor.Position).WorkingArea;
        int minW = Math.Min(780, Math.Max(640, wa.Width - 20));
        int minH = Math.Min(580, Math.Max(500, wa.Height - 20));
        int initW = Math.Min(1100, Math.Max(minW, wa.Width - 40));
        int initH = Math.Min(820, Math.Max(minH, wa.Height - 40));
        MinimumSize = new Size(minW, minH);
        Size = new Size(initW, initH);

        var appIcon = LoadAppIcon(repoRoot);
        if (appIcon != null) Icon = appIcon;

        _clockTimer.Interval = 1000;
        _clockTimer.Tick += (_, _) => UpdateTimingLabels();

        SuspendLayout();
        BuildLayout();
        ResumeLayout(true);

        LoadGlossaries();
        LoadInitialKnowledgeCounts();
        UpdateLearnedLabel();
        UpdateRunButtons();
        UpdateOutputButtons();

        SizeChanged += (_, _) => OnFormResized();
        DpiChanged += (_, _) => BeginInvoke(OnFormResized);

        Shown += async (_, _) =>
        {
            OnFormResized();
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
        FormClosed += (_, _) =>
        {
            CloseSessionLogFiles();
            _toolTip.Dispose();
            _fontNormal.Dispose();
            _fontBold.Dispose();
            _fontSmall.Dispose();
            _fontSmallBold.Dispose();
            _fontDropTitle.Dispose();
            _fontStartBtn.Dispose();
            _fontMonoBold.Dispose();
            _fontMono.Dispose();
        };
    }

    private void InitSessionLogFiles()
    {
        try
        {
            Directory.CreateDirectory(_logsDir);
            var stamp = DateTime.Now.ToString("yyyyMMdd_HHmmss");
            _sessionLogPath = Path.Combine(_logsDir, $"gui_{stamp}.log");
            var latestPath = Path.Combine(_logsDir, "latest_gui.log");

            var utf8 = new System.Text.UTF8Encoding(encoderShouldEmitUTF8Identifier: false);
            _sessionLogWriter = new StreamWriter(
                new FileStream(_sessionLogPath, FileMode.Create, FileAccess.Write, FileShare.ReadWrite), utf8)
            { AutoFlush = true };
            _latestLogWriter = new StreamWriter(
                new FileStream(latestPath, FileMode.Create, FileAccess.Write, FileShare.ReadWrite), utf8)
            { AutoFlush = true };

            var header = $"=== JP-EN Book Translator GUI Session started {DateTime.Now:yyyy-MM-dd HH:mm:ss} ===";
            _sessionLogWriter.WriteLine(header);
            _latestLogWriter.WriteLine(header);

            // Keep the 30 most recent GUI session logs so logs/ stays tidy.
            foreach (var old in Directory.GetFiles(_logsDir, "gui_*.log").OrderByDescending(f => f).Skip(30))
            {
                try { File.Delete(old); } catch { }
            }
        }
        catch { }
    }

    private void CloseSessionLogFiles()
    {
        lock (_logFileLock)
        {
            try { _sessionLogWriter?.Dispose(); } catch { }
            try { _latestLogWriter?.Dispose(); } catch { }
            _sessionLogWriter = null;
            _latestLogWriter = null;
        }
    }

    private void WriteLogToFiles(string fullTimestamp, string normLevel, string message)
    {
        if (_sessionLogWriter == null && _latestLogWriter == null) return;
        var line = $"[{fullTimestamp}] [{normLevel}] {message}";
        lock (_logFileLock)
        {
            try { _sessionLogWriter?.WriteLine(line); } catch { }
            try { _latestLogWriter?.WriteLine(line); } catch { }
        }
    }

    private int S(int px96) => (int)Math.Round(px96 * (DeviceDpi / 96.0));

    private void OnFormResized()
    {
        if (IsDisposed || WindowState == FormWindowState.Minimized || _relayoutGuard || _container == null) return;
        _relayoutGuard = true;
        try
        {
            _container.SuspendLayout();
            LayoutTopSections();
            _container.ResumeLayout(true);
            ApplySplitRatio();
            ResizeOutputColumns();
        }
        finally
        {
            _relayoutGuard = false;
        }
    }

    private static int MeasureFlowHeight(FlowLayoutPanel flow, int availableWidth)
    {
        if (availableWidth <= 40 || flow.Controls.Count == 0)
            return Math.Max(26, flow.Height);
        // Simulate left-to-right wrapping cleanly without triggering WinForms AutoSize recursion.
        int x = flow.Padding.Left;
        int y = flow.Padding.Top;
        int rowH = 0;
        int maxW = Math.Max(100, availableWidth - flow.Padding.Right);
        foreach (Control c in flow.Controls)
        {
            if (!c.Visible) continue;
            int cw = c.Width + c.Margin.Horizontal;
            int ch = c.Height + c.Margin.Vertical;
            if (x > flow.Padding.Left && x + cw > maxW)
            {
                y += rowH;
                x = flow.Padding.Left;
                rowH = 0;
            }
            x += cw;
            if (ch > rowH) rowH = ch;
        }
        return Math.Max(26, y + rowH + flow.Padding.Bottom + 2);
    }

    private void LayoutTopSections()
    {
        int availTotalH = Math.Max(200, _container.ClientSize.Height - _container.Padding.Vertical);
        int contentW = Math.Max(300, _container.ClientSize.Width - _container.Padding.Horizontal);
        int groupInnerW = Math.Max(260, contentW - S(18));
        int gbHeader = TextRenderer.MeasureText("Ag", _fontNormal).Height + S(6);
        int lineH = TextRenderer.MeasureText("Ag", _fontNormal).Height;
        int monoH = TextRenderer.MeasureText("Ag", _fontMono).Height;
        bool tightH = ClientSize.Height < S(650);
        int barH = Math.Max(tightH ? S(16) : S(18), lineH + 2);

        // 1. Top Bar (Ollama status on left + wrapping action bar on right)
        int statusW = _lblOllamaStatus.PreferredWidth + S(10);
        int rightAvail = Math.Max(220, contentW - statusW);
        int topFlowH = MeasureFlowHeight(_topRightFlow, rightAvail);
        _pnlTopBar.Height = Math.Max(S(28), topFlowH + S(2));

        // 2. System Usage
        _barCpu.Height = barH;
        _barRam.Height = barH;
        _barGpu.Height = barH;
        _barVram.Height = barH;
        _grpTelemetry.Height = gbHeader + lineH + barH + S(10);

        // 3. Input File (compact drop zone + wrapping options bar)
        int dropH = tightH ? S(34) : S(46);
        _dropPanel.Height = dropH;
        int inputFlowH = MeasureFlowHeight(_inputBarFlow, groupInnerW);
        _inputBarFlow.Height = inputFlowH;
        _grpInput.Height = gbHeader + dropH + inputFlowH + S(10);

        // 4. Translation Progress
        int stepH = MeasureFlowHeight(_stepStrip, groupInnerW);
        _stepStrip.Height = stepH;
        _barOverall.Height = barH;
        _barStage.Height = barH;
        _grpProgress.Height = gbHeader + stepH + (lineH + S(2)) + (barH + S(4)) * 2 + (monoH + S(2)) * 3 + S(8);

        // Always reserve generous space for Live Logs + Output Files so Outputs is NEVER cut off.
        int naturalTopH = _pnlTopBar.Height + _grpTelemetry.Height + _grpInput.Height + _grpProgress.Height;
        int minSplitH = Math.Min(S(240), Math.Max(S(215), (int)(availTotalH * 0.42)));
        int maxTopH = Math.Max(S(160), availTotalH - minSplitH);
        bool needScroll = naturalTopH > maxTopH;
        _topHost.AutoScroll = needScroll;
        _topHost.Height = Math.Min(naturalTopH, maxTopH);
    }

    private void ApplySplitRatio()
    {
        if (IsDisposed || _splitMain.IsDisposed) return;
        int avail = _splitMain.Height - _splitMain.SplitterWidth;
        if (avail <= 40) return;

        int min1 = Math.Min(S(90), avail / 3);
        int min2 = Math.Min(S(110), avail / 2);
        if (min1 + min2 >= avail)
        {
            min1 = Math.Max(20, avail / 2 - 4);
            min2 = Math.Max(20, avail - min1 - 4);
        }

        _updatingSplitter = true;
        try
        {
            int target = (int)Math.Round(avail * _splitRatio);
            int clamped = Math.Clamp(target, min1, Math.Max(min1, avail - min2));
            if (Math.Abs(_splitMain.SplitterDistance - clamped) > 1)
                _splitMain.SplitterDistance = clamped;
        }
        catch { }
        finally
        {
            _updatingSplitter = false;
        }
    }

    private void ResizeOutputColumns()
    {
        if (IsDisposed || _lvOutputs.IsDisposed || _updatingColumns || _lvOutputs.Columns.Count < 5)
            return;
        int avail = _lvOutputs.ClientSize.Width - 4;
        if (avail < 200) return;

        _updatingColumns = true;
        try
        {
            int wType = Math.Max(S(96), (int)(avail * 0.15));
            int wName = Math.Max(S(150), (int)(avail * 0.30));
            int wSize = Math.Max(S(64), (int)(avail * 0.09));
            int wMod = Math.Max(S(104), (int)(avail * 0.14));
            int wPath = Math.Max(S(110), avail - (wType + wName + wSize + wMod));

            // If window is very narrow, scale all columns proportionally so none overflow.
            int sum = wType + wName + wSize + wMod + wPath;
            if (sum > avail)
            {
                double k = (double)avail / sum;
                wType = (int)(wType * k);
                wName = (int)(wName * k);
                wSize = (int)(wSize * k);
                wMod = (int)(wMod * k);
                wPath = Math.Max(40, avail - (wType + wName + wSize + wMod));
            }

            _lvOutputs.Columns[0].Width = wType;
            _lvOutputs.Columns[1].Width = wName;
            _lvOutputs.Columns[2].Width = wSize;
            _lvOutputs.Columns[3].Width = wMod;
            _lvOutputs.Columns[4].Width = wPath;
        }
        finally
        {
            _updatingColumns = false;
        }
    }

    /// <summary>
    /// Programmatic layout sanity check used by `--test-layout` to verify zero clipping across window sizes.
    /// </summary>
    public List<string> VerifyLayout()
    {
        OnFormResized();
        var issues = new List<string>();
        var client = ClientRectangle;

        void CheckControlInside(string name, Control c, int minW = 20, int minH = 16)
        {
            var topLeft = PointToClient(c.PointToScreen(Point.Empty));
            var r = new Rectangle(topLeft, c.Size);
            if (r.Width < minW || r.Height < minH)
                issues.Add($"{name} too small: {r.Width}x{r.Height} (min {minW}x{minH})");
            if (r.Left < client.Left - 2 || r.Top < client.Top - 2 || r.Right > client.Right + 2 || r.Bottom > client.Bottom + 2)
                issues.Add($"{name} clipped outside form {client.Width}x{client.Height}: rect=({r.Left},{r.Top},{r.Right},{r.Bottom})");
        }

        CheckControlInside("TopBar/TimeLimit", _cmbTimeLimit, 50, 18);
        CheckControlInside("TopBar/GpuCap", _cmbGpuCap, 80, 18);
        CheckControlInside("Telemetry/CpuBar", _barCpu, 40, 14);
        CheckControlInside("Telemetry/RamBar", _barRam, 40, 14);
        CheckControlInside("Telemetry/GpuBar", _barGpu, 40, 14);
        CheckControlInside("Telemetry/VramBar", _barVram, 40, 14);
        CheckControlInside("Input/StartBtn", _btnStart, 110, 24);
        CheckControlInside("Input/StopBtn", _btnStop, 40, 20);
        if (_lblLearned.Width < 150 || _lblLearned.Height < 12)
            issues.Add($"Progress/LearnedLabel too small: {_lblLearned.Width}x{_lblLearned.Height}");
        CheckControlInside("LogsGroup", _grpLogs, 200, 75);
        CheckControlInside("LogsBox", _rtbLogs, 200, 36);
        CheckControlInside("OutputsGroup", _grpOutputs, 200, 90);
        CheckControlInside("OutputsList", _lvOutputs, 200, 48);
        CheckControlInside("Outputs/SaveAs", _btnSaveAs, 80, 20);
        CheckControlInside("Outputs/OpenFolder", _btnOpenFolder, 60, 20);

        int colSum = 0;
        foreach (ColumnHeader ch in _lvOutputs.Columns) colSum += ch.Width;
        if (colSum > _lvOutputs.ClientSize.Width + 6)
            issues.Add($"OutputsList columns overflow: sum={colSum} > clientWidth={_lvOutputs.ClientSize.Width}");
        if (_lvOutputs.Items.Count != 0)
            issues.Add($"OutputsList should start empty on fresh launch, found {_lvOutputs.Items.Count} item(s)");

        return issues;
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
        _container = new Panel
        {
            Dock = DockStyle.Fill,
            Padding = new Padding(6)
        };

        _splitMain.Dock = DockStyle.Fill;
        _splitMain.Orientation = Orientation.Horizontal;
        _splitMain.FixedPanel = FixedPanel.None;
        _splitMain.SplitterWidth = 6;
        _splitMain.Panel1MinSize = 25;
        _splitMain.Panel2MinSize = 25;
        _splitMain.BackColor = Color.FromArgb(208, 213, 220);
        _splitMain.Panel1.BackColor = SystemColors.Control;
        _splitMain.Panel2.BackColor = SystemColors.Control;
        _splitMain.Panel1.Padding = new Padding(0, 2, 0, 2);
        _splitMain.Panel2.Padding = new Padding(0, 2, 0, 0);
        _splitMain.SplitterMoved += (_, _) =>
        {
            if (_updatingSplitter) return;
            int avail = _splitMain.Height - _splitMain.SplitterWidth;
            if (avail > 60)
                _splitRatio = Math.Clamp((double)_splitMain.SplitterDistance / avail, 0.25, 0.78);
        };
        _splitMain.Resize += (_, _) => ApplySplitRatio();

        _grpLogs = (GroupBox)BuildLogsGroup();
        _grpOutputs = (GroupBox)BuildOutputsGroup();
        _splitMain.Panel1.Controls.Add(_grpLogs);
        _splitMain.Panel2.Controls.Add(_grpOutputs);

        _pnlTopBar = (Panel)BuildTopBar();
        _grpTelemetry = (GroupBox)BuildTelemetryGroup();
        _grpInput = (GroupBox)BuildInputGroup();
        _grpProgress = (GroupBox)BuildProgressGroup();

        _pnlTopBar.Dock = DockStyle.Top;
        _grpTelemetry.Dock = DockStyle.Top;
        _grpInput.Dock = DockStyle.Top;
        _grpProgress.Dock = DockStyle.Top;

        _topHost = new Panel
        {
            Dock = DockStyle.Top,
            AutoScroll = false
        };
        // Top-most docked control added last in WinForms z-order.
        _topHost.Controls.Add(_grpProgress);
        _topHost.Controls.Add(_grpInput);
        _topHost.Controls.Add(_grpTelemetry);
        _topHost.Controls.Add(_pnlTopBar);

        _container.Controls.Add(_splitMain);
        _container.Controls.Add(_topHost);

        Controls.Add(_container);
    }

    private Control BuildTopBar()
    {
        var panel = new Panel { Height = 32, Padding = new Padding(0, 0, 0, 2) };

        _lblOllamaStatus.Text = "Ollama: checking...";
        _lblOllamaStatus.AutoSize = true;
        _lblOllamaStatus.Font = _fontBold;
        _lblOllamaStatus.Dock = DockStyle.Left;
        _lblOllamaStatus.TextAlign = ContentAlignment.MiddleLeft;
        _lblOllamaStatus.Padding = new Padding(2, 0, 8, 0);

        _topRightFlow = new FlowLayoutPanel
        {
            Dock = DockStyle.Fill,
            FlowDirection = FlowDirection.RightToLeft,
            WrapContents = true,
            Padding = new Padding(0)
        };

        var lblLimit = new Label { Text = "Time:", AutoSize = true, Margin = new Padding(3, 6, 2, 2) };
        _cmbTimeLimit.DropDownStyle = ComboBoxStyle.DropDown;
        _cmbTimeLimit.Width = 78;
        _cmbTimeLimit.Margin = new Padding(1, 2, 5, 2);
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

        var lblCap = new Label { Text = "GPU:", AutoSize = true, Margin = new Padding(3, 6, 2, 2) };
        _cmbGpuCap.DropDownStyle = ComboBoxStyle.DropDownList;
        _cmbGpuCap.Width = 118;
        _cmbGpuCap.Margin = new Padding(1, 2, 5, 2);
        _cmbGpuCap.Items.AddRange(new object[]
        {
            new GpuCapChoice("65% (Ultra Smooth)", 65),
            new GpuCapChoice("80% (Balanced)", 80),
            new GpuCapChoice("90% (Fast)", 90),
            new GpuCapChoice("100% (Max Speed)", 100)
        });
        _cmbGpuCap.SelectedIndex = 1; // Default: 80% (leaves display & browser headroom)

        var btnCheck = new Button { Text = "Check Ollama", AutoSize = true, AutoSizeMode = AutoSizeMode.GrowAndShrink, Padding = new Padding(5, 1, 5, 1), Margin = new Padding(3, 1, 3, 2) };
        btnCheck.Click += async (_, _) => await RefreshOllamaStatusAsync();

        _btnBench.Text = "GPU Bench";
        _btnBench.AutoSize = true;
        _btnBench.AutoSizeMode = AutoSizeMode.GrowAndShrink;
        _btnBench.Padding = new Padding(5, 1, 5, 1);
        _btnBench.Margin = new Padding(3, 1, 3, 2);
        _btnBench.Click += (_, _) => LaunchBench();

        var btnConfig = new Button { Text = "config.yaml", AutoSize = true, AutoSizeMode = AutoSizeMode.GrowAndShrink, Padding = new Padding(5, 1, 5, 1), Margin = new Padding(3, 1, 0, 2) };
        btnConfig.Click += (_, _) => OpenPath(Path.Combine(_bridge.RepoRoot, "config.yaml"));

        // RightToLeft flow: rightmost controls first -> visual order: Time Limit | GPU Cap | Check Ollama | GPU Bench | config.yaml
        _topRightFlow.Controls.Add(btnConfig);
        _topRightFlow.Controls.Add(_btnBench);
        _topRightFlow.Controls.Add(btnCheck);
        _topRightFlow.Controls.Add(_cmbGpuCap);
        _topRightFlow.Controls.Add(lblCap);
        _topRightFlow.Controls.Add(_cmbTimeLimit);
        _topRightFlow.Controls.Add(lblLimit);

        // Fill first, then Left so Left claims its width cleanly.
        panel.Controls.Add(_topRightFlow);
        panel.Controls.Add(_lblOllamaStatus);
        return panel;
    }

    private Control BuildTelemetryGroup()
    {
        var box = new GroupBox { Text = "System Usage", Height = 64, Padding = new Padding(8, 2, 8, 5) };
        var grid = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 5, RowCount = 2 };
        grid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 16)); // CPU
        grid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 23)); // RAM
        grid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 16)); // GPU
        grid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 26)); // VRAM
        grid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 19)); // GPU Name
        grid.RowStyles.Add(new RowStyle(SizeType.Percent, 48));
        grid.RowStyles.Add(new RowStyle(SizeType.Percent, 52));

        _lblCpuText.Text = "CPU: -";
        _lblCpuText.Dock = DockStyle.Fill;
        _lblCpuText.AutoEllipsis = true;
        _lblRamText.Text = "RAM: -";
        _lblRamText.Dock = DockStyle.Fill;
        _lblRamText.AutoEllipsis = true;
        _lblGpuText.Text = "GPU: -";
        _lblGpuText.Dock = DockStyle.Fill;
        _lblGpuText.AutoEllipsis = true;
        _lblVramText.Text = "VRAM: -";
        _lblVramText.Dock = DockStyle.Fill;
        _lblVramText.AutoEllipsis = true;

        _lblGpuName.Text = "";
        _lblGpuName.Dock = DockStyle.Fill;
        _lblGpuName.ForeColor = SystemColors.GrayText;
        _lblGpuName.TextAlign = ContentAlignment.MiddleRight;
        _lblGpuName.AutoEllipsis = true;

        _barCpu.Dock = DockStyle.Fill;
        _barCpu.Font = _fontSmall;
        _barCpu.Margin = new Padding(0, 1, 8, 1);
        _barRam.Dock = DockStyle.Fill;
        _barRam.Font = _fontSmall;
        _barRam.Margin = new Padding(0, 1, 8, 1);
        _barGpu.Dock = DockStyle.Fill;
        _barGpu.Font = _fontSmall;
        _barGpu.Margin = new Padding(0, 1, 8, 1);
        _barVram.Dock = DockStyle.Fill;
        _barVram.Font = _fontSmall;
        _barVram.Margin = new Padding(0, 1, 8, 1);

        grid.Controls.Add(_lblCpuText, 0, 0);
        grid.Controls.Add(_lblRamText, 1, 0);
        grid.Controls.Add(_lblGpuText, 2, 0);
        grid.Controls.Add(_lblVramText, 3, 0);
        grid.Controls.Add(_lblGpuName, 4, 0);
        grid.SetRowSpan(_lblGpuName, 2);

        grid.Controls.Add(_barCpu, 0, 1);
        grid.Controls.Add(_barRam, 1, 1);
        grid.Controls.Add(_barGpu, 2, 1);
        grid.Controls.Add(_barVram, 3, 1);

        box.Controls.Add(grid);
        return box;
    }

    private Control BuildInputGroup()
    {
        var box = new GroupBox { Text = "Input File", Height = 112, Padding = new Padding(8, 2, 8, 5) };

        _dropPanel.Dock = DockStyle.Top;
        _dropPanel.Height = 50;
        _dropPanel.AllowDrop = true;
        _dropPanel.Cursor = Cursors.Hand;
        _dropPanel.BackColor = Color.White;
        _dropPanel.Paint += DropPanel_Paint;
        _dropPanel.DragEnter += DropPanel_DragEnter;
        _dropPanel.DragLeave += (_, _) => { _isDraggingOver = false; _dropPanel.Invalidate(); };
        _dropPanel.DragDrop += DropPanel_DragDrop;
        _dropPanel.Click += (_, _) => BrowseForInputFile();

        var dropLayout = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            ColumnCount = 1,
            RowCount = 2,
            BackColor = Color.Transparent,
            Padding = new Padding(8, 3, 8, 3)
        };
        dropLayout.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        dropLayout.RowStyles.Add(new RowStyle(SizeType.Percent, 55));
        dropLayout.RowStyles.Add(new RowStyle(SizeType.Percent, 45));
        dropLayout.Click += (_, _) => BrowseForInputFile();

        _lblDropTitle.Text = "Drop a Japanese .epub, .pdf, or .txt file here (or click to browse)";
        _lblDropTitle.Font = _fontDropTitle;
        _lblDropTitle.Dock = DockStyle.Fill;
        _lblDropTitle.TextAlign = ContentAlignment.BottomCenter;
        _lblDropTitle.AutoEllipsis = true;
        _lblDropTitle.Click += (_, _) => BrowseForInputFile();

        _lblDropSub.Text = "No file selected.";
        _lblDropSub.ForeColor = SystemColors.GrayText;
        _lblDropSub.Dock = DockStyle.Fill;
        _lblDropSub.TextAlign = ContentAlignment.TopCenter;
        _lblDropSub.AutoEllipsis = true;
        _lblDropSub.Click += (_, _) => BrowseForInputFile();

        dropLayout.Controls.Add(_lblDropTitle, 0, 0);
        dropLayout.Controls.Add(_lblDropSub, 0, 1);
        _dropPanel.Controls.Add(dropLayout);

        _inputBarFlow = new FlowLayoutPanel
        {
            Dock = DockStyle.Fill,
            FlowDirection = FlowDirection.LeftToRight,
            WrapContents = true,
            Padding = new Padding(0, 4, 0, 0)
        };

        var lblCh = new Label { Text = "Ch:", AutoSize = true, Margin = new Padding(0, 6, 3, 2) };
        _txtChapters.Width = 44;
        _txtChapters.PlaceholderText = "all";
        _txtChapters.Margin = new Padding(0, 2, 6, 2);

        var lblSkip = new Label { Text = "Skip:", AutoSize = true, Margin = new Padding(0, 6, 3, 2) };
        _txtSkip.Width = 42;
        _txtSkip.PlaceholderText = "1,2";
        _txtSkip.Margin = new Padding(0, 2, 6, 2);

        var lblGl = new Label { Text = "Glossary:", AutoSize = true, Margin = new Padding(0, 6, 3, 2) };
        _cmbGlossary.Width = 116;
        _cmbGlossary.DropDownStyle = ComboBoxStyle.DropDownList;
        _cmbGlossary.Margin = new Padding(0, 2, 5, 2);

        _chkBilingual.Text = "Review YAML";
        _chkBilingual.AutoSize = true;
        _chkBilingual.Checked = true;
        _chkBilingual.Margin = new Padding(0, 5, 5, 2);

        _chkFresh.Text = "Fresh";
        _chkFresh.AutoSize = true;
        _chkFresh.Margin = new Padding(0, 5, 8, 2);

        _btnStart.Text = "▶  Start Translation";
        _btnStart.Font = _fontStartBtn;
        _btnStart.AutoSize = true;
        _btnStart.AutoSizeMode = AutoSizeMode.GrowAndShrink;
        _btnStart.MinimumSize = new Size(146, 28);
        _btnStart.FlatStyle = FlatStyle.Flat;
        _btnStart.FlatAppearance.BorderSize = 1;
        _btnStart.FlatAppearance.MouseOverBackColor = Color.FromArgb(44, 214, 90);
        _btnStart.FlatAppearance.MouseDownBackColor = Color.FromArgb(22, 162, 62);
        _btnStart.Padding = new Padding(11, 2, 11, 2);
        _btnStart.Margin = new Padding(4, 0, 6, 2);
        _btnStart.Cursor = Cursors.Hand;
        _btnStart.Enabled = false;
        _btnStart.Click += (_, _) => LaunchJob(glossaryOnly: false);

        _btnGlossaryOnly.Text = "Mine Glossary";
        _btnGlossaryOnly.AutoSize = true;
        _btnGlossaryOnly.AutoSizeMode = AutoSizeMode.GrowAndShrink;
        _btnGlossaryOnly.Padding = new Padding(6, 2, 6, 2);
        _btnGlossaryOnly.Margin = new Padding(0, 2, 6, 2);
        _btnGlossaryOnly.Enabled = false;
        _btnGlossaryOnly.Click += (_, _) => LaunchJob(glossaryOnly: true);

        _btnStop.Text = "■  Stop";
        _btnStop.Font = _fontStartBtn;
        _btnStop.AutoSize = true;
        _btnStop.AutoSizeMode = AutoSizeMode.GrowAndShrink;
        _btnStop.MinimumSize = new Size(80, 28);
        _btnStop.FlatStyle = FlatStyle.Flat;
        _btnStop.FlatAppearance.BorderSize = 1;
        _btnStop.FlatAppearance.MouseOverBackColor = Color.FromArgb(242, 62, 62);
        _btnStop.FlatAppearance.MouseDownBackColor = Color.FromArgb(182, 28, 28);
        _btnStop.Padding = new Padding(10, 2, 10, 2);
        _btnStop.Margin = new Padding(0, 0, 0, 2);
        _btnStop.Cursor = Cursors.Hand;
        _btnStop.Enabled = false;
        _btnStop.Click += async (_, _) => await _bridge.StopAsync();

        _inputBarFlow.Controls.AddRange(new Control[]
        {
            lblCh, _txtChapters, lblSkip, _txtSkip, lblGl, _cmbGlossary, _chkBilingual, _chkFresh,
            _btnStart, _btnGlossaryOnly, _btnStop
        });

        // Fill first, then Top so DropPanel takes exact top height and Flow fills below it.
        box.Controls.Add(_inputBarFlow);
        box.Controls.Add(_dropPanel);
        return box;
    }

    private Control BuildProgressGroup()
    {
        var box = new GroupBox { Text = "Translation Progress", Height = 154, Padding = new Padding(8, 2, 8, 5) };

        _stepStrip.Dock = DockStyle.Top;
        _stepStrip.Height = 26;
        _stepStrip.AutoSize = false;
        _stepStrip.WrapContents = true;
        _stepStrip.FlowDirection = FlowDirection.LeftToRight;
        BuildStepLabels(DefaultPipelineStages);

        var grid = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 2, RowCount = 6 };
        grid.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
        grid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        grid.RowStyles.Add(new RowStyle(SizeType.Percent, 16)); // Status + Model
        grid.RowStyles.Add(new RowStyle(SizeType.Percent, 19)); // Overall bar
        grid.RowStyles.Add(new RowStyle(SizeType.Percent, 19)); // Stage bar
        grid.RowStyles.Add(new RowStyle(SizeType.Percent, 16)); // Total Elapsed & ETA / Budget
        grid.RowStyles.Add(new RowStyle(SizeType.Percent, 15)); // Stage metrics
        grid.RowStyles.Add(new RowStyle(SizeType.Percent, 15)); // Learned this pass + KB total

        var infoRow = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 2, RowCount = 1, Margin = new Padding(0) };
        infoRow.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 58));
        infoRow.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 42));
        infoRow.RowStyles.Add(new RowStyle(SizeType.Percent, 100));

        _lblStage.Text = "Status: Idle";
        _lblStage.Font = _fontBold;
        _lblStage.Dock = DockStyle.Fill;
        _lblStage.TextAlign = ContentAlignment.MiddleLeft;
        _lblStage.AutoEllipsis = true;

        _lblModel.Text = "";
        _lblModel.Dock = DockStyle.Fill;
        _lblModel.TextAlign = ContentAlignment.MiddleRight;
        _lblModel.AutoEllipsis = true;
        _lblModel.ForeColor = Color.FromArgb(30, 90, 170);
        infoRow.Controls.Add(_lblStage, 0, 0);
        infoRow.Controls.Add(_lblModel, 1, 0);
        grid.Controls.Add(infoRow, 0, 0);
        grid.SetColumnSpan(infoRow, 2);

        grid.Controls.Add(new Label { Text = "Overall:", AutoSize = true, Dock = DockStyle.Fill, TextAlign = ContentAlignment.MiddleLeft, Margin = new Padding(0, 1, 8, 1) }, 0, 1);
        _barOverall.Dock = DockStyle.Fill;
        _barOverall.Font = _fontSmall;
        _barOverall.FillColor = Color.FromArgb(46, 145, 72);
        _barOverall.Margin = new Padding(0, 2, 0, 2);
        grid.Controls.Add(_barOverall, 1, 1);

        grid.Controls.Add(new Label { Text = "Current Stage:", AutoSize = true, Dock = DockStyle.Fill, TextAlign = ContentAlignment.MiddleLeft, Margin = new Padding(0, 1, 8, 1) }, 0, 2);
        _barStage.Dock = DockStyle.Fill;
        _barStage.Font = _fontSmall;
        _barStage.FillColor = Color.FromArgb(40, 120, 210);
        _barStage.Margin = new Padding(0, 2, 0, 2);
        grid.Controls.Add(_barStage, 1, 2);

        _lblTotalTime.Text = "Total Elapsed: 00:00  |  Expected Until Done: -";
        _lblTotalTime.Font = _fontMonoBold;
        _lblTotalTime.ForeColor = Color.FromArgb(20, 75, 145);
        _lblTotalTime.Dock = DockStyle.Fill;
        _lblTotalTime.TextAlign = ContentAlignment.MiddleLeft;
        _lblTotalTime.AutoEllipsis = true;
        grid.Controls.Add(_lblTotalTime, 0, 3);
        grid.SetColumnSpan(_lblTotalTime, 2);

        _lblMetrics.Text = "Stage Chunks: 0 / 0  |  Speed: -  |  Stage Elapsed: 00:00  |  Stage ETA: -";
        _lblMetrics.Font = _fontMono;
        _lblMetrics.ForeColor = Color.FromArgb(65, 65, 70);
        _lblMetrics.Dock = DockStyle.Fill;
        _lblMetrics.TextAlign = ContentAlignment.MiddleLeft;
        _lblMetrics.AutoEllipsis = true;
        grid.Controls.Add(_lblMetrics, 0, 4);
        grid.SetColumnSpan(_lblMetrics, 2);

        _lblLearned.Text = "Learned This Pass: 0 terms, 0 phrases  |  KB Total: 0 terms, 0 phrases";
        _lblLearned.Font = _fontMono;
        _lblLearned.ForeColor = Color.FromArgb(30, 95, 60);
        _lblLearned.Dock = DockStyle.Fill;
        _lblLearned.TextAlign = ContentAlignment.MiddleLeft;
        _lblLearned.AutoEllipsis = true;
        grid.Controls.Add(_lblLearned, 0, 5);
        grid.SetColumnSpan(_lblLearned, 2);

        // Fill first, then Top so stepStrip stays cleanly at top.
        box.Controls.Add(grid);
        box.Controls.Add(_stepStrip);
        return box;
    }

    private Control BuildLogsGroup()
    {
        var box = new GroupBox { Text = "Live Logs (Translations, Cross-Check, Merges, Edits & QA)", Dock = DockStyle.Fill, Padding = new Padding(8, 2, 8, 5) };

        var bar = new FlowLayoutPanel
        {
            Dock = DockStyle.Top,
            Height = 28,
            FlowDirection = FlowDirection.RightToLeft,
            WrapContents = false,
            Padding = new Padding(0)
        };

        var btnOpenLogs = new Button { Text = "Open Logs", AutoSize = true, AutoSizeMode = AutoSizeMode.GrowAndShrink, Padding = new Padding(6, 0, 6, 0), Margin = new Padding(3, 1, 3, 1) };
        btnOpenLogs.Click += (_, _) =>
        {
            Directory.CreateDirectory(_logsDir);
            OpenPath(_logsDir);
        };

        var btnClear = new Button { Text = "Clear", AutoSize = true, AutoSizeMode = AutoSizeMode.GrowAndShrink, Padding = new Padding(6, 0, 6, 0), Margin = new Padding(3, 1, 0, 1) };
        btnClear.Click += (_, _) => { _logHistory.Clear(); _rtbLogs.Clear(); };

        var btnCopy = new Button { Text = "Copy", AutoSize = true, AutoSizeMode = AutoSizeMode.GrowAndShrink, Padding = new Padding(6, 0, 6, 0), Margin = new Padding(3, 1, 3, 1) };
        btnCopy.Click += (_, _) => { if (!string.IsNullOrEmpty(_rtbLogs.Text)) Clipboard.SetText(_rtbLogs.Text); };

        _chkAutoScroll.Text = "Auto-scroll";
        _chkAutoScroll.AutoSize = true;
        _chkAutoScroll.Checked = true;
        _chkAutoScroll.Margin = new Padding(6, 4, 4, 1);

        _cmbLogFilter.DropDownStyle = ComboBoxStyle.DropDownList;
        _cmbLogFilter.Width = 195;
        _cmbLogFilter.Margin = new Padding(4, 1, 6, 1);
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

        var lblFilter = new Label { Text = "Filter:", AutoSize = true, Margin = new Padding(6, 5, 2, 1) };

        bar.Controls.AddRange(new Control[] { btnClear, btnCopy, btnOpenLogs, _chkAutoScroll, _cmbLogFilter, lblFilter });

        _rtbLogs.Dock = DockStyle.Fill;
        _rtbLogs.ReadOnly = true;
        _rtbLogs.BackColor = Color.White;
        _rtbLogs.ForeColor = Color.FromArgb(30, 30, 30);
        _rtbLogs.Font = _fontMono;
        _rtbLogs.WordWrap = true;

        box.Controls.Add(_rtbLogs);
        box.Controls.Add(bar);
        return box;
    }

    private Control BuildOutputsGroup()
    {
        var box = new GroupBox { Text = "Output Files (Drag divider above to resize)", Dock = DockStyle.Fill, Padding = new Padding(8, 2, 8, 5) };

        var bar = new FlowLayoutPanel
        {
            Dock = DockStyle.Top,
            Height = 29,
            FlowDirection = FlowDirection.LeftToRight,
            WrapContents = false,
            Padding = new Padding(0)
        };

        _btnSaveAs.Text = "Save As (Download)...";
        _btnSaveAs.AutoSize = true;
        _btnSaveAs.AutoSizeMode = AutoSizeMode.GrowAndShrink;
        _btnSaveAs.Padding = new Padding(6, 1, 6, 1);
        _btnSaveAs.Margin = new Padding(0, 1, 5, 1);
        _btnSaveAs.Enabled = false;
        _btnSaveAs.Click += (_, _) => DownloadSelectedOutput();

        _btnOpenFile.Text = "Open File";
        _btnOpenFile.AutoSize = true;
        _btnOpenFile.AutoSizeMode = AutoSizeMode.GrowAndShrink;
        _btnOpenFile.Padding = new Padding(6, 1, 6, 1);
        _btnOpenFile.Margin = new Padding(0, 1, 5, 1);
        _btnOpenFile.Enabled = false;
        _btnOpenFile.Click += (_, _) => OpenSelectedOutput(folderOnly: false);

        _btnOpenFolder.Text = "Open Folder";
        _btnOpenFolder.AutoSize = true;
        _btnOpenFolder.AutoSizeMode = AutoSizeMode.GrowAndShrink;
        _btnOpenFolder.Padding = new Padding(6, 1, 6, 1);
        _btnOpenFolder.Margin = new Padding(0, 1, 5, 1);
        _btnOpenFolder.Enabled = false;
        _btnOpenFolder.Click += (_, _) => OpenSelectedOutput(folderOnly: true);

        var btnClearOut = new Button { Text = "Clear List", AutoSize = true, AutoSizeMode = AutoSizeMode.GrowAndShrink, Padding = new Padding(6, 1, 6, 1), Margin = new Padding(0, 1, 5, 1) };
        btnClearOut.Click += (_, _) => { _lvOutputs.Items.Clear(); UpdateOutputButtons(); };

        var btnAllOutputs = new Button { Text = "Open Output Dir", AutoSize = true, AutoSizeMode = AutoSizeMode.GrowAndShrink, Padding = new Padding(6, 1, 6, 1), Margin = new Padding(0, 1, 0, 1) };
        btnAllOutputs.Click += (_, _) =>
        {
            var outRoot = Path.Combine(_bridge.RepoRoot, "output");
            Directory.CreateDirectory(outRoot);
            OpenPath(outRoot);
        };

        bar.Controls.AddRange(new Control[] { _btnSaveAs, _btnOpenFile, _btnOpenFolder, btnClearOut, btnAllOutputs });

        _lvOutputs.Dock = DockStyle.Fill;
        _lvOutputs.View = View.Details;
        _lvOutputs.FullRowSelect = true;
        _lvOutputs.MultiSelect = false;
        _lvOutputs.GridLines = true;
        typeof(Control).GetProperty("DoubleBuffered", BindingFlags.Instance | BindingFlags.NonPublic)?.SetValue(_lvOutputs, true);
        _lvOutputs.Columns.Add("Type", 120);
        _lvOutputs.Columns.Add("File Name", 240);
        _lvOutputs.Columns.Add("Size", 74);
        _lvOutputs.Columns.Add("Modified", 118);
        _lvOutputs.Columns.Add("Path", 240);
        _lvOutputs.SelectedIndexChanged += (_, _) => UpdateOutputButtons();
        _lvOutputs.DoubleClick += (_, _) => OpenSelectedOutput(folderOnly: false);
        _lvOutputs.Resize += (_, _) => ResizeOutputColumns();

        box.Controls.Add(_lvOutputs);
        box.Controls.Add(bar);
        return box;
    }

    // Active pipeline step indicator
    private static string StageDisplayName(string stageKey) => stageKey switch
    {
        "Glossary Mining" => "Glossary",
        "Translate (fidelity)" => "T1 (Fidelity)",
        "Translate (literary)" => "T2 (Literary)",
        "Translate (balanced)" => "T3 (Balanced)",
        "Judge & Synthesize" => "Judge (Merge)",
        "Editorial Pass" => "Editor (Polish)",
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
                Font = _fontSmall,
                AutoSize = true,
                Padding = new Padding(5, 2, 5, 2),
                Margin = new Padding(0, 1, 0, 2),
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

    private void SetStepState(string stageKey, string state, string? note = null)
    {
        foreach (var (key, lbl) in _stepLabels)
        {
            if (!string.Equals(key, stageKey, StringComparison.OrdinalIgnoreCase)) continue;
            var name = StageDisplayName(key);
            switch (state)
            {
                case "running":
                    lbl.Text = $"[ENGAGED] {name}";
                    lbl.BackColor = Color.FromArgb(26, 112, 212);
                    lbl.ForeColor = Color.White;
                    lbl.Font = _fontSmallBold;
                    _toolTip.SetToolTip(lbl, string.IsNullOrWhiteSpace(note) ? $"Engaging {name}" : $"Engaged: {note}");
                    break;
                case "done":
                    lbl.Text = $"[DONE] {name}";
                    lbl.BackColor = Color.FromArgb(212, 240, 218);
                    lbl.ForeColor = Color.FromArgb(22, 108, 44);
                    lbl.Font = _fontSmall;
                    _toolTip.SetToolTip(lbl, $"Completed {name}");
                    break;
                case "skipped":
                    lbl.Text = $"[SKIPPED] {name}";
                    lbl.BackColor = Color.FromArgb(250, 238, 205);
                    lbl.ForeColor = Color.FromArgb(145, 90, 12);
                    lbl.Font = _fontSmall;
                    _toolTip.SetToolTip(lbl, string.IsNullOrWhiteSpace(note) ? $"Skipped {name}" : $"Skipped: {note}");
                    break;
                default:
                    lbl.Text = name;
                    lbl.BackColor = Color.FromArgb(236, 238, 242);
                    lbl.ForeColor = Color.FromArgb(90, 95, 105);
                    lbl.Font = _fontSmall;
                    _toolTip.SetToolTip(lbl, $"Waiting: {name}");
                    break;
            }
        }
        OnFormResized();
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

            _lblCpuText.Text = $"CPU: {s.CpuPct:F0}%";
            _barCpu.Value = s.CpuPct;
            _barCpu.FillColor = s.CpuPct >= 90 ? Color.FromArgb(200, 50, 50) : (s.CpuPct >= 75 ? Color.FromArgb(205, 140, 20) : Color.FromArgb(0, 132, 142));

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
        _lvOutputs.Items.Clear();
        UpdateOutputButtons();
        _barOverall.Value = 0;
        _barStage.Value = 0;
        BuildStepLabels(DefaultPipelineStages);
        OnFormResized();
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
        _passBookTerms = 0;
        _passMinedTerms = 0;
        _passKbTermsAdded = 0;
        _passKbTermsRefined = 0;
        _passKbTermsVerified = 0;
        _passKbPhrasesAdded = 0;
        _passKbPhrasesRefined = 0;
        _passKbPhrasesVerified = 0;
        _passKbCommitted = false;
        LoadInitialKnowledgeCounts();
        UpdateLearnedLabel();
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
                    if (list.Count > 0)
                    {
                        bool isBench = list.Count == 1 && string.Equals(list[0], "GPU Bench", StringComparison.OrdinalIgnoreCase);
                        if (isBench)
                        {
                            BuildStepLabels(list);
                        }
                        else
                        {
                            // Always keep the full 6-stage pipeline sequence visible even if a stage is disabled/skipped.
                            var full = new List<string>(DefaultPipelineStages);
                            foreach (var s in list)
                            {
                                if (!full.Any(x => string.Equals(x, s, StringComparison.OrdinalIgnoreCase)))
                                    full.Add(s);
                            }
                            BuildStepLabels(full);
                        }
                        OnFormResized();
                    }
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
                var detail = GetStr(d, "detail");
                var total = GetInt(d, "total");
                var done = GetInt(d, "done");
                var displayName = StageDisplayName(label);
                SetStepState(label, "running", detail);
                _lblStage.Text = string.IsNullOrWhiteSpace(detail)
                    ? $"Stage {idx}/{stot}: ENGAGING {displayName}"
                    : $"Stage {idx}/{stot}: ENGAGING {displayName} — {detail}";
                _lblStage.ForeColor = Color.FromArgb(20, 85, 175);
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
                var logExtra = string.IsNullOrWhiteSpace(detail) ? "" : $" — {detail}";
                AppendLog("STAGE", $"ENGAGING Stage {idx}/{stot}: {displayName} ({done}/{total}){logExtra}");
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
                var idx = GetInt(d, "stage_index");
                var stot = GetInt(d, "stage_total");
                var label = GetStr(d, "label");
                var reason = GetStr(d, "reason");
                var displayName = StageDisplayName(label);
                SetStepState(label, "skipped", reason);
                _lblStage.Text = string.IsNullOrWhiteSpace(reason)
                    ? $"Stage {idx}/{stot}: SKIPPING {displayName}"
                    : $"Stage {idx}/{stot}: SKIPPING {displayName} — {reason}";
                _lblStage.ForeColor = Color.FromArgb(145, 90, 12);
                _barOverall.Value = GetDbl(d, "overall_pct");
                var reasonText = string.IsNullOrWhiteSpace(reason) ? "" : $" ({reason})";
                AppendLog("STAGE", $"SKIPPING Stage {idx}/{stot}: {displayName}{reasonText}");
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
            case "learning":
            {
                var stage = GetStr(d, "stage");
                if (stage == "glossary")
                {
                    _passBookTerms = GetInt(d, "book_terms");
                    _passMinedTerms = GetInt(d, "mined_terms");
                }
                else if (stage == "kb")
                {
                    _passKbTermsAdded = GetInt(d, "terms_added");
                    _passKbTermsRefined = GetInt(d, "terms_refined");
                    _passKbTermsVerified = GetInt(d, "terms_verified");
                    _passKbPhrasesAdded = GetInt(d, "phrases_added");
                    _passKbPhrasesRefined = GetInt(d, "phrases_refined");
                    _passKbPhrasesVerified = GetInt(d, "phrases_verified");
                    _kbTotalTerms = GetInt(d, "kb_terms_total");
                    _kbTotalPhrases = GetInt(d, "kb_phrases_total");
                    _passKbCommitted = true;
                }
                UpdateLearnedLabel();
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
                    _lblStage.ForeColor = Color.FromArgb(145, 90, 12);
                    AppendLog("SUCCESS", $"Time budget reached after {FormatDuration(_finalTotalElapsedSec)}. All completed chunks & learned knowledge are saved — click 'Start Translation' anytime to resume right where you left off.");
                }
                else if (ok)
                {
                    _jobCompletedOk = true;
                    _jobPausedByBudget = false;
                    _barOverall.Value = 100;
                    _barStage.Value = 100;
                    _lblStage.Text = "Completed";
                    _lblStage.ForeColor = Color.FromArgb(22, 118, 48);
                    AppendLog("SUCCESS", $"Translation finished in {FormatDuration(_finalTotalElapsedSec)}.");
                }
                else
                {
                    _jobPausedByBudget = false;
                    _lblStage.Text = "Stopped with errors";
                    _lblStage.ForeColor = Color.FromArgb(190, 35, 35);
                }
                UpdateTimingLabels();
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
    }

    // Outputs & Download (current session only — previous runs stay on disk without cluttering the list)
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
        ResizeOutputColumns();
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
        _cmbGlossary.Items.Add(new GlossaryChoice("(Auto-detect series)", null));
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
        var now = DateTime.Now;
        var ts = now.ToString("HH:mm:ss");
        var norm = level.ToUpperInvariant();
        WriteLogToFiles(now.ToString("yyyy-MM-dd HH:mm:ss"), norm, message);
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

    private void LoadInitialKnowledgeCounts()
    {
        var kbDir = Path.Combine(_bridge.RepoRoot, "data", "knowledge");
        _kbTotalTerms = CountYamlJpEntries(Path.Combine(kbDir, "learned_glossary.yaml"));
        _kbTotalPhrases = CountYamlJpEntries(Path.Combine(kbDir, "phrase_memory.yaml"));
    }

    private static int CountYamlJpEntries(string yamlPath)
    {
        try
        {
            if (!File.Exists(yamlPath)) return 0;
            int count = 0;
            foreach (var line in File.ReadLines(yamlPath))
            {
                if (line.StartsWith("- jp:", StringComparison.Ordinal))
                    count++;
            }
            return count;
        }
        catch
        {
            return 0;
        }
    }

    private void UpdateLearnedLabel()
    {
        if (IsDisposed) return;

        string kbSuffix = $"KB Total: {_kbTotalTerms:N0} terms, {_kbTotalPhrases:N0} phrases";
        if (_passKbCommitted)
        {
            int totalRefined = _passKbTermsRefined + _passKbPhrasesRefined;
            int totalAdded = _passKbTermsAdded + _passKbPhrasesAdded;
            if (totalAdded > 0 || totalRefined > 0)
            {
                string refNote = totalRefined > 0 ? $" ({totalRefined:N0} refined, 3-AI verified)" : " (3-AI verified)";
                _lblLearned.Text = $"Learned This Pass: +{_passKbTermsAdded:N0} terms, +{_passKbPhrasesAdded:N0} phrases{refNote}  |  {kbSuffix}";
                _lblLearned.Font = _fontMonoBold;
                _lblLearned.ForeColor = Color.FromArgb(20, 110, 52);
            }
            else
            {
                _lblLearned.Text = $"Learned This Pass: +0 new terms, +0 new phrases (verified in KB)  |  {kbSuffix}";
                _lblLearned.Font = _fontMono;
                _lblLearned.ForeColor = Color.FromArgb(55, 95, 65);
            }
        }
        else if (_passBookTerms > 0)
        {
            string minedPart = _passMinedTerms > 0
                ? $"{_passMinedTerms:N0} new book terms mined ({_passBookTerms:N0} active)"
                : $"{_passBookTerms:N0} book terms loaded";
            _lblLearned.Text = $"Learned This Pass: {minedPart} — KB sync at pass end  |  {kbSuffix}";
            _lblLearned.Font = _fontMono;
            _lblLearned.ForeColor = Color.FromArgb(20, 100, 95);
        }
        else
        {
            _lblLearned.Text = $"Learned This Pass: 0 terms, 0 phrases  |  {kbSuffix}";
            _lblLearned.Font = _fontMono;
            _lblLearned.ForeColor = Color.FromArgb(65, 85, 70);
        }
    }

    // Helpers
    private void UpdateRunButtons()
    {
        bool busy = _bridge.IsRunning;
        bool hasFile = !string.IsNullOrEmpty(_selectedFile);
        bool canStart = hasFile && !busy;
        _btnStart.Enabled = canStart;
        if (canStart)
        {
            _btnStart.BackColor = Color.FromArgb(32, 196, 78);
            _btnStart.ForeColor = Color.White;
            _btnStart.FlatAppearance.BorderColor = Color.FromArgb(20, 142, 54);
        }
        else
        {
            _btnStart.BackColor = Color.FromArgb(158, 226, 176);
            _btnStart.ForeColor = Color.FromArgb(55, 105, 68);
            _btnStart.FlatAppearance.BorderColor = Color.FromArgb(100, 178, 120);
        }
        _btnGlossaryOnly.Enabled = canStart;
        _btnBench.Enabled = !busy;
        _btnStop.Enabled = busy;
        if (busy)
        {
            _btnStop.BackColor = Color.FromArgb(224, 44, 44);
            _btnStop.ForeColor = Color.White;
            _btnStop.FlatAppearance.BorderColor = Color.FromArgb(165, 24, 24);
        }
        else
        {
            _btnStop.BackColor = Color.FromArgb(238, 172, 172);
            _btnStop.ForeColor = Color.FromArgb(135, 55, 55);
            _btnStop.FlatAppearance.BorderColor = Color.FromArgb(196, 112, 112);
        }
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
