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

internal sealed class PipelineStrip : Control
{
    private sealed class StepNode
    {
        public required string Key { get; init; }
        public required int Index { get; init; }
        public required string Title { get; init; }
        public required string IdleSub { get; init; }
        public required string Description { get; init; }
        public string State { get; set; } = "waiting"; // waiting | running | done | skipped
        public string? Note { get; set; }
        public double ProgressPct { get; set; }
    }

    private readonly List<StepNode> _steps = new();
    private readonly List<Rectangle> _nodeRects = new();
    private readonly Font _fontTitle = new("Segoe UI", 8.25f, FontStyle.Bold);
    private readonly Font _fontSub = new("Segoe UI", 7.25f, FontStyle.Bold);
    private readonly Font _fontSubMuted = new("Segoe UI", 7.25f, FontStyle.Regular);
    private ToolTip? _toolTip;
    private int _hoverIdx = -1;

    public PipelineStrip()
    {
        SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
        Height = 44;
        MinimumSize = new Size(200, 36);
        BackColor = SystemColors.Control;
    }

    public void AttachToolTip(ToolTip tip) => _toolTip = tip;

    public void SetStages(IEnumerable<string> stageKeys)
    {
        _steps.Clear();
        int idx = 1;
        foreach (var key in stageKeys)
        {
            var (title, idleSub, desc) = StageMeta(key);
            _steps.Add(new StepNode
            {
                Key = key,
                Index = idx++,
                Title = title,
                IdleSub = idleSub,
                Description = desc
            });
        }
        _hoverIdx = -1;
        Invalidate();
    }

    public void SetStepState(string stageKey, string state, string? note = null)
    {
        foreach (var st in _steps)
        {
            if (!string.Equals(st.Key, stageKey, StringComparison.OrdinalIgnoreCase)) continue;
            st.State = state;
            st.Note = note;
            if (state == "done") st.ProgressPct = 100.0;
            else if (state is "waiting" or "skipped") st.ProgressPct = 0.0;
        }
        Invalidate();
    }

    public void SetStepProgress(string stageKey, double pct)
    {
        foreach (var st in _steps)
        {
            if (!string.Equals(st.Key, stageKey, StringComparison.OrdinalIgnoreCase)) continue;
            var clamped = Math.Clamp(pct, 0.0, 100.0);
            if (Math.Abs(clamped - st.ProgressPct) >= 0.5)
            {
                st.ProgressPct = clamped;
                Invalidate();
            }
        }
    }

    private static (string Title, string IdleSub, string Description) StageMeta(string key) => key switch
    {
        "Glossary Mining" => ("Glossary", "WAITING", "Extracts character names, readings & series terms (Qwen 3.5 9B + offline JP dict + KB)"),
        "Translate (fidelity)" => ("T1 · Fidelity", "WAITING", "Translator 1 (TranslateGemma 12B) — strict semantic fidelity draft"),
        "Translate (literary)" => ("T2 · Literary", "WAITING", "Translator 2 (Shisa Qwen3 8B) — natural literary prose draft"),
        "Translate (balanced)" => ("T3 · Balanced", "AUTO STANDBY", "Translator 3 (Qwen 3.5 9B) — selective tiebreaker; engages only when T1 & T2 disagree or QA flags fire"),
        "Judge & Synthesize" => ("Judge · Merge", "WAITING", "Judge (Shisa Phi-4 14B) — deterministic QA + blind candidate synthesis & repair"),
        "Editorial Pass" => ("Editor · Polish", "WAITING", "Editor (Gemma 4 12B) — chapter-window diff-only polish for natural rhythm & flow"),
        "GPU Bench" => ("GPU Bench", "WAITING", "Validates VRAM residency and token speed across all configured models"),
        _ => (key, "WAITING", key)
    };

    protected override void OnMouseMove(MouseEventArgs e)
    {
        base.OnMouseMove(e);
        int found = -1;
        for (int i = 0; i < _nodeRects.Count; i++)
        {
            if (_nodeRects[i].Contains(e.Location))
            {
                found = i;
                break;
            }
        }
        if (found != _hoverIdx)
        {
            _hoverIdx = found;
            if (_toolTip != null)
            {
                if (found >= 0 && found < _steps.Count)
                {
                    var st = _steps[found];
                    string stateText = st.State switch
                    {
                        "running" => string.IsNullOrWhiteSpace(st.Note) ? $"Engaged ({st.ProgressPct:F0}%)" : $"Engaged — {st.Note}",
                        "done" => "Completed",
                        "skipped" => string.IsNullOrWhiteSpace(st.Note) ? "Skipped" : $"Skipped — {st.Note}",
                        _ => st.IdleSub == "AUTO STANDBY" ? "Auto Standby (engages if T1 & T2 disagree)" : "Waiting"
                    };
                    _toolTip.SetToolTip(this, $"{st.Index}. {st.Title}  |  {stateText}\n{st.Description}");
                }
                else
                {
                    _toolTip.SetToolTip(this, "");
                }
            }
        }
    }

    protected override void OnMouseLeave(EventArgs e)
    {
        base.OnMouseLeave(e);
        _hoverIdx = -1;
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        var g = e.Graphics;
        g.SmoothingMode = SmoothingMode.AntiAlias;
        g.Clear(BackColor);

        int n = _steps.Count;
        _nodeRects.Clear();
        if (n == 0 || Width < 60 || Height < 24) return;

        int padX = 4;
        int padY = 2;
        int availW = Math.Max(60, Width - padX * 2);
        int nodeH = Math.Max(30, Height - padY * 2);

        // Scale connector gaps & node widths cleanly with window width, centered horizontally.
        int gap = n > 1 ? Math.Clamp(availW / (n * 7), 16, 34) : 0;
        int maxNodeW = n == 1 ? 260 : 196;
        int nodeW = Math.Clamp((availW - gap * Math.Max(0, n - 1)) / n, 72, maxNodeW);
        int totalW = nodeW * n + gap * Math.Max(0, n - 1);
        int startX = Math.Max(padX, (Width - totalW) / 2);
        int y = (Height - nodeH) / 2;

        for (int i = 0; i < n; i++)
        {
            int x = startX + i * (nodeW + gap);
            _nodeRects.Add(new Rectangle(x, y, nodeW, nodeH));
        }

        // Draw crisp horizontal arrow connectors between steps.
        int midY = y + nodeH / 2;
        for (int i = 0; i < n - 1; i++)
        {
            var prev = _steps[i];
            Color connColor = prev.State switch
            {
                "done" => Color.FromArgb(46, 152, 76),
                "skipped" => Color.FromArgb(198, 140, 28),
                "running" => Color.FromArgb(30, 114, 214),
                _ => Color.FromArgb(178, 186, 196)
            };

            int x1 = _nodeRects[i].Right + 2;
            int x2 = _nodeRects[i + 1].Left - 2;
            int arrowTip = x2;
            int arrowW = Math.Min(6, Math.Max(4, (x2 - x1) / 3));
            int lineEnd = Math.Max(x1, arrowTip - arrowW);

            using var pen = new Pen(connColor, prev.State == "waiting" ? 1.5f : 2f);
            g.DrawLine(pen, x1, midY, lineEnd, midY);

            using var br = new SolidBrush(connColor);
            var tri = new[]
            {
                new Point(arrowTip, midY),
                new Point(arrowTip - arrowW, midY - 4),
                new Point(arrowTip - arrowW, midY + 4)
            };
            g.FillPolygon(br, tri);
        }

        // Draw each step card (classic crisp 1px border + 3px colored top bar + centered title & status).
        for (int i = 0; i < n; i++)
        {
            var st = _steps[i];
            var rect = _nodeRects[i];

            (Color bg, Color border, Color accent, Color titleFg, Color subFg, string subText, bool boldSub) = st.State switch
            {
                "running" => (
                    Color.FromArgb(236, 245, 255),
                    Color.FromArgb(24, 110, 212),
                    Color.FromArgb(24, 110, 212),
                    Color.FromArgb(14, 66, 138),
                    Color.FromArgb(20, 94, 192),
                    st.ProgressPct > 0.5 ? $"● ENGAGED · {st.ProgressPct:F0}%" : "● ENGAGED",
                    true
                ),
                "done" => (
                    Color.FromArgb(235, 248, 239),
                    Color.FromArgb(72, 166, 98),
                    Color.FromArgb(34, 158, 72),
                    Color.FromArgb(20, 92, 42),
                    Color.FromArgb(28, 118, 52),
                    "✓ DONE",
                    true
                ),
                "skipped" => (
                    Color.FromArgb(253, 246, 228),
                    Color.FromArgb(212, 160, 56),
                    Color.FromArgb(204, 138, 24),
                    Color.FromArgb(124, 78, 10),
                    Color.FromArgb(148, 92, 14),
                    "↷ SKIPPED",
                    true
                ),
                _ => (
                    Color.FromArgb(246, 247, 249),
                    Color.FromArgb(190, 197, 206),
                    st.IdleSub == "AUTO STANDBY" ? Color.FromArgb(160, 172, 188) : Color.FromArgb(196, 203, 212),
                    Color.FromArgb(52, 58, 68),
                    Color.FromArgb(110, 118, 128),
                    st.IdleSub,
                    false
                )
            };

            g.SmoothingMode = SmoothingMode.None;
            using (var bgBrush = new SolidBrush(bg))
                g.FillRectangle(bgBrush, rect);

            // Top 3px status accent bar
            var accentRect = new Rectangle(rect.X + 1, rect.Y + 1, Math.Max(1, rect.Width - 2), 3);
            using (var accBrush = new SolidBrush(accent))
                g.FillRectangle(accBrush, accentRect);

            // Subtle bottom 2px live progress fill on the actively engaged step
            if (st.State == "running" && st.ProgressPct > 0)
            {
                int fillW = (int)Math.Round(Math.Max(0, rect.Width - 2) * (st.ProgressPct / 100.0));
                if (fillW > 0)
                {
                    using var progBrush = new SolidBrush(Color.FromArgb(40, 128, 224));
                    g.FillRectangle(progBrush, rect.X + 1, rect.Bottom - 3, fillW, 2);
                }
            }

            // Crisp border (slightly thicker on active step)
            using (var borderPen = new Pen(border, st.State == "running" ? 1.5f : 1f))
                g.DrawRectangle(borderPen, rect.X, rect.Y, rect.Width - 1, rect.Height - 1);

            // Centered 2-line text layout
            int innerTop = rect.Y + 4;
            int innerH = Math.Max(20, rect.Height - 6);
            int titleH = (int)(innerH * 0.56);
            var titleRect = new Rectangle(rect.X + 3, innerTop, Math.Max(10, rect.Width - 6), titleH);
            var subRect = new Rectangle(rect.X + 3, innerTop + titleH - 1, Math.Max(10, rect.Width - 6), innerH - titleH);

            string titleText = n > 1 ? $"{st.Index}. {st.Title}" : st.Title;
            TextRenderer.DrawText(g, titleText, _fontTitle, titleRect, titleFg,
                TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.SingleLine | TextFormatFlags.EndEllipsis);

            TextRenderer.DrawText(g, subText, boldSub ? _fontSub : _fontSubMuted, subRect, subFg,
                TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.SingleLine | TextFormatFlags.EndEllipsis);
        }
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            _fontTitle.Dispose();
            _fontSub.Dispose();
            _fontSubMuted.Dispose();
        }
        base.Dispose(disposing);
    }
}

public sealed class MainForm : Form
{
    private static readonly string[] SupportedExts = [".epub", ".pdf", ".txt", ".md"];
    private const string SnapshotSuffix = ".jlt_snapshot.json";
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
    private string? _sessionTelemetryPath;
    private StreamWriter? _sessionTelemetryWriter;
    private StreamWriter? _latestTelemetryWriter;
    private DateTime _lastHwTelemetryWriteUtc = DateTime.MinValue;
    private readonly object _logFileLock = new();
    private string? _selectedFile;
    private string? _selectedSnapshotPath;
    private List<SnapshotItem> _discoveredSnapshots = new();
    private bool _updatingSnapshotCombo;
    private bool _isDraggingOver;
    private bool _stoppingGracefully;
    private bool _terminatingRun;
    private bool _closingAfterStop;
    private bool _closeStopInProgress;
    private bool _isBenchRun;
    private int _inspectSeq;
    private int _rtbLineCount;
    private readonly HashSet<string> _runEmittedOutputs = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, (bool ExistedBefore, HashSet<string> PreexistingFiles)> _runTrackedOutputDirs = new(StringComparer.OrdinalIgnoreCase);

    // Responsive layout state
    private Panel _container = null!;
    private Panel _topHost = null!;
    private Panel _pnlTopBar = null!;
    private FlowLayoutPanel _topRightFlow = null!;
    private GroupBox _grpLoad = null!;
    private GroupBox _grpSettings = null!;
    private FlowLayoutPanel _settingsFlow = null!;
    private FlowLayoutPanel _actionFlow = null!;
    private GroupBox _grpProgress = null!;
    private GroupBox _grpInstruments = null!;
    private TableLayoutPanel _instrumentGrid = null!;
    private TableLayoutPanel _hwGrid = null!;
    private readonly SplitContainer _splitMain = new();
    private GroupBox _grpOutputs = null!;
    private GroupBox _grpLogs = null!;
    private double _splitRatio = 0.58;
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
    private readonly Font _fontGaugeTitle = new("Segoe UI", 7.25f, FontStyle.Bold);
    private readonly Font _fontGaugeValue = new("Consolas", 10.5f, FontStyle.Bold);
    private readonly Font _fontGaugeSub = new("Segoe UI", 7.5f);
    private readonly Font _fontMonoBold = new("Consolas", 8.75f, FontStyle.Bold);
    private readonly Font _fontMono = new("Consolas", 8.5f);

    // Live job timing state
    private bool _jobActive;
    private bool _sawDoneEvent;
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
    private Panel _snapshotBar = null!;
    private readonly ComboBox _cmbSnapshots = new();
    private readonly Button _btnBrowseSnapshots = new();
    private readonly Button _btnRefreshSnapshots = new();
    private readonly TextBox _txtChapters = new();
    private readonly TextBox _txtSkip = new();
    private readonly ComboBox _cmbGlossary = new();
    private readonly CheckBox _chkBilingual = new();
    private readonly CheckBox _chkFresh = new();
    private readonly CheckBox _chkOnlineVocab = new();
    private readonly Button _btnStart = new();
    private readonly Button _btnGlossaryOnly = new();
    private readonly Button _btnStop = new();
    private readonly Button _btnTerminate = new();
    private readonly Button _btnBench = new();
    private readonly ComboBox _cmbGpuCap = new();
    private readonly ComboBox _cmbTimeLimit = new();

    // Progress & Active Step Indicator
    private readonly PipelineStrip _stepStrip = new();
    private readonly Label _lblStage = new();
    private readonly Label _lblModel = new();
    private readonly SimpleBar _barOverall = new();
    private readonly SimpleBar _barStage = new();

    // Instruments Panel Readouts
    private readonly Label _lblValTotalElapsed = new();
    private readonly Label _lblSubTotalElapsed = new();
    private readonly Label _lblValEtr = new();
    private readonly Label _lblSubEtr = new();
    private readonly Label _lblValStageElapsed = new();
    private readonly Label _lblSubStageElapsed = new();
    private readonly Label _lblValStageEta = new();
    private readonly Label _lblSubStageEta = new();
    private readonly Label _lblValChunks = new();
    private readonly Label _lblSubChunks = new();
    private readonly Label _lblValSpeed = new();
    private readonly Label _lblSubSpeed = new();
    private readonly Label _lblLearned = new();

    // Logs, Activity Feed, Live Reading Pane & Monitoring Charts
    private readonly TabControl _tabWorkspace = new();
    private readonly ActivityFeedControl _activityFeed = new();
    private readonly LiveReadingPane _readingPane = new();
    private readonly MonitoringChartsControl _charts = new();
    private readonly RichTextBox _rtbLogs = new();
    private readonly ComboBox _cmbLogFilter = new();
    private readonly CheckBox _chkAutoScroll = new();

    // Overnight & Unattended Controls + Notifications
    private readonly CheckBox _chkPreventSleep = new();
    private readonly CheckBox _chkScheduleWindow = new();
    private readonly TextBox _txtSchedStart = new();
    private readonly TextBox _txtSchedEnd = new();
    private readonly ComboBox _cmbWhenDone = new();
    private readonly NotifyIcon _trayIcon = new();
    private readonly System.Windows.Forms.Timer _scheduleTimer = new();
    private bool _waitingForSchedule;
    private bool _scheduledGlossaryOnly;
    private bool _scheduleStopTriggered;
    private bool _suppressNotifications;
    private string _lastTelemetrySummary = "";

    // Outputs
    private readonly ListView _lvOutputs = new();
    private readonly Button _btnSaveAs = new();
    private readonly Button _btnConvertEpub = new();
    private readonly Button _btnOpenFile = new();
    private readonly Button _btnOpenFolder = new();
    private bool _convertingEpub;

    public MainForm(string repoRoot, bool enableFileLogging = true)
    {
        _bridge = new PythonBridge(repoRoot);
        _logsDir = Path.Combine(repoRoot, "logs");
        if (enableFileLogging)
            InitSessionLogFiles();
        _bridge.OnEvent += evt =>
        {
            if (!IsDisposed && IsHandleCreated)
                try { BeginInvoke(() => { if (!IsDisposed) HandleEvent(evt); }); } catch (ObjectDisposedException) { } catch (InvalidOperationException) { }
        };
        _bridge.OnLog += (lvl, msg) =>
        {
            if (!IsDisposed && IsHandleCreated)
                try { BeginInvoke(() => { if (!IsDisposed) AppendLog(lvl, msg); }); } catch (ObjectDisposedException) { } catch (InvalidOperationException) { }
        };
        _bridge.OnExited += code =>
        {
            if (!IsDisposed && IsHandleCreated)
                try { BeginInvoke(() => { if (!IsDisposed) HandleProcessExited(code); }); } catch (ObjectDisposedException) { } catch (InvalidOperationException) { }
        };

        AutoScaleMode = AutoScaleMode.Dpi;
        DoubleBuffered = true;
        Text = "JP-EN Book Translator";
        Font = _fontNormal;
        StartPosition = FormStartPosition.CenterScreen;

        var wa = Screen.FromPoint(Cursor.Position).WorkingArea;
        int minW = Math.Min(780, Math.Max(640, wa.Width - 20));
        int minH = Math.Min(580, Math.Max(500, wa.Height - 20));
        // Default wide enough so settings fit cleanly in 2 rows and tall enough so zero scrolling is needed.
        int initW = Math.Min(wa.Width - 24, Math.Max(minW, 1240));
        int initH = Math.Min(wa.Height - 24, Math.Max(minH, 960));
        MinimumSize = new Size(minW, minH);
        Size = new Size(initW, initH);

        var appIcon = LoadAppIcon(repoRoot);
        if (appIcon != null) Icon = appIcon;

        _suppressNotifications = !enableFileLogging;
        if (enableFileLogging)
        {
            _trayIcon.Icon = Icon ?? SystemIcons.Application;
            _trayIcon.Text = "EnKami JP-EN Translator";
            _trayIcon.Visible = true;
            _trayIcon.DoubleClick += (_, _) =>
            {
                if (WindowState == FormWindowState.Minimized) WindowState = FormWindowState.Normal;
                Activate();
            };
        }

        _clockTimer.Interval = 1000;
        _clockTimer.Tick += (_, _) => UpdateTimingLabels();

        _scheduleTimer.Interval = 5000;
        _scheduleTimer.Tick += async (_, _) => await TickOvernightScheduleAsync();
        if (enableFileLogging) _scheduleTimer.Start();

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
            AutoFitWindowToAvoidScrolling();
            OnFormResized();
            if (enableFileLogging)
            {
                await RefreshOllamaStatusAsync();
                _ = RefreshSnapshotsAsync();
                StartTelemetryLoop();
            }
        };
        FormClosing += async (_, e) =>
        {
            if (_closingAfterStop && _closeStopInProgress)
            {
                // A stop requested from a previous close attempt is still running; keep the window alive until it finishes.
                e.Cancel = true;
                return;
            }
            if (_bridge.IsRunning && !_closingAfterStop)
            {
                var ans = MessageBox.Show(
                    "A translation is currently running.\n\n" +
                    "• Yes = Stop & Save (finish active chunk, export partial DOCX + resume snapshot)\n" +
                    "• No = Force stop immediately without exporting\n" +
                    "• Cancel = Keep running",
                    "Translation Running", MessageBoxButtons.YesNoCancel, MessageBoxIcon.Warning);
                if (ans == DialogResult.Cancel) { e.Cancel = true; return; }
                if (_bridge.IsRunning)
                {
                    // Keep the form alive until the stop (partial DOCX export / VRAM unload) actually completes.
                    e.Cancel = true;
                    _closingAfterStop = true;
                    _closeStopInProgress = true;
                    try
                    {
                        if (ans == DialogResult.Yes)
                        {
                            _stoppingGracefully = true;
                            _lblStage.Text = "Closing — Stop & Save in progress (exporting partial DOCX + resume snapshot)...";
                            UpdateRunButtons();
                            await _bridge.StopGracefulAsync();
                        }
                        else
                        {
                            _terminatingRun = true;
                            _lblStage.Text = "Closing — force stopping and unloading VRAM...";
                            UpdateRunButtons();
                            await _bridge.StopAsync();
                        }
                    }
                    catch (Exception ex)
                    {
                        AppendLog("ERROR", $"Error while stopping before close: {ex.Message}");
                    }
                    finally
                    {
                        _closeStopInProgress = false;
                    }
                    if (!IsDisposed)
                    {
                        try { BeginInvoke(Close); } catch (ObjectDisposedException) { } catch (InvalidOperationException) { }
                    }
                    return;
                }
            }
            _waitingForSchedule = false;
            SleepPreventer.SetActive(false);
            try { if (IsHandleCreated) TaskbarProgress.SetState(Handle, TaskbarProgress.State.NoProgress); } catch { }
            _scheduleTimer.Stop();
            _clockTimer.Stop();
            _telemetryTimer.Stop();
        };
        FormClosed += (_, _) =>
        {
            _scheduleTimer.Stop();
            _clockTimer.Stop();
            _telemetryTimer.Stop();
            try { _bridge.Dispose(); } catch { }
            try { _sysMon.Dispose(); } catch { }
            CloseSessionLogFiles();
            _trayIcon.Visible = false;
            _trayIcon.Dispose();
            _scheduleTimer.Dispose();
            _clockTimer.Dispose();
            _telemetryTimer.Dispose();
            _toolTip.Dispose();
            _fontNormal.Dispose();
            _fontBold.Dispose();
            _fontSmall.Dispose();
            _fontSmallBold.Dispose();
            _fontDropTitle.Dispose();
            _fontStartBtn.Dispose();
            _fontGaugeTitle.Dispose();
            _fontGaugeValue.Dispose();
            _fontGaugeSub.Dispose();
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
            _sessionTelemetryPath = Path.Combine(_logsDir, $"telemetry_{stamp}.jsonl");
            var latestTelemetryPath = Path.Combine(_logsDir, "latest_telemetry.jsonl");

            // Each writer is opened in isolation so one locked file (e.g. latest_* held by a second instance)
            // never disables the others. latest_* mirrors use FileShare.Read so a concurrent instance cannot truncate them.
            _sessionLogWriter = TryOpenWriter(_sessionLogPath, FileShare.ReadWrite);
            _latestLogWriter = TryOpenWriter(latestPath, FileShare.Read);
            _sessionTelemetryWriter = TryOpenWriter(_sessionTelemetryPath, FileShare.ReadWrite);
            _latestTelemetryWriter = TryOpenWriter(latestTelemetryPath, FileShare.Read);

            var header = $"=== JP-EN Book Translator GUI Session started {DateTime.Now:yyyy-MM-dd HH:mm:ss} ===";
            try { _sessionLogWriter?.WriteLine(header); } catch { }
            try { _latestLogWriter?.WriteLine(header); } catch { }
            WriteTelemetryRecord("session_start", new { os = Environment.OSVersion.ToString(), dotnet = Environment.Version.ToString() });

            // Keep the 30 most recent GUI session logs & telemetry streams so logs/ stays tidy.
            foreach (var old in Directory.GetFiles(_logsDir, "gui_*.log").OrderByDescending(f => f).Skip(30))
            {
                try { File.Delete(old); } catch { }
            }
            foreach (var old in Directory.GetFiles(_logsDir, "telemetry_*.jsonl").OrderByDescending(f => f).Skip(30))
            {
                try { File.Delete(old); } catch { }
            }
        }
        catch { }
    }

    private static StreamWriter? TryOpenWriter(string path, FileShare share)
    {
        try
        {
            var utf8 = new System.Text.UTF8Encoding(encoderShouldEmitUTF8Identifier: false);
            return new StreamWriter(new FileStream(path, FileMode.Create, FileAccess.Write, share), utf8) { AutoFlush = true };
        }
        catch
        {
            return null;
        }
    }

    private void CloseSessionLogFiles()
    {
        lock (_logFileLock)
        {
            try { _sessionLogWriter?.Dispose(); } catch { }
            try { _latestLogWriter?.Dispose(); } catch { }
            try { _sessionTelemetryWriter?.Dispose(); } catch { }
            try { _latestTelemetryWriter?.Dispose(); } catch { }
            _sessionLogWriter = null;
            _latestLogWriter = null;
            _sessionTelemetryWriter = null;
            _latestTelemetryWriter = null;
        }
    }

    private void WriteTelemetryRecord(string kind, object data)
    {
        if (_sessionTelemetryWriter == null && _latestTelemetryWriter == null) return;
        try
        {
            var payload = new Dictionary<string, object?>
            {
                ["ts"] = DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss.fff"),
                ["kind"] = kind,
                ["data"] = data,
            };
            var json = JsonSerializer.Serialize(payload);
            lock (_logFileLock)
            {
                try { _sessionTelemetryWriter?.WriteLine(json); } catch { }
                try { _latestTelemetryWriter?.WriteLine(json); } catch { }
            }
        }
        catch { }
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

    /// <summary>
    /// Automatically grows the window on first launch so all 6 sections (Load, Settings, Progress, Instruments,
    /// Workspace Tabs, and Output Files) fit cleanly with zero vertical scrolling whenever the screen allows it.
    /// </summary>
    private void AutoFitWindowToAvoidScrolling()
    {
        if (IsDisposed || WindowState != FormWindowState.Normal || _container == null) return;
        try
        {
            var wa = Screen.FromControl(this).WorkingArea;
            int chromeW = Width - ClientSize.Width;
            int chromeH = Height - ClientSize.Height;

            // Measure natural height of all top groups at the target desktop width.
            int targetW = Math.Min(wa.Width - 20, Math.Max(Width, S(1240)));
            int clientW = Math.Max(300, targetW - chromeW);
            int contentW = Math.Max(300, clientW - _container.Padding.Horizontal);
            int groupInnerW = Math.Max(260, contentW - S(18));
            int gbHeader = TextRenderer.MeasureText("Ag", _fontNormal).Height + S(5);
            int lineH = TextRenderer.MeasureText("Ag", _fontNormal).Height;
            int monoH = TextRenderer.MeasureText("Ag", _fontMono).Height;
            int barH = Math.Max(S(18), lineH + 1);

            int topBarH = Math.Max(S(26), MeasureFlowHeight(_topRightFlow, Math.Max(180, contentW - (_lblOllamaStatus.PreferredWidth + S(10)))) + S(2));
            int loadH = gbHeader + S(38) + S(26) + S(10);
            int settingsH = gbHeader + MeasureFlowHeight(_settingsFlow, groupInnerW) + MeasureFlowHeight(_actionFlow, groupInnerW) + S(12);
            int progressH = gbHeader + S(44) + (lineH + S(2)) + (barH + S(4)) * 2 + S(6);
            int instrumentsH = gbHeader + S(50) + (monoH + S(4)) + (lineH + barH + S(4)) + S(10);

            int naturalTopH = topBarH + loadH + settingsH + progressH + instrumentsH;
            int desiredBottomH = S(350); // Generous room for Workspace Tabs (~205px) + Output Files (~140px)
            int neededClientH = naturalTopH + desiredBottomH + _container.Padding.Vertical;
            int targetH = Math.Min(wa.Height - 20, Math.Max(MinimumSize.Height, neededClientH + chromeH));

            if (targetW != Width || targetH != Height)
            {
                Size = new Size(targetW, targetH);
                Location = new Point(
                    wa.Left + Math.Max(0, (wa.Width - Width) / 2),
                    wa.Top + Math.Max(0, (wa.Height - Height) / 2));
            }
        }
        catch { }
    }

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
        int gbHeader = TextRenderer.MeasureText("Ag", _fontNormal).Height + S(5);
        int lineH = TextRenderer.MeasureText("Ag", _fontNormal).Height;
        int monoH = TextRenderer.MeasureText("Ag", _fontMono).Height;
        bool tightH = ClientSize.Height < S(660);
        int barH = Math.Max(tightH ? S(16) : S(18), lineH + 1);

        // Top utility strip (Ollama status + Check / Bench / config.yaml)
        int statusW = _lblOllamaStatus.PreferredWidth + S(10);
        int rightAvail = Math.Max(180, contentW - statusW);
        int topFlowH = MeasureFlowHeight(_topRightFlow, rightAvail);
        _pnlTopBar.Height = Math.Max(S(26), topFlowH + S(2));

        // 1. Load Book or Resume Snapshot (Drag & Drop + Snapshot Selector bar at the very top)
        int dropH = tightH ? S(32) : S(38);
        int snapBarH = S(26);
        _dropPanel.Height = dropH;
        _snapshotBar.Height = snapBarH;
        _grpLoad.Height = gbHeader + dropH + snapBarH + S(10);

        // 2. Settings & Actions (all settings grouped together + Start/Glossary/Stop row)
        int settingsFlowH = MeasureFlowHeight(_settingsFlow, groupInnerW);
        _settingsFlow.Height = settingsFlowH;
        int actionFlowH = MeasureFlowHeight(_actionFlow, groupInnerW);
        _actionFlow.Height = actionFlowH;
        _grpSettings.Height = gbHeader + settingsFlowH + actionFlowH + S(12);

        // 3. Pipeline Progress (always-visible centered 6-stage strip + status + 2 progress bars)
        int stepH = tightH ? S(40) : S(44);
        _stepStrip.Height = stepH;
        _barOverall.Height = barH;
        _barStage.Height = barH;
        _grpProgress.Height = gbHeader + stepH + (lineH + S(2)) + (barH + S(4)) * 2 + S(6);

        // 4. Instruments & System Monitor (6-tile gauges + Learned strip + CPU/RAM/GPU/VRAM)
        int gaugeH = tightH ? S(44) : S(50);
        _instrumentGrid.Height = gaugeH;
        _lblLearned.Height = monoH + S(4);
        _barCpu.Height = barH;
        _barRam.Height = barH;
        _barGpu.Height = barH;
        _barVram.Height = barH;
        int hwH = lineH + barH + S(4);
        _hwGrid.Height = hwH;
        _grpInstruments.Height = gbHeader + gaugeH + _lblLearned.Height + hwH + S(10);

        // Always reserve generous space for tabbed Workspace (Activity / Reading / Charts / Logs) + Output Files.
        int naturalTopH = _pnlTopBar.Height + _grpLoad.Height + _grpSettings.Height + _grpProgress.Height + _grpInstruments.Height;
        int minSplitH = Math.Min(S(300), Math.Max(S(264), (int)(availTotalH * 0.45)));
        int maxTopH = Math.Max(S(180), availTotalH - minSplitH);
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

        void CheckSize(string name, Control c, int minW = 20, int minH = 14)
        {
            if (c.Width < minW || c.Height < minH)
                issues.Add($"{name} too small: {c.Width}x{c.Height} (min {minW}x{minH})");
        }

        CheckControlInside("Load/DropPanel", _dropPanel, 200, 28);
        CheckControlInside("Load/SnapshotsCombo", _cmbSnapshots, 120, 18);
        CheckControlInside("Load/BrowseSnapshotsBtn", _btnBrowseSnapshots, 80, 20);
        CheckControlInside("Settings/TimeLimit", _cmbTimeLimit, 50, 18);
        CheckControlInside("Settings/GpuCap", _cmbGpuCap, 80, 18);
        CheckControlInside("Settings/StartBtn", _btnStart, 110, 24);
        CheckControlInside("Settings/StopBtn", _btnStop, 80, 24);
        CheckControlInside("Settings/TerminateBtn", _btnTerminate, 80, 24);
        CheckSize("Progress/PipelineStrip", _stepStrip, 300, 36);
        CheckSize("Instruments/TotalElapsed", _lblValTotalElapsed, 45, 14);
        CheckSize("Instruments/Etr", _lblValEtr, 45, 14);
        CheckSize("Instruments/StageElapsed", _lblValStageElapsed, 45, 14);
        CheckSize("Instruments/StageEta", _lblValStageEta, 45, 14);
        CheckSize("Instruments/Chunks", _lblValChunks, 45, 14);
        CheckSize("Instruments/Speed", _lblValSpeed, 45, 14);
        CheckSize("Instruments/LearnedLabel", _lblLearned, 150, 12);
        CheckSize("Instruments/CpuBar", _barCpu, 40, 14);
        CheckSize("Instruments/RamBar", _barRam, 40, 14);
        CheckSize("Instruments/GpuBar", _barGpu, 40, 14);
        CheckSize("Instruments/VramBar", _barVram, 40, 14);
        if (!_topHost.AutoScroll)
        {
            CheckControlInside("Instruments/Group", _grpInstruments, 200, 80);
            CheckControlInside("Instruments/CpuBar", _barCpu, 40, 14);
            CheckControlInside("Instruments/VramBar", _barVram, 40, 14);
        }
        CheckControlInside("LogsGroup", _grpLogs, 200, 75);
        CheckControlInside("WorkspaceTabs", _tabWorkspace, 200, 56);
        int origTab = _tabWorkspace.SelectedIndex;
        for (int ti = 0; ti < _tabWorkspace.TabCount; ti++)
        {
            _tabWorkspace.SelectedIndex = ti;
            _tabWorkspace.PerformLayout();
        }
        CheckControlInside("LogsBox", _rtbLogs, 200, 30);
        _tabWorkspace.SelectedIndex = Math.Max(0, origTab);
        CheckControlInside("OutputsGroup", _grpOutputs, 200, 90);
        CheckControlInside("OutputsList", _lvOutputs, 200, 48);
        CheckControlInside("Outputs/SaveAs", _btnSaveAs, 80, 20);
        CheckControlInside("Outputs/ConvertEpub", _btnConvertEpub, 80, 20);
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
        _grpLoad = (GroupBox)BuildLoadGroup();
        _grpSettings = (GroupBox)BuildSettingsGroup();
        _grpProgress = (GroupBox)BuildProgressGroup();
        _grpInstruments = (GroupBox)BuildInstrumentsGroup();

        _pnlTopBar.Dock = DockStyle.Top;
        _grpLoad.Dock = DockStyle.Top;
        _grpSettings.Dock = DockStyle.Top;
        _grpProgress.Dock = DockStyle.Top;
        _grpInstruments.Dock = DockStyle.Top;

        _topHost = new Panel
        {
            Dock = DockStyle.Top,
            AutoScroll = false
        };
        // Top-most docked control added last in WinForms z-order:
        // Visual order: TopBar -> 1. Load Book -> 2. Settings & Actions -> 3. Pipeline Progress -> 4. Instruments & System Monitor
        _topHost.Controls.Add(_grpInstruments);
        _topHost.Controls.Add(_grpProgress);
        _topHost.Controls.Add(_grpSettings);
        _topHost.Controls.Add(_grpLoad);
        _topHost.Controls.Add(_pnlTopBar);

        _container.Controls.Add(_splitMain);
        _container.Controls.Add(_topHost);

        Controls.Add(_container);
    }

    private Control BuildTopBar()
    {
        var panel = new Panel { Height = 28, Padding = new Padding(0, 0, 0, 2) };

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

        var btnCheck = new Button { Text = "Check Ollama", AutoSize = true, AutoSizeMode = AutoSizeMode.GrowAndShrink, Padding = new Padding(6, 1, 6, 1), Margin = new Padding(3, 1, 3, 1) };
        btnCheck.Click += async (_, _) => await RefreshOllamaStatusAsync();

        _btnBench.Text = "GPU Bench";
        _btnBench.AutoSize = true;
        _btnBench.AutoSizeMode = AutoSizeMode.GrowAndShrink;
        _btnBench.Padding = new Padding(6, 1, 6, 1);
        _btnBench.Margin = new Padding(3, 1, 3, 1);
        _btnBench.Click += (_, _) => LaunchBench();

        var btnConfig = new Button { Text = "config.yaml", AutoSize = true, AutoSizeMode = AutoSizeMode.GrowAndShrink, Padding = new Padding(6, 1, 6, 1), Margin = new Padding(3, 1, 0, 1) };
        btnConfig.Click += (_, _) => OpenPath(Path.Combine(_bridge.RepoRoot, "config.yaml"));

        // RightToLeft flow: rightmost controls first -> visual order: Check Ollama | GPU Bench | config.yaml
        _topRightFlow.Controls.Add(btnConfig);
        _topRightFlow.Controls.Add(_btnBench);
        _topRightFlow.Controls.Add(btnCheck);

        panel.Controls.Add(_topRightFlow);
        panel.Controls.Add(_lblOllamaStatus);
        return panel;
    }

    private Control BuildLoadGroup()
    {
        var box = new GroupBox { Text = "1. Load Book or Resume Snapshot", Height = 92, Padding = new Padding(8, 2, 8, 5) };

        _dropPanel.Dock = DockStyle.Fill;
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
            Padding = new Padding(8, 2, 8, 2)
        };
        dropLayout.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        dropLayout.RowStyles.Add(new RowStyle(SizeType.Percent, 54));
        dropLayout.RowStyles.Add(new RowStyle(SizeType.Percent, 46));
        dropLayout.Click += (_, _) => BrowseForInputFile();

        _lblDropTitle.Text = "Drop a Japanese .epub, .pdf, .txt, or .jlt_snapshot.json here (or click to browse)";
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

        // Quick Snapshot Selector & Browser bar directly below the drop zone
        _snapshotBar = new Panel { Dock = DockStyle.Bottom, Height = 26, Padding = new Padding(0, 4, 0, 0) };
        var snapGrid = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 4, RowCount = 1, Margin = new Padding(0) };
        snapGrid.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
        snapGrid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        snapGrid.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
        snapGrid.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
        snapGrid.RowStyles.Add(new RowStyle(SizeType.Percent, 100));

        var lblSnap = new Label
        {
            Text = "Resume Snapshot:",
            AutoSize = true,
            Dock = DockStyle.Fill,
            TextAlign = ContentAlignment.MiddleLeft,
            Margin = new Padding(0, 0, 6, 0)
        };

        _cmbSnapshots.Dock = DockStyle.Fill;
        _cmbSnapshots.DropDownStyle = ComboBoxStyle.DropDownList;
        _cmbSnapshots.Margin = new Padding(0, 0, 6, 0);
        _cmbSnapshots.Items.Add(new SnapshotChoice("(None — drop or browse a book above)", null));
        _cmbSnapshots.SelectedIndex = 0;
        _cmbSnapshots.SelectedIndexChanged += (_, _) => OnSnapshotComboChanged();
        _toolTip.SetToolTip(_cmbSnapshots, "Pick any saved snapshot or paused checkpoint to resume mid-phase right where you left off.");

        _btnBrowseSnapshots.Text = "Browse Snapshots...";
        _btnBrowseSnapshots.AutoSize = true;
        _btnBrowseSnapshots.AutoSizeMode = AutoSizeMode.GrowAndShrink;
        _btnBrowseSnapshots.Padding = new Padding(7, 0, 7, 0);
        _btnBrowseSnapshots.Margin = new Padding(0, 0, 4, 0);
        _btnBrowseSnapshots.Click += async (_, _) => await OpenSnapshotBrowserAsync();
        _toolTip.SetToolTip(_btnBrowseSnapshots, "Open the Snapshot Browser to inspect stage progress, export a partial DOCX, browse external snapshot files, or resume immediately.");

        _btnRefreshSnapshots.Text = "↻";
        _btnRefreshSnapshots.AutoSize = true;
        _btnRefreshSnapshots.AutoSizeMode = AutoSizeMode.GrowAndShrink;
        _btnRefreshSnapshots.Padding = new Padding(5, 0, 5, 0);
        _btnRefreshSnapshots.Margin = new Padding(0);
        _btnRefreshSnapshots.Click += async (_, _) => await RefreshSnapshotsAsync();
        _toolTip.SetToolTip(_btnRefreshSnapshots, "Refresh list of saved snapshots and resumable checkpoints.");

        snapGrid.Controls.Add(lblSnap, 0, 0);
        snapGrid.Controls.Add(_cmbSnapshots, 1, 0);
        snapGrid.Controls.Add(_btnBrowseSnapshots, 2, 0);
        snapGrid.Controls.Add(_btnRefreshSnapshots, 3, 0);
        _snapshotBar.Controls.Add(snapGrid);

        // WinForms dock z-order: Fill first (_dropPanel), then Bottom (_snapshotBar).
        box.Controls.Add(_dropPanel);
        box.Controls.Add(_snapshotBar);
        return box;
    }

    private Control BuildSettingsGroup()
    {
        var box = new GroupBox { Text = "2. Settings && Actions", Height = 92, Padding = new Padding(8, 2, 8, 5) };

        _settingsFlow = new FlowLayoutPanel
        {
            Dock = DockStyle.Top,
            Height = 28,
            FlowDirection = FlowDirection.LeftToRight,
            WrapContents = true,
            Padding = new Padding(0, 1, 0, 2)
        };

        var lblCh = new Label { Text = "Chapters:", AutoSize = true, Margin = new Padding(0, 5, 3, 2) };
        _txtChapters.Width = 48;
        _txtChapters.PlaceholderText = "all";
        _txtChapters.Margin = new Padding(0, 2, 8, 2);

        var lblSkip = new Label { Text = "Skip:", AutoSize = true, Margin = new Padding(0, 5, 3, 2) };
        _txtSkip.Width = 44;
        _txtSkip.PlaceholderText = "1,2";
        _txtSkip.Margin = new Padding(0, 2, 8, 2);

        var lblGl = new Label { Text = "Glossary:", AutoSize = true, Margin = new Padding(0, 5, 3, 2) };
        _cmbGlossary.Width = 128;
        _cmbGlossary.DropDownStyle = ComboBoxStyle.DropDownList;
        _cmbGlossary.Margin = new Padding(0, 2, 8, 2);

        var lblCap = new Label { Text = "GPU Cap:", AutoSize = true, Margin = new Padding(0, 5, 3, 2) };
        _cmbGpuCap.DropDownStyle = ComboBoxStyle.DropDownList;
        _cmbGpuCap.Width = 122;
        _cmbGpuCap.Margin = new Padding(0, 2, 8, 2);
        _cmbGpuCap.Items.AddRange(new object[]
        {
            new GpuCapChoice("65% (Ultra Smooth)", 65),
            new GpuCapChoice("80% (Balanced)", 80),
            new GpuCapChoice("90% (Fast)", 90),
            new GpuCapChoice("100% (Max Speed)", 100)
        });
        _cmbGpuCap.SelectedIndex = 1;

        var lblLimit = new Label { Text = "Time Limit:", AutoSize = true, Margin = new Padding(0, 5, 3, 2) };
        _cmbTimeLimit.DropDownStyle = ComboBoxStyle.DropDown;
        _cmbTimeLimit.Width = 82;
        _cmbTimeLimit.Margin = new Padding(0, 2, 8, 2);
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

        _chkBilingual.Text = "Review YAML";
        _chkBilingual.AutoSize = true;
        _chkBilingual.Checked = true;
        _chkBilingual.Margin = new Padding(0, 4, 8, 2);

        _chkFresh.Text = "Fresh";
        _chkFresh.AutoSize = true;
        _chkFresh.Margin = new Padding(0, 4, 8, 2);

        _chkOnlineVocab.Text = "Check online vocab";
        _chkOnlineVocab.AutoSize = true;
        _chkOnlineVocab.Checked = true;
        _chkOnlineVocab.Margin = new Padding(0, 4, 10, 2);
        _toolTip.SetToolTip(_chkOnlineVocab, "Budgeted online spelling check (Fandom Wiki / Wikipedia / Wikidata, cached locally). Uncheck for 100% offline mode (--offline).");

        _chkPreventSleep.Text = "Prevent sleep";
        _chkPreventSleep.AutoSize = true;
        _chkPreventSleep.Checked = true;
        _chkPreventSleep.Margin = new Padding(0, 4, 8, 2);
        _toolTip.SetToolTip(_chkPreventSleep, "Keep Windows awake while a translation or overnight schedule is active.");

        _chkScheduleWindow.Text = "Run between";
        _chkScheduleWindow.AutoSize = true;
        _chkScheduleWindow.Margin = new Padding(0, 4, 3, 2);
        _toolTip.SetToolTip(_chkScheduleWindow, "Overnight window: waits until start time, and automatically stops & saves a resume snapshot when end time arrives.");

        _txtSchedStart.Text = "23:00";
        _txtSchedStart.Width = 44;
        _txtSchedStart.Margin = new Padding(0, 2, 2, 2);
        var lblDash = new Label { Text = "–", AutoSize = true, Margin = new Padding(0, 5, 2, 2) };
        _txtSchedEnd.Text = "07:00";
        _txtSchedEnd.Width = 44;
        _txtSchedEnd.Margin = new Padding(0, 2, 8, 2);

        var lblWhenDone = new Label { Text = "When done:", AutoSize = true, Margin = new Padding(0, 5, 3, 2) };
        _cmbWhenDone.DropDownStyle = ComboBoxStyle.DropDownList;
        _cmbWhenDone.Width = 104;
        _cmbWhenDone.Margin = new Padding(0, 2, 0, 2);
        _cmbWhenDone.Items.AddRange(new object[] { "Do nothing", "Sleep PC", "Shut down PC" });
        _cmbWhenDone.SelectedIndex = 0;
        _toolTip.SetToolTip(_cmbWhenDone, "Unattended post-run power action (with a 30-second cancellable countdown before sleeping or shutting down).");

        _settingsFlow.Controls.AddRange(new Control[]
        {
            lblCh, _txtChapters, lblSkip, _txtSkip, lblGl, _cmbGlossary,
            lblCap, _cmbGpuCap, lblLimit, _cmbTimeLimit,
            _chkBilingual, _chkFresh, _chkOnlineVocab,
            _chkPreventSleep, _chkScheduleWindow, _txtSchedStart, lblDash, _txtSchedEnd,
            lblWhenDone, _cmbWhenDone
        });

        var divider = new Panel
        {
            Dock = DockStyle.Top,
            Height = 1,
            BackColor = Color.FromArgb(215, 219, 226),
            Margin = new Padding(0, 2, 0, 2)
        };

        _actionFlow = new FlowLayoutPanel
        {
            Dock = DockStyle.Fill,
            FlowDirection = FlowDirection.LeftToRight,
            WrapContents = true,
            Padding = new Padding(0, 4, 0, 0)
        };

        _btnStart.Text = "▶  Start Translation";
        _btnStart.Font = _fontStartBtn;
        _btnStart.AutoSize = true;
        _btnStart.AutoSizeMode = AutoSizeMode.GrowAndShrink;
        _btnStart.MinimumSize = new Size(148, 28);
        _btnStart.FlatStyle = FlatStyle.Flat;
        _btnStart.FlatAppearance.BorderSize = 1;
        _btnStart.FlatAppearance.MouseOverBackColor = Color.FromArgb(44, 214, 90);
        _btnStart.FlatAppearance.MouseDownBackColor = Color.FromArgb(22, 162, 62);
        _btnStart.Padding = new Padding(11, 2, 11, 2);
        _btnStart.Margin = new Padding(0, 0, 6, 2);
        _btnStart.Cursor = Cursors.Hand;
        _btnStart.Enabled = false;
        _btnStart.Click += (_, _) => LaunchJob(glossaryOnly: false);
        _toolTip.SetToolTip(_btnStart, "Start translating the selected book, or resume the loaded snapshot from the exact chunk where you stopped.");

        _btnGlossaryOnly.Text = "Mine Glossary";
        _btnGlossaryOnly.AutoSize = true;
        _btnGlossaryOnly.AutoSizeMode = AutoSizeMode.GrowAndShrink;
        _btnGlossaryOnly.MinimumSize = new Size(92, 28);
        _btnGlossaryOnly.Padding = new Padding(7, 2, 7, 2);
        _btnGlossaryOnly.Margin = new Padding(0, 0, 10, 2);
        _btnGlossaryOnly.Enabled = false;
        _btnGlossaryOnly.Click += (_, _) => LaunchJob(glossaryOnly: true);
        _toolTip.SetToolTip(_btnGlossaryOnly, "Extract and inspect glossary.yaml without translating the book yet.");

        _btnStop.Text = "■  Stop & Save";
        _btnStop.Font = _fontStartBtn;
        _btnStop.AutoSize = true;
        _btnStop.AutoSizeMode = AutoSizeMode.GrowAndShrink;
        _btnStop.MinimumSize = new Size(114, 28);
        _btnStop.FlatStyle = FlatStyle.Flat;
        _btnStop.FlatAppearance.BorderSize = 1;
        _btnStop.FlatAppearance.MouseOverBackColor = Color.FromArgb(234, 138, 18);
        _btnStop.FlatAppearance.MouseDownBackColor = Color.FromArgb(180, 96, 8);
        _btnStop.Padding = new Padding(9, 2, 9, 2);
        _btnStop.Margin = new Padding(0, 0, 6, 2);
        _btnStop.Cursor = Cursors.Hand;
        _btnStop.Enabled = false;
        _btnStop.Click += async (_, _) => await HandleGracefulStopClickAsync();
        _toolTip.SetToolTip(_btnStop, "Finish active chunk, export ready translated pages as _partial.docx, and save a .jlt_snapshot.json so you can resume mid-phase later.");

        _btnTerminate.Text = "✕  Terminate";
        _btnTerminate.Font = _fontStartBtn;
        _btnTerminate.AutoSize = true;
        _btnTerminate.AutoSizeMode = AutoSizeMode.GrowAndShrink;
        _btnTerminate.MinimumSize = new Size(104, 28);
        _btnTerminate.FlatStyle = FlatStyle.Flat;
        _btnTerminate.FlatAppearance.BorderSize = 1;
        _btnTerminate.FlatAppearance.MouseOverBackColor = Color.FromArgb(242, 62, 62);
        _btnTerminate.FlatAppearance.MouseDownBackColor = Color.FromArgb(182, 28, 28);
        _btnTerminate.Padding = new Padding(9, 2, 9, 2);
        _btnTerminate.Margin = new Padding(0, 0, 0, 2);
        _btnTerminate.Cursor = Cursors.Hand;
        _btnTerminate.Enabled = false;
        _btnTerminate.Click += async (_, _) => await HandleTerminateClickAsync();
        _toolTip.SetToolTip(_btnTerminate, "Immediately abort an accidental run, unload VRAM, and delete any output files created by this run.");

        _actionFlow.Controls.AddRange(new Control[] { _btnStart, _btnGlossaryOnly, _btnStop, _btnTerminate });

        // WinForms dock z-order: Fill first, then divider, then top settings flow.
        box.Controls.Add(_actionFlow);
        box.Controls.Add(divider);
        box.Controls.Add(_settingsFlow);
        return box;
    }

    private Control BuildProgressGroup()
    {
        var box = new GroupBox { Text = "3. Pipeline Progress", Height = 128, Padding = new Padding(8, 2, 8, 5) };

        _stepStrip.Dock = DockStyle.Top;
        _stepStrip.Height = 44;
        _stepStrip.AttachToolTip(_toolTip);
        BuildStepLabels(DefaultPipelineStages);

        var grid = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 2, RowCount = 3 };
        grid.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
        grid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        grid.RowStyles.Add(new RowStyle(SizeType.Percent, 30)); // Status + Model
        grid.RowStyles.Add(new RowStyle(SizeType.Percent, 35)); // Overall bar
        grid.RowStyles.Add(new RowStyle(SizeType.Percent, 35)); // Stage bar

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

        box.Controls.Add(grid);
        box.Controls.Add(_stepStrip);
        return box;
    }

    private Panel CreateGaugeBox(string caption, Label valLabel, Label subLabel, Color valColor, bool isLast = false)
    {
        var card = new Panel
        {
            Dock = DockStyle.Fill,
            BorderStyle = BorderStyle.FixedSingle,
            BackColor = Color.FromArgb(248, 249, 251),
            Padding = new Padding(5, 2, 5, 2),
            Margin = new Padding(0, 1, isLast ? 0 : 5, 2)
        };

        var inner = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            ColumnCount = 1,
            RowCount = 3,
            BackColor = Color.Transparent,
            Margin = new Padding(0)
        };
        inner.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        inner.RowStyles.Add(new RowStyle(SizeType.Percent, 28));
        inner.RowStyles.Add(new RowStyle(SizeType.Percent, 44));
        inner.RowStyles.Add(new RowStyle(SizeType.Percent, 28));

        var lblCap = new Label
        {
            Text = caption,
            Font = _fontGaugeTitle,
            ForeColor = Color.FromArgb(95, 102, 112),
            Dock = DockStyle.Fill,
            TextAlign = ContentAlignment.BottomLeft,
            AutoEllipsis = true,
            Margin = new Padding(0)
        };

        valLabel.Font = _fontGaugeValue;
        valLabel.ForeColor = valColor;
        valLabel.Dock = DockStyle.Fill;
        valLabel.TextAlign = ContentAlignment.MiddleLeft;
        valLabel.AutoEllipsis = true;
        valLabel.Margin = new Padding(0);

        subLabel.Font = _fontGaugeSub;
        subLabel.ForeColor = Color.FromArgb(110, 116, 125);
        subLabel.Dock = DockStyle.Fill;
        subLabel.TextAlign = ContentAlignment.TopLeft;
        subLabel.AutoEllipsis = true;
        subLabel.Margin = new Padding(0);

        inner.Controls.Add(lblCap, 0, 0);
        inner.Controls.Add(valLabel, 0, 1);
        inner.Controls.Add(subLabel, 0, 2);
        card.Controls.Add(inner);
        return card;
    }

    private Control BuildInstrumentsGroup()
    {
        var box = new GroupBox { Text = "4. Instruments && System Monitor", Height = 128, Padding = new Padding(8, 2, 8, 5) };

        // Row 1: 6-column classic readout instrument panel
        _instrumentGrid = new TableLayoutPanel
        {
            Dock = DockStyle.Top,
            Height = 50,
            ColumnCount = 6,
            RowCount = 1,
            Margin = new Padding(0)
        };
        _instrumentGrid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 16.5f)); // Total Elapsed
        _instrumentGrid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 18.5f)); // ETR
        _instrumentGrid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 16.5f)); // Stage Elapsed
        _instrumentGrid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 16.5f)); // Stage ETA
        _instrumentGrid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 16.0f)); // Chunks
        _instrumentGrid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 16.0f)); // Speed
        _instrumentGrid.RowStyles.Add(new RowStyle(SizeType.Percent, 100));

        _lblValTotalElapsed.Text = "00:00";
        _lblSubTotalElapsed.Text = "session run time";
        _lblValEtr.Text = "-";
        _lblSubEtr.Text = "est. finish";
        _lblValStageElapsed.Text = "00:00";
        _lblSubStageElapsed.Text = "active stage";
        _lblValStageEta.Text = "-";
        _lblSubStageEta.Text = "stage left";
        _lblValChunks.Text = "0 / 0";
        _lblSubChunks.Text = "stage chunks";
        _lblValSpeed.Text = "-";
        _lblSubSpeed.Text = "tokens / sec";

        _instrumentGrid.Controls.Add(CreateGaugeBox("TOTAL ELAPSED", _lblValTotalElapsed, _lblSubTotalElapsed, Color.FromArgb(20, 70, 140)), 0, 0);
        _instrumentGrid.Controls.Add(CreateGaugeBox("ETR (REMAINING)", _lblValEtr, _lblSubEtr, Color.FromArgb(20, 70, 140)), 1, 0);
        _instrumentGrid.Controls.Add(CreateGaugeBox("STAGE ELAPSED", _lblValStageElapsed, _lblSubStageElapsed, Color.FromArgb(40, 45, 52)), 2, 0);
        _instrumentGrid.Controls.Add(CreateGaugeBox("STAGE ETA", _lblValStageEta, _lblSubStageEta, Color.FromArgb(40, 45, 52)), 3, 0);
        _instrumentGrid.Controls.Add(CreateGaugeBox("STAGE CHUNKS", _lblValChunks, _lblSubChunks, Color.FromArgb(30, 85, 60)), 4, 0);
        _instrumentGrid.Controls.Add(CreateGaugeBox("SPEED", _lblValSpeed, _lblSubSpeed, Color.FromArgb(30, 85, 60), isLast: true), 5, 0);

        // Row 2: Learned This Pass + KB Total readout
        _lblLearned.Text = "Learned This Pass: 0 terms, 0 phrases  |  KB Total: 0 terms, 0 phrases";
        _lblLearned.Font = _fontMono;
        _lblLearned.ForeColor = Color.FromArgb(30, 95, 60);
        _lblLearned.Dock = DockStyle.Top;
        _lblLearned.Height = 19;
        _lblLearned.TextAlign = ContentAlignment.MiddleLeft;
        _lblLearned.AutoEllipsis = true;
        _lblLearned.Padding = new Padding(1, 2, 0, 0);

        // Row 3: Hardware Telemetry (CPU, RAM, GPU, VRAM, GPU Name)
        _hwGrid = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 5, RowCount = 2, Margin = new Padding(0) };
        _hwGrid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 16)); // CPU
        _hwGrid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 23)); // RAM
        _hwGrid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 16)); // GPU
        _hwGrid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 26)); // VRAM
        _hwGrid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 19)); // GPU Name
        _hwGrid.RowStyles.Add(new RowStyle(SizeType.Percent, 46));
        _hwGrid.RowStyles.Add(new RowStyle(SizeType.Percent, 54));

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

        _hwGrid.Controls.Add(_lblCpuText, 0, 0);
        _hwGrid.Controls.Add(_lblRamText, 1, 0);
        _hwGrid.Controls.Add(_lblGpuText, 2, 0);
        _hwGrid.Controls.Add(_lblVramText, 3, 0);
        _hwGrid.Controls.Add(_lblGpuName, 4, 0);
        _hwGrid.SetRowSpan(_lblGpuName, 2);

        _hwGrid.Controls.Add(_barCpu, 0, 1);
        _hwGrid.Controls.Add(_barRam, 1, 1);
        _hwGrid.Controls.Add(_barGpu, 2, 1);
        _hwGrid.Controls.Add(_barVram, 3, 1);

        // WinForms dock z-order: Fill first (hwGrid), then learned strip, then top instrumentGrid.
        box.Controls.Add(_hwGrid);
        box.Controls.Add(_lblLearned);
        box.Controls.Add(_instrumentGrid);
        return box;
    }

    private Control BuildLogsGroup()
    {
        var box = new GroupBox { Text = "5. Activity, Live Reading Pane && Telemetry", Dock = DockStyle.Fill, Padding = new Padding(8, 2, 8, 5) };

        _tabWorkspace.Dock = DockStyle.Fill;
        _tabWorkspace.Font = _fontNormal;

        // Tab 1: Activity Feed (actionable errors + suggested fixes + Copy Diagnostics)
        var tabActivity = new TabPage("Activity Feed") { BackColor = Color.White, Padding = new Padding(3) };
        _activityFeed.Dock = DockStyle.Fill;
        _activityFeed.OnPullModelRequested += async tag => await PullModelFixAsync(tag);
        _activityFeed.OnStartOllamaRequested += async () => await StartOllamaFixAsync();
        _activityFeed.OnOpenConfigRequested += () => OpenPath(Path.Combine(_bridge.RepoRoot, "config.yaml"));
        _activityFeed.OnBuildDiagnostics += BuildDiagnosticsBundle;
        tabActivity.Controls.Add(_activityFeed);

        // Tab 2: Live Reading Pane (throttled heatmap + side-by-side JP | T1 | T2 | T3 | Judge | Final | Glossary & QA)
        var tabReading = new TabPage("Live Reading Pane") { BackColor = Color.White, Padding = new Padding(3) };
        _readingPane.Dock = DockStyle.Fill;
        _readingPane.AttachToolTip(_toolTip);
        tabReading.Controls.Add(_readingPane);

        // Tab 3: Wave Timeline, tok/s Sparkline & VRAM Graph + Open Telemetry file button
        var tabCharts = new TabPage("Wave & Graphs") { BackColor = Color.White, Padding = new Padding(3) };
        var chartBar = new FlowLayoutPanel
        {
            Dock = DockStyle.Top,
            Height = 26,
            FlowDirection = FlowDirection.RightToLeft,
            WrapContents = false,
            BackColor = SystemColors.Control,
            Padding = new Padding(0, 1, 0, 1)
        };
        var btnOpenTelem = new Button
        {
            Text = "Open Telemetry Log",
            AutoSize = true,
            AutoSizeMode = AutoSizeMode.GrowAndShrink,
            Padding = new Padding(6, 0, 6, 0),
            Margin = new Padding(3, 0, 0, 0)
        };
        btnOpenTelem.Click += (_, _) =>
        {
            var latestT = Path.Combine(_logsDir, "latest_telemetry.jsonl");
            if (File.Exists(latestT)) OpenPath(latestT);
            else { Directory.CreateDirectory(_logsDir); OpenPath(_logsDir); }
        };
        var lblTelemNote = new Label
        {
            Text = "Auto-saved to logs/latest_telemetry.jsonl",
            AutoSize = true,
            ForeColor = SystemColors.GrayText,
            Margin = new Padding(0, 4, 8, 0)
        };
        chartBar.Controls.AddRange(new Control[] { btnOpenTelem, lblTelemNote });
        _charts.Dock = DockStyle.Fill;
        tabCharts.Controls.Add(_charts);
        tabCharts.Controls.Add(chartBar);

        // Tab 4: Raw Logs (full colored transcript preserved)
        var tabRawLogs = new TabPage("Raw Logs") { BackColor = Color.White, Padding = new Padding(3) };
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
        btnClear.Click += (_, _) => { _logHistory.Clear(); _rtbLogs.Clear(); _rtbLineCount = 0; };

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

        tabRawLogs.Controls.Add(_rtbLogs);
        tabRawLogs.Controls.Add(bar);

        _tabWorkspace.TabPages.AddRange(new[] { tabActivity, tabReading, tabCharts, tabRawLogs });
        box.Controls.Add(_tabWorkspace);
        return box;
    }

    private Control BuildOutputsGroup()
    {
        var box = new GroupBox { Text = "6. Output Files (Drag divider above to resize)", Dock = DockStyle.Fill, Padding = new Padding(8, 2, 8, 5) };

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

        _btnConvertEpub.Text = "Convert to EPUB";
        _btnConvertEpub.AutoSize = true;
        _btnConvertEpub.AutoSizeMode = AutoSizeMode.GrowAndShrink;
        _btnConvertEpub.Padding = new Padding(6, 1, 6, 1);
        _btnConvertEpub.Margin = new Padding(0, 1, 5, 1);
        _btnConvertEpub.Enabled = true;
        _btnConvertEpub.Click += async (_, _) => await ConvertSelectedOutputToEpubAsync();
        _toolTip.SetToolTip(_btnConvertEpub, "Convert the selected .docx output to an .epub e-book (or pick an existing .docx from output/). Only runs when you click this button.");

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

        bar.Controls.AddRange(new Control[] { _btnSaveAs, _btnConvertEpub, _btnOpenFile, _btnOpenFolder, btnClearOut, btnAllOutputs });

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
        _stepStrip.SetStages(stageKeys);
    }

    private void SetStepState(string stageKey, string state, string? note = null)
    {
        _stepStrip.SetStepState(stageKey, state, note);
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
            _charts.RecordVram(s.VramUsedGb, s.VramTotalGb);
            _lastTelemetrySummary = $"GPU: {s.GpuName} | CPU {s.CpuPct:F0}% | RAM {s.RamUsedGb:F1}/{s.RamTotalGb:F1} GB | GPU {s.GpuPct:F0}% | VRAM {s.VramUsedGb:F1}/{s.VramTotalGb:F1} GB";
            var nowUtc = DateTime.UtcNow;
            int minIntervalSec = _jobActive ? 3 : 15;
            if ((nowUtc - _lastHwTelemetryWriteUtc).TotalSeconds >= minIntervalSec)
            {
                _lastHwTelemetryWriteUtc = nowUtc;
                WriteTelemetryRecord("hardware", new
                {
                    cpu_pct = s.CpuPct,
                    ram_used_gb = s.RamUsedGb,
                    ram_total_gb = s.RamTotalGb,
                    gpu_pct = s.GpuPct,
                    vram_used_gb = s.VramUsedGb,
                    vram_total_gb = s.VramTotalGb,
                    gpu_name = s.GpuName,
                    job_active = _jobActive,
                });
            }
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
        bool loaded = !string.IsNullOrEmpty(_selectedFile) || !string.IsNullOrEmpty(_selectedSnapshotPath);
        var borderColor = _isDraggingOver
            ? Color.FromArgb(40, 120, 210)
            : (!string.IsNullOrEmpty(_selectedSnapshotPath)
                ? Color.FromArgb(204, 138, 24)
                : (loaded ? Color.FromArgb(46, 145, 72) : Color.FromArgb(165, 170, 178)));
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
            Title = "Select a Japanese Book or Resume Snapshot",
            Filter = "Books & Snapshots (*.epub;*.pdf;*.txt;*.md;*.jlt_snapshot.json)|*.epub;*.pdf;*.txt;*.md;*.jlt_snapshot.json|Resume Snapshots (*.jlt_snapshot.json)|*.jlt_snapshot.json|All Files (*.*)|*.*"
        };
        var booksDir = Path.Combine(_bridge.RepoRoot, "books");
        if (Directory.Exists(booksDir)) dlg.InitialDirectory = booksDir;
        if (dlg.ShowDialog(this) == DialogResult.OK)
            await SelectInputFileAsync(dlg.FileName);
    }

    private sealed record SnapshotChoice(string Label, SnapshotItem? Item)
    {
        public override string ToString() => Label;
    }

    private async Task RefreshSnapshotsAsync(string? selectTarget = null)
    {
        if (IsDisposed) return;
        try
        {
            var found = await _bridge.ListSnapshotsAsync();
            if (IsDisposed) return;
            _discoveredSnapshots = found;

            _updatingSnapshotCombo = true;
            try
            {
                var keepTarget = selectTarget ?? _selectedSnapshotPath;
                _cmbSnapshots.Items.Clear();
                _cmbSnapshots.Items.Add(new SnapshotChoice("(None — drop or browse a book above)", null));
                int selIdx = 0;

                foreach (var it in found)
                {
                    var kindTag = it.Completed
                        ? "Done"
                        : (it.Kind.Equals("snapshot", StringComparison.OrdinalIgnoreCase) ? "Snapshot" : "Checkpoint");
                    var stageShort = StageDisplayName(it.StoppedStage);
                    var label = $"[{it.OverallPct:F0}% · {stageShort}] {it.DisplayTitle}  ({kindTag} · {it.SavedAt})";
                    int idx = _cmbSnapshots.Items.Add(new SnapshotChoice(label, it));
                    if (!string.IsNullOrWhiteSpace(keepTarget) &&
                        (string.Equals(it.Target, keepTarget, StringComparison.OrdinalIgnoreCase) ||
                         string.Equals(it.SnapshotPath, keepTarget, StringComparison.OrdinalIgnoreCase)))
                    {
                        selIdx = idx;
                    }
                }
                _cmbSnapshots.SelectedIndex = selIdx;
            }
            finally
            {
                _updatingSnapshotCombo = false;
            }
        }
        catch { }
    }

    private void OnSnapshotComboChanged()
    {
        if (_updatingSnapshotCombo || _bridge.IsRunning) return;
        if (_cmbSnapshots.SelectedItem is SnapshotChoice sc)
        {
            if (sc.Item != null)
            {
                ApplySnapshotItem(sc.Item, syncCombo: false);
            }
            else if (!string.IsNullOrEmpty(_selectedSnapshotPath))
            {
                _selectedSnapshotPath = null;
                if (string.IsNullOrEmpty(_selectedFile))
                {
                    _lblDropTitle.Text = "Drop a Japanese .epub, .pdf, .txt, or .jlt_snapshot.json here (or click to browse)";
                    _lblDropSub.Text = "No file selected.";
                    BuildStepLabels(DefaultPipelineStages);
                    _lblStage.Text = "Status: Idle";
                    _lblStage.ForeColor = SystemColors.ControlText;
                }
                _dropPanel.Invalidate();
                UpdateRunButtons();
            }
        }
    }

    private async Task OpenSnapshotBrowserAsync()
    {
        if (_bridge.IsRunning) return;
        using var dlg = new SnapshotBrowserDialog(_bridge, _discoveredSnapshots);
        var res = dlg.ShowDialog(this);
        await RefreshSnapshotsAsync(dlg.SelectedSnapshot?.Target ?? dlg.BrowsedExternalFile);
        if (res != DialogResult.OK) return;

        if (dlg.SelectedSnapshot != null)
        {
            ApplySnapshotItem(dlg.SelectedSnapshot, syncCombo: true);
            if (dlg.StartImmediately)
                LaunchJob(glossaryOnly: false);
        }
        else if (!string.IsNullOrWhiteSpace(dlg.BrowsedExternalFile))
        {
            SelectSnapshotFile(dlg.BrowsedExternalFile);
        }
    }

    private void ApplySnapshotItem(SnapshotItem it, bool syncCombo)
    {
        _selectedSnapshotPath = it.Target;
        _selectedFile = null;
        _lastInspectEstSec = null;
        _txtChapters.Text = it.ChaptersSpec;
        _txtSkip.Text = it.SkipSpec;
        _chkBilingual.Checked = it.Bilingual;
        _chkFresh.Checked = false;

        var kindTag = it.Kind.Equals("snapshot", StringComparison.OrdinalIgnoreCase) ? "SNAPSHOT" : "CHECKPOINT";
        _lblDropTitle.Text = $"{kindTag}: {it.DisplayTitle}  ({it.OverallPct:F0}%)";
        _lblDropSub.Text = $"Stage: {StageDisplayName(it.StoppedStage)} | {it.ProgressSummary} | {it.TranslatedBlocks:N0}/{it.TotalBlocks:N0} lines ready — click 'Resume Snapshot' to continue";
        _dropPanel.Invalidate();

        // Reflect saved stage completion directly on PipelineStrip
        BuildStepLabels(DefaultPipelineStages);
        if (it.GlossaryBuilt)
            SetStepState("Glossary Mining", "done");
        if (it.TotalChunks > 0)
        {
            void MarkStage(string dictKey, string stageKey)
            {
                if (it.StageChunks.TryGetValue(dictKey, out int n))
                {
                    if (n >= it.TotalChunks) SetStepState(stageKey, "done");
                    else if (n > 0)
                    {
                        SetStepState(stageKey, "running", $"Resuming at {n}/{it.TotalChunks}");
                        _stepStrip.SetStepProgress(stageKey, n * 100.0 / it.TotalChunks);
                    }
                }
            }
            MarkStage("translate:fidelity", "Translate (fidelity)");
            MarkStage("translate:literary", "Translate (literary)");
            MarkStage("translate:balanced", "Translate (balanced)");
            MarkStage("judge", "Judge & Synthesize");
            MarkStage("edit", "Editorial Pass");
        }

        if (syncCombo)
        {
            _updatingSnapshotCombo = true;
            try
            {
                for (int i = 0; i < _cmbSnapshots.Items.Count; i++)
                {
                    if (_cmbSnapshots.Items[i] is SnapshotChoice sc && sc.Item != null &&
                        (string.Equals(sc.Item.Target, it.Target, StringComparison.OrdinalIgnoreCase) ||
                         string.Equals(sc.Item.ProjDir, it.ProjDir, StringComparison.OrdinalIgnoreCase)))
                    {
                        _cmbSnapshots.SelectedIndex = i;
                        break;
                    }
                }
            }
            finally
            {
                _updatingSnapshotCombo = false;
            }
        }

        _lblStage.Text = $"Ready to resume '{it.DisplayTitle}' — {it.ProgressSummary}";
        _lblStage.ForeColor = Color.FromArgb(145, 90, 12);
        AppendLog("STAGE", $"Selected {kindTag.ToLowerInvariant()} for '{it.DisplayTitle}' ({it.ProgressSummary}).");
        UpdateRunButtons();
    }

    private void SelectSnapshotFile(string path)
    {
        try
        {
            var json = File.ReadAllText(path);
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;

            var titleEn = GetStr(root, "title_en");
            var titleJp = GetStr(root, "title", Path.GetFileNameWithoutExtension(path));
            var displayTitle = !string.IsNullOrWhiteSpace(titleEn) ? titleEn : titleJp;
            var progSummary = GetStr(root, "progress_summary", "checkpoint saved");
            var stoppedStage = GetStr(root, "stopped_stage", "paused");
            var totalChunks = GetInt(root, "total_chunks");
            var totalBlocks = GetInt(root, "total_blocks");
            var transBlocks = GetInt(root, "translated_blocks");
            var chSpec = GetStr(root, "chapters_spec");
            var skipSpec = GetStr(root, "skip_spec");
            bool biling = !root.TryGetProperty("bilingual", out var bEl) || bEl.ValueKind != JsonValueKind.False;

            _selectedSnapshotPath = path;
            _selectedFile = null;
            _lastInspectEstSec = null;
            _txtChapters.Text = chSpec;
            _txtSkip.Text = skipSpec;
            _chkBilingual.Checked = biling;
            _chkFresh.Checked = false;

            _lblDropTitle.Text = $"SNAPSHOT: {displayTitle}  ({Path.GetFileName(path)})";
            _lblDropSub.Text = $"Stopped at {StageDisplayName(stoppedStage)} | {progSummary} | {transBlocks:N0}/{totalBlocks:N0} lines ready — click 'Resume Snapshot' to continue";
            _dropPanel.Invalidate();

            // Reflect already-completed stages in PipelineStrip right away
            BuildStepLabels(DefaultPipelineStages);
            if (root.TryGetProperty("glossary_built", out var gbEl) && gbEl.ValueKind == JsonValueKind.True)
                SetStepState("Glossary Mining", "done");
            if (totalChunks > 0 && root.TryGetProperty("stage_chunks", out var scEl) && scEl.ValueKind == JsonValueKind.Object)
            {
                void MarkStage(string jsonKey, string stageKey)
                {
                    if (scEl.TryGetProperty(jsonKey, out var valEl) && valEl.ValueKind == JsonValueKind.Number)
                    {
                        int n = valEl.GetInt32();
                        if (n >= totalChunks) SetStepState(stageKey, "done");
                        else if (n > 0)
                        {
                            SetStepState(stageKey, "running", $"Resuming at {n}/{totalChunks}");
                            _stepStrip.SetStepProgress(stageKey, n * 100.0 / totalChunks);
                        }
                    }
                }
                MarkStage("translate:fidelity", "Translate (fidelity)");
                MarkStage("translate:literary", "Translate (literary)");
                MarkStage("translate:balanced", "Translate (balanced)");
                MarkStage("judge", "Judge & Synthesize");
                MarkStage("edit", "Editorial Pass");
            }

            _lblStage.Text = $"Snapshot Loaded — Ready to resume ({progSummary})";
            _lblStage.ForeColor = Color.FromArgb(145, 90, 12);
            AppendLog("STAGE", $"Loaded resume snapshot '{Path.GetFileName(path)}' for '{displayTitle}' ({progSummary}).");
            UpdateRunButtons();
        }
        catch (Exception ex)
        {
            AppendLog("ERROR", $"Could not read snapshot '{path}': {ex.Message}");
            MessageBox.Show($"Could not read snapshot file:\n{ex.Message}", "Invalid Snapshot", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
    }

    private async Task SelectInputFileAsync(string path)
    {
        int seq = ++_inspectSeq;
        if (IsSnapshotFile(path))
        {
            SelectSnapshotFile(path);
            return;
        }

        _selectedSnapshotPath = null;
        _selectedFile = path;
        if (_cmbSnapshots.Items.Count > 0)
        {
            _updatingSnapshotCombo = true;
            try { _cmbSnapshots.SelectedIndex = 0; }
            finally { _updatingSnapshotCombo = false; }
        }
        _lblDropTitle.Text = Path.GetFileName(path);
        _lblDropSub.Text = "Inspecting document...";
        _dropPanel.Invalidate();
        UpdateRunButtons();

        AppendLog("INFO", $"Selected file: {path}");
        try
        {
            var info = await _bridge.InspectFileAsync(path, _txtChapters.Text, _txtSkip.Text);
            if (IsDisposed || seq != _inspectSeq)
                return;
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
            if (IsDisposed || seq != _inspectSeq)
                return;
            _lblDropSub.Text = path;
            AppendLog("WARNING", $"Inspect failed: {ex.Message}");
        }
    }

    private static bool IsSnapshotFile(string path)
        => File.Exists(path) && path.EndsWith(SnapshotSuffix, StringComparison.OrdinalIgnoreCase);

    private static bool IsSupportedFile(string path)
        => File.Exists(path) && (IsSnapshotFile(path) || SupportedExts.Contains(Path.GetExtension(path).ToLowerInvariant()));

    private void LaunchBench()
    {
        if (_bridge.IsRunning) return;
        _barOverall.Value = 0;
        _barStage.Value = 0;
        _lblStage.Text = "Running GPU hardware validation (bench)...";
        _lblModel.Text = "";

        var now = DateTime.UtcNow;
        _isBenchRun = true;
        _jobActive = true;
        _sawDoneEvent = false;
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
            _isBenchRun = false;
            _jobActive = false;
            _clockTimer.Stop();
            UpdateRunButtons();
            AppendLog("ERROR", ex.Message);
        }
    }

    // Job launch, Stop & Save, Terminate & IPC events
    private void LaunchJob(bool glossaryOnly)
    {
        bool resumingSnap = !glossaryOnly && !string.IsNullOrEmpty(_selectedSnapshotPath);
        if (!resumingSnap && string.IsNullOrEmpty(_selectedFile)) return;

        // Overnight schedule check: if user enabled 'Run between' and we are outside the window, queue & wait cleanly.
        if (_chkScheduleWindow.Checked && TryParseScheduleWindow(out var sStart, out var sEnd) && !IsInsideScheduleWindow(DateTime.Now.TimeOfDay, sStart, sEnd))
        {
            _waitingForSchedule = true;
            _scheduledGlossaryOnly = glossaryOnly;
            _scheduleStopTriggered = false;
            SleepPreventer.SetActive(_chkPreventSleep.Checked);
            TaskbarProgress.SetState(Handle, TaskbarProgress.State.Paused);
            _lblStage.Text = $"Scheduled — waiting for {sStart:hh\\:mm} (window {sStart:hh\\:mm}–{sEnd:hh\\:mm})";
            _lblStage.ForeColor = Color.FromArgb(145, 90, 12);
            AppendLog("STAGE", $"Overnight schedule armed: will start automatically at {sStart:hh\\:mm} and stop & save at {sEnd:hh\\:mm}.");
            UpdateRunButtons();
            return;
        }

        _waitingForSchedule = false;
        _scheduleStopTriggered = false;
        _isBenchRun = false;
        _lvOutputs.Items.Clear();
        UpdateOutputButtons();
        _readingPane.ClearAll();
        _charts.ResetRun();
        _runEmittedOutputs.Clear();
        _runTrackedOutputDirs.Clear();
        _stoppingGracefully = false;
        _terminatingRun = false;
        SleepPreventer.SetActive(_chkPreventSleep.Checked);
        TaskbarProgress.SetState(Handle, TaskbarProgress.State.Normal);
        TaskbarProgress.SetValue(Handle, 0);

        _barOverall.Value = 0;
        _barStage.Value = 0;
        BuildStepLabels(DefaultPipelineStages);
        OnFormResized();
        _lblStage.Text = resumingSnap
            ? "Resuming from snapshot (skipping completed chunks)..."
            : (glossaryOnly ? "Starting glossary mining..." : "Starting translation...");
        _lblStage.ForeColor = Color.FromArgb(20, 85, 175);
        _lblModel.Text = "";

        var now = DateTime.UtcNow;
        double maxHours = glossaryOnly ? 0.0 : ParseTimeLimitHours(_cmbTimeLimit.Text);
        _jobActive = true;
        _sawDoneEvent = false;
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
        _lastTotalEtaSec = (glossaryOnly || resumingSnap) ? null : _lastInspectEstSec;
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
            if (resumingSnap)
            {
                _bridge.StartResumeSnapshot(
                    _selectedSnapshotPath!,
                    glossaryArg,
                    _chkBilingual.Checked,
                    maxGpuPct,
                    maxHours,
                    _chkOnlineVocab.Checked
                );
            }
            else
            {
                _bridge.StartTranslation(
                    _selectedFile!,
                    _txtChapters.Text,
                    _txtSkip.Text,
                    glossaryArg,
                    _chkBilingual.Checked,
                    glossaryOnly,
                    _chkFresh.Checked,
                    maxGpuPct,
                    maxHours,
                    _chkOnlineVocab.Checked
                );
            }
            UpdateRunButtons();
        }
        catch (Exception ex)
        {
            _jobActive = false;
            _clockTimer.Stop();
            SleepPreventer.SetActive(false);
            try { if (IsHandleCreated) TaskbarProgress.SetState(Handle, TaskbarProgress.State.Error); } catch { }
            UpdateRunButtons();
            AppendLog("ERROR", ex.Message);
        }
    }

    private async Task HandleGracefulStopClickAsync()
    {
        if (_waitingForSchedule && !_bridge.IsRunning)
        {
            _waitingForSchedule = false;
            SleepPreventer.SetActive(false);
            TaskbarProgress.SetState(Handle, TaskbarProgress.State.NoProgress);
            _lblStage.Text = "Status: Schedule cancelled";
            _lblStage.ForeColor = SystemColors.ControlText;
            AppendLog("STAGE", "Overnight schedule wait cancelled.");
            UpdateRunButtons();
            return;
        }
        if (!_bridge.IsRunning || _stoppingGracefully) return;
        _stoppingGracefully = true;
        _lblStage.Text = "Stopping after current chunk — exporting partial DOCX & resume snapshot...";
        _lblStage.ForeColor = Color.FromArgb(180, 96, 8);
        UpdateRunButtons();
        try
        {
            await _bridge.StopGracefulAsync();
        }
        finally
        {
            _stoppingGracefully = false;
            UpdateRunButtons();
        }
    }

    private async Task HandleTerminateClickAsync()
    {
        if (!_bridge.IsRunning) return;
        var ans = MessageBox.Show(
            "Terminate this run immediately and delete all output files created during this run?\n\n" +
            "• Immediately aborts the active translation and unloads VRAM.\n" +
            "• Deletes newly created files in output/ from this run (does NOT delete your global Knowledge Base).",
            "Confirm Terminate",
            MessageBoxButtons.YesNo,
            MessageBoxIcon.Warning,
            MessageBoxDefaultButton.Button2);
        if (ans != DialogResult.Yes) return;
        // Re-check after confirmation dialog so an already-finished run's outputs are never deleted.
        if (!_bridge.IsRunning)
        {
            AppendLog("INFO", "Run already finished before Terminate was confirmed — outputs preserved.");
            return;
        }

        _terminatingRun = true;
        _stoppingGracefully = false;
        _lblStage.Text = "Terminating run and deleting output files...";
        _lblStage.ForeColor = Color.FromArgb(190, 35, 35);
        UpdateRunButtons();

        List<string> deleted;
        try
        {
            deleted = await _bridge.TerminateAndCleanupAsync(_runEmittedOutputs, _runTrackedOutputDirs);
        }
        finally
        {
            _terminatingRun = false;
            if (!IsDisposed) UpdateRunButtons();
        }
        if (IsDisposed) return;

        // Remove any deleted output paths from the Output Files list view
        var deletedSet = new HashSet<string>(deleted, StringComparer.OrdinalIgnoreCase);
        for (int i = _lvOutputs.Items.Count - 1; i >= 0; i--)
        {
            if (_lvOutputs.Items[i].Tag is string p &&
                (deletedSet.Contains(p) || !File.Exists(p)))
            {
                _lvOutputs.Items.RemoveAt(i);
            }
        }
        UpdateOutputButtons();

        if (deleted.Count > 0)
        {
            AppendLog("WARNING", $"Terminated run — deleted {deleted.Count} output item(s):");
            foreach (var dpath in deleted)
                AppendLog("INFO", $"  Deleted: {dpath}");
        }
        else
        {
            AppendLog("WARNING", "Terminated run — no new output files had been created yet.");
        }

        _runEmittedOutputs.Clear();
        _runTrackedOutputDirs.Clear();
        _jobActive = false;
        _jobCompletedOk = false;
        _jobPausedByBudget = false;
        _waitingForSchedule = false;
        SleepPreventer.SetActive(false);
        TaskbarProgress.SetState(Handle, TaskbarProgress.State.NoProgress);
        _charts.RecordModelUnload();
        _clockTimer.Stop();
        _lblModel.Text = "";
        _lblStage.Text = deleted.Count > 0
            ? $"Terminated — aborted run & deleted {deleted.Count} output item(s)"
            : "Terminated — run aborted (no output files to delete)";
        _lblStage.ForeColor = Color.FromArgb(190, 35, 35);
        UpdateTimingLabels();
        UpdateRunButtons();
    }

    private void UpdateTimingLabels()
    {
        if (IsDisposed) return;

        var now = DateTime.UtcNow;
        double totalElapsed = _jobActive && _jobStartedUtc.HasValue
            ? Math.Max(0, (now - _jobStartedUtc.Value).TotalSeconds)
            : _finalTotalElapsedSec;

        // 1. TOTAL ELAPSED
        _lblValTotalElapsed.Text = FormatDuration(totalElapsed);
        if (_jobPausedByBudget && !_jobActive)
        {
            _lblSubTotalElapsed.Text = "paused (limit)";
            _lblValTotalElapsed.ForeColor = Color.FromArgb(150, 90, 12);
        }
        else if (_jobCompletedOk && !_jobActive)
        {
            _lblSubTotalElapsed.Text = "completed";
            _lblValTotalElapsed.ForeColor = Color.FromArgb(22, 118, 48);
        }
        else
        {
            _lblSubTotalElapsed.Text = _jobActive ? "running" : "session run time";
            _lblValTotalElapsed.ForeColor = Color.FromArgb(20, 70, 140);
        }

        // 2. ETR (REMAINING)
        if (_jobPausedByBudget && !_jobActive)
        {
            _lblValEtr.Text = "PAUSED";
            _lblSubEtr.Text = "ready to resume";
            _lblValEtr.ForeColor = Color.FromArgb(150, 90, 12);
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
            _lblValEtr.Text = FormatDuration(sessionRem);
            _lblSubEtr.Text = $"stops ~{stopLocal:HH:mm} (book {bookEta})";
            _lblValEtr.ForeColor = Color.FromArgb(20, 70, 140);
            _toolTip.SetToolTip(_lblValEtr, $"Session budget remaining: {FormatDuration(sessionRem)} (stops ~{stopLocal:HH:mm}) | Full Book ETR: {bookEta}");
        }
        else if (_jobCompletedOk && !_jobActive)
        {
            _lblValEtr.Text = "00:00";
            _lblSubEtr.Text = "done";
            _lblValEtr.ForeColor = Color.FromArgb(22, 118, 48);
        }
        else if (_jobActive && _lastTotalEtaSec.HasValue)
        {
            var since = (now - _lastTotalEtaAtUtc).TotalSeconds;
            var rem = Math.Max(1.0, _lastTotalEtaSec.Value - Math.Max(0.0, since));
            var finishLocal = DateTime.Now.AddSeconds(rem);
            _lblValEtr.Text = FormatDuration(rem);
            _lblSubEtr.Text = $"est. done ~{finishLocal:HH:mm}";
            _lblValEtr.ForeColor = Color.FromArgb(20, 70, 140);
        }
        else
        {
            _lblValEtr.Text = "-";
            _lblSubEtr.Text = "est. finish";
            _lblValEtr.ForeColor = Color.FromArgb(20, 70, 140);
        }

        // 3. STAGE ELAPSED
        double stageElapsed = _jobActive && _stageStartedUtc.HasValue
            ? Math.Max(0, (now - _stageStartedUtc.Value).TotalSeconds)
            : 0;
        _lblValStageElapsed.Text = FormatDuration(stageElapsed);
        _lblSubStageElapsed.Text = _jobActive ? "active stage" : "idle";

        // 4. STAGE ETA
        if (_jobCompletedOk && !_jobActive)
        {
            _lblValStageEta.Text = "00:00";
            _lblSubStageEta.Text = "stage done";
        }
        else if (_jobActive && _lastStageEtaSec.HasValue)
        {
            var since = (now - _lastStageEtaAtUtc).TotalSeconds;
            var rem = Math.Max(0.0, _lastStageEtaSec.Value - Math.Max(0.0, since));
            _lblValStageEta.Text = FormatDuration(rem);
            _lblSubStageEta.Text = "stage left";
        }
        else
        {
            _lblValStageEta.Text = "-";
            _lblSubStageEta.Text = "stage left";
        }

        // 5. STAGE CHUNKS
        _lblValChunks.Text = $"{_lastStageDone} / {_lastStageTotal}";
        if (_lastStageTotal > 0)
        {
            double pct = Math.Min(100.0, _lastStageDone * 100.0 / _lastStageTotal);
            _lblSubChunks.Text = $"{pct:F0}% of stage";
        }
        else
        {
            _lblSubChunks.Text = "stage chunks";
        }

        // 6. SPEED
        _lblValSpeed.Text = _lastTps > 0 ? $"{_lastTps:F1} t/s" : "-";
        _lblSubSpeed.Text = "tokens / sec";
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
            case "run_context":
            {
                var outDir = GetStr(d, "output_dir");
                if (!string.IsNullOrWhiteSpace(outDir) && !_runTrackedOutputDirs.ContainsKey(outDir))
                {
                    bool existed = d.TryGetProperty("output_dir_existed", out var exEl) && exEl.ValueKind == JsonValueKind.True;
                    var pre = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
                    if (d.TryGetProperty("preexisting_output_files", out var arr) && arr.ValueKind == JsonValueKind.Array)
                    {
                        foreach (var el in arr.EnumerateArray())
                        {
                            var fn = el.GetString();
                            if (!string.IsNullOrEmpty(fn)) pre.Add(fn);
                        }
                    }
                    _runTrackedOutputDirs[outDir] = (existed, pre);
                }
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
                var role = GetStr(d, "role");
                if (action == "load")
                {
                    var vram = GetDbl(d, "vram_gb");
                    var tot = GetDbl(d, "total_gb");
                    var pct = GetDbl(d, "gpu_pct");
                    var ctx = GetInt(d, "num_ctx");
                    var loadS = GetDbl(d, "load_s");
                    bool reused = d.TryGetProperty("reused", out var rEl) && rEl.ValueKind == JsonValueKind.True;
                    _charts.RecordModelLoad(role, tag, loadS, vram, reused);
                    WriteTelemetryRecord("model_wave", new { action = "load", role, tag, load_s = loadS, reused, vram_gb = vram, total_gb = tot, gpu_pct = pct, num_ctx = ctx });
                    if (tot > 0)
                    {
                        _lblModel.Text = $"Model: {tag} ({vram:F1}/{tot:F1} GiB, {pct:F0}% GPU, ctx {ctx})";
                        AppendLog("INFO", $"Loaded {tag} ({vram:F1}/{tot:F1} GiB, {pct:F0}% GPU, num_ctx={ctx}, load {loadS:F1}s).");
                    }
                    else if (!reused)
                    {
                        _lblModel.Text = $"Model: {tag} (ctx {ctx})";
                    }
                }
                else
                {
                    _charts.RecordModelUnload();
                    WriteTelemetryRecord("model_wave", new { action = "unload", role, tag });
                    _lblModel.Text = "";
                }
                break;
            }
            case "chunk_result":
            {
                _readingPane.IngestChunkResult(d);
                WriteTelemetryRecord("chunk_summary", new
                {
                    chunk_id = GetInt(d, "chunk_id"),
                    chunk_num = GetInt(d, "chunk_num"),
                    total_chunks = GetInt(d, "total_chunks"),
                    chapter = GetInt(d, "chapter"),
                    stage = GetStr(d, "stage"),
                    tps = GetDbl(d, "tps"),
                    elapsed_s = GetDbl(d, "elapsed_s"),
                    flag_count = GetInt(d, "flag_count"),
                });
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
                var label = GetStr(d, "label");
                var done = GetInt(d, "done");
                var total = GetInt(d, "total");
                var stagePct = GetDbl(d, "stage_pct");
                var overallPct = GetDbl(d, "overall_pct");
                var tps = GetDbl(d, "tps");
                var stageElapsed = GetDbl(d, "elapsed_s");
                var stageEta = GetNullableDbl(d, "eta_s");
                var totalEta = GetNullableDbl(d, "total_eta_s");

                _stepStrip.SetStepProgress(label, stagePct);
                _barStage.Value = stagePct;
                _barOverall.Value = overallPct;
                TaskbarProgress.SetValue(Handle, overallPct);
                _charts.RecordTps(tps);
                WriteTelemetryRecord("stage_progress", new
                {
                    stage = label,
                    done,
                    total,
                    stage_pct = stagePct,
                    overall_pct = overallPct,
                    tps,
                    elapsed_s = stageElapsed,
                    eta_s = stageEta,
                    total_eta_s = totalEta,
                });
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
                if (!kind.StartsWith("kb_", StringComparison.OrdinalIgnoreCase) && !string.IsNullOrWhiteSpace(path))
                    _runEmittedOutputs.Add(path);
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
                _sawDoneEvent = true;
                var ok = d.TryGetProperty("ok", out var okEl) && okEl.GetBoolean();
                var paused = GetStr(d, "paused");
                if (_jobStartedUtc.HasValue)
                    _finalTotalElapsedSec = Math.Max(0, (now - _jobStartedUtc.Value).TotalSeconds);
                _jobActive = false;
                _clockTimer.Stop();
                _charts.RecordModelUnload();
                SleepPreventer.SetActive(false);
                bool shouldTriggerPower = false;
                if (ok && paused == "user_stop")
                {
                    var snapPath = GetStr(d, "snapshot_path");
                    var partDocx = GetStr(d, "partial_docx");
                    var trBlocks = GetInt(d, "translated_blocks");
                    var totBlocks = GetInt(d, "total_blocks");
                    _jobCompletedOk = false;
                    _jobPausedByBudget = true;
                    TaskbarProgress.SetState(Handle, TaskbarProgress.State.Paused);
                    bool bySchedule = _scheduleStopTriggered;
                    _scheduleStopTriggered = false;
                    _lblStage.Text = bySchedule
                        ? $"Schedule Window Ended — Partial DOCX ({trBlocks:N0}/{totBlocks:N0} lines) & Resume Snapshot ready"
                        : (!string.IsNullOrWhiteSpace(partDocx)
                            ? $"Stopped & Saved — Partial DOCX ({trBlocks:N0}/{totBlocks:N0} lines) + Resume Snapshot ready"
                            : "Stopped & Saved — Resume Snapshot ready (continue anytime)");
                    _lblStage.ForeColor = Color.FromArgb(165, 92, 10);
                    AppendLog("SUCCESS", $"Stopped cleanly after {FormatDuration(_finalTotalElapsedSec)}. Resume snapshot saved -> {snapPath}");
                    ShowTrayAlert(
                        bySchedule ? "Overnight Schedule Window Ended" : "Translation Paused & Saved",
                        $"Saved resume snapshot ({trBlocks:N0}/{totBlocks:N0} lines ready).",
                        ToolTipIcon.Info);
                    if (!string.IsNullOrWhiteSpace(snapPath) && File.Exists(snapPath))
                    {
                        _selectedSnapshotPath = snapPath;
                        _lblDropSub.Text = $"Paused — snapshot ready ({Path.GetFileName(snapPath)}). Click 'Resume Snapshot' anytime to continue mid-phase.";
                        _dropPanel.Invalidate();
                        _ = RefreshSnapshotsAsync(snapPath);
                    }
                    if (bySchedule)
                        shouldTriggerPower = true;
                }
                else if (ok && paused == "time_budget")
                {
                    var snapPath = GetStr(d, "snapshot_path");
                    _jobCompletedOk = false;
                    _jobPausedByBudget = true;
                    TaskbarProgress.SetState(Handle, TaskbarProgress.State.Paused);
                    _lblStage.Text = "Paused (Time Limit Reached) — Partial DOCX & Resume Snapshot Saved";
                    _lblStage.ForeColor = Color.FromArgb(145, 90, 12);
                    AppendLog("SUCCESS", $"Time budget reached after {FormatDuration(_finalTotalElapsedSec)}. Partial DOCX & snapshot saved — click Resume Snapshot anytime to continue mid-phase.");
                    ShowTrayAlert("Time Limit Reached — Paused", "Partial DOCX and resume snapshot saved.", ToolTipIcon.Info);
                    if (!string.IsNullOrWhiteSpace(snapPath) && File.Exists(snapPath))
                    {
                        _selectedSnapshotPath = snapPath;
                        _dropPanel.Invalidate();
                        _ = RefreshSnapshotsAsync(snapPath);
                    }
                    shouldTriggerPower = true;
                }
                else if (ok && paused == "glossary")
                {
                    _jobCompletedOk = true;
                    _jobPausedByBudget = false;
                    TaskbarProgress.SetState(Handle, TaskbarProgress.State.NoProgress);
                    _lblStage.Text = "Glossary Ready — review glossary.yaml or click Start Translation";
                    _lblStage.ForeColor = Color.FromArgb(22, 118, 48);
                    AppendLog("SUCCESS", $"Glossary mining finished in {FormatDuration(_finalTotalElapsedSec)}. Review glossary.yaml and click Start Translation when ready.");
                    ShowTrayAlert("Glossary Ready", $"Finished in {FormatDuration(_finalTotalElapsedSec)}. Ready for review or translation.", ToolTipIcon.Info);
                }
                else if (ok && _isBenchRun)
                {
                    _isBenchRun = false;
                    _jobCompletedOk = true;
                    _jobPausedByBudget = false;
                    _barOverall.Value = 100;
                    _barStage.Value = 100;
                    TaskbarProgress.SetState(Handle, TaskbarProgress.State.NoProgress);
                    _lblStage.Text = "GPU Hardware Validation Complete";
                    _lblStage.ForeColor = Color.FromArgb(22, 118, 48);
                    AppendLog("SUCCESS", $"GPU hardware validation finished in {FormatDuration(_finalTotalElapsedSec)}.");
                    ShowTrayAlert("GPU Validation Complete", $"Finished in {FormatDuration(_finalTotalElapsedSec)}.", ToolTipIcon.Info);
                }
                else if (ok)
                {
                    _jobCompletedOk = true;
                    _jobPausedByBudget = false;
                    _selectedSnapshotPath = null;
                    _barOverall.Value = 100;
                    _barStage.Value = 100;
                    TaskbarProgress.SetState(Handle, TaskbarProgress.State.NoProgress);
                    _lblStage.Text = "Completed";
                    _lblStage.ForeColor = Color.FromArgb(22, 118, 48);
                    AppendLog("SUCCESS", $"Translation finished in {FormatDuration(_finalTotalElapsedSec)}.");
                    ShowTrayAlert("Translation Complete", $"Finished in {FormatDuration(_finalTotalElapsedSec)}. Output DOCX is ready!", ToolTipIcon.Info);
                    _ = RefreshSnapshotsAsync();
                    shouldTriggerPower = true;
                }
                else
                {
                    _isBenchRun = false;
                    _jobPausedByBudget = false;
                    TaskbarProgress.SetState(Handle, TaskbarProgress.State.Error);
                    _lblStage.Text = "Stopped with errors — see Activity Feed for suggested fix";
                    _lblStage.ForeColor = Color.FromArgb(190, 35, 35);
                    ShowTrayAlert("Translation Needs Attention", "Stopped with an error. Open Activity Feed for suggested fixes.", ToolTipIcon.Error);
                }
                WriteTelemetryRecord("run_summary", new
                {
                    ok,
                    paused,
                    elapsed_s = Math.Round(_finalTotalElapsedSec, 1),
                    overall_pct = Math.Round(_barOverall.Value, 1),
                    input = _selectedSnapshotPath ?? _selectedFile ?? "",
                    charts = _charts.BuildDiagnosticsSummary(),
                });
                UpdateTimingLabels();
                UpdateRunButtons();
                if (shouldTriggerPower && !IsDisposed && IsHandleCreated)
                    try { BeginInvoke(TriggerPostRunPowerActionIfConfigured); } catch (ObjectDisposedException) { } catch (InvalidOperationException) { }
                break;
            }
        }
    }

    private void HandleProcessExited(int exitCode)
    {
        if (IsDisposed) return;
        if (_jobActive && _jobStartedUtc.HasValue)
            _finalTotalElapsedSec = Math.Max(0, (DateTime.UtcNow - _jobStartedUtc.Value).TotalSeconds);
        _jobActive = false;
        _isBenchRun = false;
        _stoppingGracefully = false;
        _clockTimer.Stop();
        UpdateTimingLabels();
        UpdateRunButtons();
        _lblModel.Text = "";
        if (_terminatingRun)
            return;
        if (!_sawDoneEvent)
        {
            SleepPreventer.SetActive(false);
            _charts.RecordModelUnload();
            TaskbarProgress.SetState(Handle, exitCode != 0 ? TaskbarProgress.State.Error : TaskbarProgress.State.NoProgress);
            if (exitCode != 0)
            {
                _lblStage.Text = $"Stopped (exit code {exitCode}) - checkpoint saved";
                AppendLog("WARNING", $"Process exited with code {exitCode}. Completed chunks are saved and will resume next time.");
                ShowTrayAlert("Translation Interrupted", $"Worker exited unexpectedly (code {exitCode}). Completed chunks are safely checkpointed.", ToolTipIcon.Warning);
            }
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
            "partial_docx" => "Partial Manuscript (DOCX)",
            "epub" => "EPUB E-Book",
            "snapshot" => "Resume Snapshot (JSON)",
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
                : ext.Equals(".epub", StringComparison.OrdinalIgnoreCase)
                    ? "EPUB E-Book (*.epub)|*.epub|All Files (*.*)|*.*"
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

    private async Task ConvertSelectedOutputToEpubAsync()
    {
        if (_convertingEpub || IsDisposed) return;

        string? docxPath = null;
        string? selectedPath = _lvOutputs.SelectedItems.Count > 0 ? _lvOutputs.SelectedItems[0].Tag as string : null;
        if (!string.IsNullOrWhiteSpace(selectedPath)
            && File.Exists(selectedPath)
            && Path.GetExtension(selectedPath).Equals(".docx", StringComparison.OrdinalIgnoreCase))
        {
            docxPath = selectedPath;
        }
        else
        {
            var initialDir = !string.IsNullOrWhiteSpace(selectedPath) && File.Exists(selectedPath)
                ? Path.GetDirectoryName(selectedPath)
                : Path.Combine(_bridge.RepoRoot, "output");
            if (string.IsNullOrWhiteSpace(initialDir) || !Directory.Exists(initialDir))
                initialDir = Path.Combine(_bridge.RepoRoot, "output");
            Directory.CreateDirectory(initialDir);

            using var dlg = new OpenFileDialog
            {
                Title = "Select Output DOCX to Convert to EPUB",
                InitialDirectory = initialDir,
                Filter = "Word Documents (*.docx)|*.docx|All Files (*.*)|*.*",
                CheckFileExists = true,
            };
            if (dlg.ShowDialog(this) != DialogResult.OK)
                return;
            docxPath = dlg.FileName;
        }

        _convertingEpub = true;
        UpdateOutputButtons();
        AppendLog("INFO", $"Converting to EPUB: {Path.GetFileName(docxPath)}...");

        try
        {
            var res = await _bridge.ConvertDocxToEpubAsync(docxPath);
            if (IsDisposed) return;

            if (!string.IsNullOrWhiteSpace(res.EpubPath) && File.Exists(res.EpubPath))
            {
                AddOrUpdateOutputItem("epub", res.EpubPath);
                AppendLog("SUCCESS", $"Converted to EPUB ({res.Chapters} ch, {res.Paragraphs} para): {res.EpubPath}");
            }
            else
            {
                AppendLog("WARNING", "EPUB conversion finished, but output file was not found.");
            }
        }
        catch (Exception ex)
        {
            if (IsDisposed) return;
            AppendLog("ERROR", $"EPUB conversion failed: {ex.Message}");
            MessageBox.Show(
                $"Could not convert DOCX to EPUB:\n{docxPath}\n\n{ex.Message}",
                "EPUB Conversion Failed",
                MessageBoxButtons.OK,
                MessageBoxIcon.Error
            );
        }
        finally
        {
            _convertingEpub = false;
            if (!IsDisposed) UpdateOutputButtons();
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
        if (IsDisposed) return;
        var now = DateTime.Now;
        var ts = now.ToString("HH:mm:ss");
        var norm = level.ToUpperInvariant();
        WriteLogToFiles(now.ToString("yyyy-MM-dd HH:mm:ss"), norm, message);
        _activityFeed.AddEntry(norm, message);
        if (norm is "WARNING" or "ERROR" or "CRITICAL" or "STAGE" or "SUCCESS")
            WriteTelemetryRecord("activity", new { level = norm, msg = message });
        _logHistory.Add((ts, norm, message));
        if (_logHistory.Count > 15000) _logHistory.RemoveRange(0, 1000);
        if (!MatchesLogFilter(norm))
            return;
        WriteColoredLog(ts, norm, message);
        // Trim RichTextBox occasionally on very long books using O(1) tracked line count (avoids O(N^2) Lines marshaling).
        if (_rtbLineCount > 12000)
        {
            _rtbLogs.ReadOnly = false;
            var cutIdx = _rtbLogs.GetFirstCharIndexFromLine(2000);
            if (cutIdx > 0)
            {
                _rtbLogs.Select(0, cutIdx);
                _rtbLogs.SelectedText = "";
                _rtbLineCount = Math.Max(0, _rtbLineCount - 2000);
            }
            _rtbLogs.ReadOnly = true;
        }
    }

    private void RebuildLogView()
    {
        _rtbLogs.SuspendLayout();
        _rtbLogs.Clear();
        _rtbLineCount = 0;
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
        _rtbLineCount += 1;
        for (int i = 0; i < msg.Length; i++)
            if (msg[i] == '\n') _rtbLineCount++;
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
        bool busy = _bridge.IsRunning || _waitingForSchedule || _terminatingRun || _stoppingGracefully;
        bool hasSnap = !string.IsNullOrEmpty(_selectedSnapshotPath);
        bool hasFile = !string.IsNullOrEmpty(_selectedFile);
        bool canStart = (hasFile || hasSnap) && !busy;

        _btnStart.Text = hasSnap ? "▶  Resume Snapshot" : "▶  Start Translation";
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

        _cmbSnapshots.Enabled = !busy;
        _btnBrowseSnapshots.Enabled = !busy;
        _btnRefreshSnapshots.Enabled = !busy;
        _btnGlossaryOnly.Enabled = hasFile && !busy;
        _btnBench.Enabled = !busy;

        bool canGracefulStop = (_bridge.IsRunning || _waitingForSchedule) && !_stoppingGracefully && !_terminatingRun;
        _btnStop.Text = _waitingForSchedule ? "■  Cancel Schedule" : (_stoppingGracefully ? "Saving..." : "■  Stop & Save");
        _btnStop.Enabled = canGracefulStop;
        if (canGracefulStop)
        {
            _btnStop.BackColor = Color.FromArgb(217, 119, 6);
            _btnStop.ForeColor = Color.White;
            _btnStop.FlatAppearance.BorderColor = Color.FromArgb(164, 86, 4);
        }
        else
        {
            _btnStop.BackColor = Color.FromArgb(244, 212, 168);
            _btnStop.ForeColor = Color.FromArgb(135, 86, 30);
            _btnStop.FlatAppearance.BorderColor = Color.FromArgb(208, 162, 102);
        }

        bool canTerminate = _bridge.IsRunning && !_terminatingRun;
        _btnTerminate.Enabled = canTerminate;
        if (canTerminate)
        {
            _btnTerminate.BackColor = Color.FromArgb(224, 44, 44);
            _btnTerminate.ForeColor = Color.White;
            _btnTerminate.FlatAppearance.BorderColor = Color.FromArgb(165, 24, 24);
        }
        else
        {
            _btnTerminate.BackColor = Color.FromArgb(238, 172, 172);
            _btnTerminate.ForeColor = Color.FromArgb(135, 55, 55);
            _btnTerminate.FlatAppearance.BorderColor = Color.FromArgb(196, 112, 112);
        }

        _cmbTimeLimit.Enabled = !busy;
        _cmbGpuCap.Enabled = !busy;
        _txtChapters.Enabled = !busy && !hasSnap;
        _txtSkip.Enabled = !busy && !hasSnap;
        _cmbGlossary.Enabled = !busy;
        _chkBilingual.Enabled = !busy;
        _chkFresh.Enabled = !busy && !hasSnap;
        _chkOnlineVocab.Enabled = !busy;
    }

    private void UpdateOutputButtons()
    {
        bool sel = _lvOutputs.SelectedItems.Count > 0;
        _btnSaveAs.Enabled = sel;
        _btnConvertEpub.Enabled = !_convertingEpub;
        _btnConvertEpub.Text = _convertingEpub ? "Converting..." : "Convert to EPUB";
        _btnOpenFile.Enabled = sel;
        _btnOpenFolder.Enabled = sel;
    }

    private static void OpenPath(string path)
    {
        if (!File.Exists(path) && !Directory.Exists(path)) return;
        try
        {
            using var _ = Process.Start(new ProcessStartInfo(path) { UseShellExecute = true });
        }
        catch (System.ComponentModel.Win32Exception)
        {
            if (File.Exists(path))
            {
                try
                {
                    var psi = new ProcessStartInfo("notepad.exe") { UseShellExecute = false };
                    psi.ArgumentList.Add(path);
                    using var _ = Process.Start(psi);
                    return;
                }
                catch { }
            }
            MessageBox.Show($"No application is associated with:\n{path}", "Open Failed", MessageBoxButtons.OK, MessageBoxIcon.Warning);
        }
        catch (Exception ex)
        {
            MessageBox.Show($"Could not open:\n{path}\n\n{ex.Message}", "Open Failed", MessageBoxButtons.OK, MessageBoxIcon.Warning);
        }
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

    // Overnight scheduling, tray notifications, actionable error fixes & diagnostics
    private bool TryParseScheduleWindow(out TimeSpan start, out TimeSpan end)
    {
        bool ok1 = TimeSpan.TryParseExact(_txtSchedStart.Text.Trim(), ["hh\\:mm", "h\\:mm"], CultureInfo.InvariantCulture, out start);
        bool ok2 = TimeSpan.TryParseExact(_txtSchedEnd.Text.Trim(), ["hh\\:mm", "h\\:mm"], CultureInfo.InvariantCulture, out end);
        return ok1 && ok2 && start != end;
    }

    private static bool IsInsideScheduleWindow(TimeSpan now, TimeSpan start, TimeSpan end)
        => start < end ? (now >= start && now < end) : (now >= start || now < end);

    private async Task TickOvernightScheduleAsync()
    {
        if (IsDisposed || !_chkScheduleWindow.Checked) return;
        if (!TryParseScheduleWindow(out var sStart, out var sEnd)) return;
        var nowTod = DateTime.Now.TimeOfDay;
        bool inside = IsInsideScheduleWindow(nowTod, sStart, sEnd);

        if (_waitingForSchedule && !_bridge.IsRunning)
        {
            if (inside)
            {
                _waitingForSchedule = false;
                AppendLog("STAGE", $"Schedule window opened ({sStart:hh\\:mm}) — starting queued translation.");
                LaunchJob(_scheduledGlossaryOnly);
            }
            else
            {
                var wait = sStart > nowTod ? (sStart - nowTod) : (TimeSpan.FromHours(24) - nowTod + sStart);
                _lblStage.Text = $"Scheduled — waiting for {sStart:hh\\:mm} (starts in {(int)wait.TotalHours:D2}:{wait.Minutes:D2})";
            }
        }
        else if (_bridge.IsRunning && !_isBenchRun && !inside && !_stoppingGracefully && !_scheduleStopTriggered)
        {
            _scheduleStopTriggered = true;
            AppendLog("STAGE", $"Overnight window ended ({sEnd:hh\\:mm}) — stopping gracefully & saving resume snapshot...");
            await HandleGracefulStopClickAsync();
        }
    }

    private void ShowTrayAlert(string title, string message, ToolTipIcon icon)
    {
        if (_suppressNotifications || IsDisposed || !_trayIcon.Visible) return;
        try
        {
            _trayIcon.BalloonTipTitle = title;
            _trayIcon.BalloonTipText = message;
            _trayIcon.BalloonTipIcon = icon;
            _trayIcon.ShowBalloonTip(6000);
        }
        catch { }
    }

    private void TriggerPostRunPowerActionIfConfigured()
    {
        if (_suppressNotifications || IsDisposed) return;
        string mode = _cmbWhenDone.SelectedIndex switch
        {
            1 => "sleep",
            2 => "shutdown",
            _ => ""
        };
        if (!string.IsNullOrEmpty(mode))
            PowerActions.ExecuteWithCountdown(this, mode, msg => AppendLog("STAGE", msg));
    }

    private static string FindOllamaExe()
    {
        var local = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Programs", "Ollama", "ollama.exe");
        if (File.Exists(local)) return local;
        var pf = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), "Ollama", "ollama.exe");
        if (File.Exists(pf)) return pf;
        return "ollama";
    }

    private async Task PullModelFixAsync(string modelTag)
    {
        if (string.IsNullOrWhiteSpace(modelTag)) return;
        AppendLog("STAGE", $"Pulling missing Ollama model '{modelTag}'...");
        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = FindOllamaExe(),
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true,
            };
            psi.ArgumentList.Add("pull");
            psi.ArgumentList.Add(modelTag.Trim());
            using var proc = Process.Start(psi);
            if (proc == null)
            {
                AppendLog("ERROR", $"Could not launch ollama pull for '{modelTag}'.");
                return;
            }
            var stdoutTask = proc.StandardOutput.ReadToEndAsync();
            var stderrTask = proc.StandardError.ReadToEndAsync();
            await Task.WhenAll(stdoutTask, stderrTask, proc.WaitForExitAsync());
            string stderr = await stderrTask;
            if (proc.ExitCode == 0)
            {
                AppendLog("SUCCESS", $"Successfully pulled '{modelTag}'. You can click Start/Resume now.");
                await RefreshOllamaStatusAsync();
            }
            else
            {
                AppendLog("ERROR", $"ollama pull '{modelTag}' failed (exit {proc.ExitCode}): {stderr.Trim()}");
            }
        }
        catch (Exception ex)
        {
            AppendLog("ERROR", $"Failed to run ollama pull '{modelTag}': {ex.Message}");
        }
    }

    private async Task StartOllamaFixAsync()
    {
        AppendLog("STAGE", "Attempting to start Ollama background service...");
        try
        {
            Process.Start(new ProcessStartInfo
            {
                FileName = FindOllamaExe(),
                Arguments = "serve",
                UseShellExecute = false,
                CreateNoWindow = true,
            });
            await Task.Delay(1800);
            await RefreshOllamaStatusAsync();
            AppendLog("SUCCESS", $"Ollama status refreshed: {_lblOllamaStatus.Text}");
        }
        catch (Exception ex)
        {
            AppendLog("ERROR", $"Could not start Ollama: {ex.Message}");
        }
    }

    private string BuildDiagnosticsBundle()
    {
        var sb = new System.Text.StringBuilder();
        sb.AppendLine("=== EnKami JP-EN Translator Diagnostics ===");
        sb.AppendLine($"Timestamp: {DateTime.Now:yyyy-MM-dd HH:mm:ss}");
        sb.AppendLine($"OS: {Environment.OSVersion} (.NET {Environment.Version})");
        sb.AppendLine($"Ollama: {_lblOllamaStatus.Text}");
        if (!string.IsNullOrWhiteSpace(_lastTelemetrySummary))
            sb.AppendLine($"Hardware: {_lastTelemetrySummary}");
        sb.AppendLine($"Selected Input: {_selectedSnapshotPath ?? _selectedFile ?? "(none)"}");
        sb.AppendLine($"Status: {_lblStage.Text}");
        if (!string.IsNullOrWhiteSpace(_lblModel.Text))
            sb.AppendLine($"Active {_lblModel.Text}");
        sb.AppendLine($"Progress: Overall {_barOverall.Value:F1}% | Stage {_barStage.Value:F1}% | Chunks {_lblValChunks.Text} | Speed {_lblValSpeed.Text}");
        var chartDiag = _charts.BuildDiagnosticsSummary();
        if (!string.IsNullOrWhiteSpace(chartDiag))
        {
            sb.AppendLine();
            sb.AppendLine(chartDiag);
        }
        sb.AppendLine();
        sb.AppendLine("Recent Activity:");
        foreach (var e in _activityFeed.RecentEntries(35))
        {
            var fix = string.IsNullOrEmpty(e.SuggestedFix) ? "" : $" [Fix: {e.SuggestedFix}]";
            sb.AppendLine($"  [{e.Time}] [{e.Severity}] {e.Message}{fix}");
        }
        return sb.ToString();
    }

    private static string FormatBytes(long bytes) => bytes switch
    {
        >= 1024 * 1024 => $"{bytes / (1024.0 * 1024.0):F2} MB",
        >= 1024 => $"{bytes / 1024.0:F1} KB",
        _ => $"{bytes} B"
    };
}
