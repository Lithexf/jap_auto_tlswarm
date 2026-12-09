using System.Drawing;
using System.Reflection;
using System.Text.RegularExpressions;

namespace JltDesktop;

internal sealed record ActivityEntry(
    string Time,
    string Severity,      // INFO | STAGE | SUCCESS | WARNING | ERROR
    string Message,
    string SuggestedFix,
    string ActionKind,    // "" | "pull_model" | "start_ollama" | "open_config"
    string ActionArg
);

/// <summary>
/// Structured Activity Feed showing milestones & errors with suggested fixes (e.g. 'Model missing: Pull')
/// plus one-click 'Copy Diagnostics'. Bounded to 300 entries to keep memory minimal.
/// </summary>
internal sealed class ActivityFeedControl : UserControl
{
    private const int MaxEntries = 300;
    private static readonly Regex MissingModelRe = new(
        @"(?:Model\s+'([^']+)'\s+is\s+not\s+installed|ollama\s+pull\s+([^\s'""]+)|model\s+""([^""]+)""\s+not\s+found)",
        RegexOptions.IgnoreCase | RegexOptions.Compiled);

    private readonly List<ActivityEntry> _entries = new();
    private readonly ListView _lv = new();
    private readonly ComboBox _cmbFilter = new();
    private readonly Button _btnFix = new();
    private readonly Button _btnCopyDiag = new();
    private readonly Button _btnClear = new();
    private readonly Label _lblFixHint = new();
    private readonly Font _fontList = new("Segoe UI", 8.5f);
    private bool _updatingCols;

    public event Func<string, Task>? OnPullModelRequested;
    public event Func<Task>? OnStartOllamaRequested;
    public event Action? OnOpenConfigRequested;
    public event Func<string>? OnBuildDiagnostics;

    public ActivityFeedControl()
    {
        BackColor = Color.White;

        var topBar = new FlowLayoutPanel
        {
            Dock = DockStyle.Top,
            Height = 29,
            FlowDirection = FlowDirection.LeftToRight,
            WrapContents = false,
            BackColor = SystemColors.Control,
            Padding = new Padding(0, 1, 0, 1),
        };

        var lblF = new Label { Text = "Show:", AutoSize = true, Margin = new Padding(0, 5, 3, 1) };
        _cmbFilter.DropDownStyle = ComboBoxStyle.DropDownList;
        _cmbFilter.Width = 152;
        _cmbFilter.Margin = new Padding(0, 1, 6, 1);
        _cmbFilter.Items.AddRange(new object[]
        {
            "All Activity",
            "Warnings & Errors",
            "Stages & Outputs",
            "Glossary & KB"
        });
        _cmbFilter.SelectedIndex = 0;
        _cmbFilter.SelectedIndexChanged += (_, _) => RebuildList();

        _btnCopyDiag.Text = "Copy Diagnostics";
        _btnCopyDiag.AutoSize = true;
        _btnCopyDiag.AutoSizeMode = AutoSizeMode.GrowAndShrink;
        _btnCopyDiag.Padding = new Padding(6, 1, 6, 1);
        _btnCopyDiag.Margin = new Padding(0, 1, 5, 1);
        _btnCopyDiag.Click += (_, _) => CopyDiagnostics();

        _btnClear.Text = "Clear";
        _btnClear.AutoSize = true;
        _btnClear.AutoSizeMode = AutoSizeMode.GrowAndShrink;
        _btnClear.Padding = new Padding(6, 1, 6, 1);
        _btnClear.Margin = new Padding(0, 1, 8, 1);
        _btnClear.Click += (_, _) => { _entries.Clear(); RebuildList(); UpdateFixBar(); };

        _btnFix.Text = "Fix Selected";
        _btnFix.AutoSize = true;
        _btnFix.AutoSizeMode = AutoSizeMode.GrowAndShrink;
        _btnFix.Padding = new Padding(7, 1, 7, 1);
        _btnFix.Margin = new Padding(0, 1, 6, 1);
        _btnFix.BackColor = Color.FromArgb(255, 243, 214);
        _btnFix.ForeColor = Color.FromArgb(145, 78, 8);
        _btnFix.Visible = false;
        _btnFix.Click += async (_, _) => await TriggerSelectedFixAsync();

        _lblFixHint.AutoSize = true;
        _lblFixHint.Margin = new Padding(2, 5, 4, 1);
        _lblFixHint.ForeColor = Color.FromArgb(145, 78, 8);
        _lblFixHint.Text = "";

        topBar.Controls.AddRange(new Control[] { lblF, _cmbFilter, _btnCopyDiag, _btnClear, _btnFix, _lblFixHint });

        _lv.Dock = DockStyle.Fill;
        _lv.View = View.Details;
        _lv.FullRowSelect = true;
        _lv.MultiSelect = false;
        _lv.GridLines = true;
        _lv.BackColor = Color.White;
        _lv.Font = _fontList;
        typeof(Control).GetProperty("DoubleBuffered", BindingFlags.Instance | BindingFlags.NonPublic)?.SetValue(_lv, true);
        _lv.Columns.Add("Time", 66);
        _lv.Columns.Add("Type", 78);
        _lv.Columns.Add("Event", 380);
        _lv.Columns.Add("Suggested Fix / Action", 220);
        _lv.SelectedIndexChanged += (_, _) => UpdateFixBar();
        _lv.DoubleClick += async (_, _) => await TriggerSelectedFixAsync();
        _lv.Resize += (_, _) => ResizeColumns();

        Controls.Add(_lv);
        Controls.Add(topBar);
    }

    public void AddEntry(string level, string message)
    {
        var norm = level.ToUpperInvariant();
        // Keep the Activity Feed high-signal (milestones, warnings, errors, KB/glossary, outputs — skip noisy per-line prose)
        bool isHighSignal = norm is "ERROR" or "CRITICAL" or "WARNING" or "STAGE" or "SUCCESS" or "QA" or "KB" or "GLOSSARY"
            || message.StartsWith("Loaded ", StringComparison.OrdinalIgnoreCase)
            || message.StartsWith("Output ready:", StringComparison.OrdinalIgnoreCase)
            || message.Contains("not installed", StringComparison.OrdinalIgnoreCase)
            || message.Contains("Offline", StringComparison.OrdinalIgnoreCase);
        if (!isHighSignal) return;

        var (fix, actKind, actArg) = DiagnoseFix(norm, message);
        var entry = new ActivityEntry(DateTime.Now.ToString("HH:mm:ss"), norm, message, fix, actKind, actArg);
        _entries.Add(entry);
        if (_entries.Count > MaxEntries) _entries.RemoveAt(0);

        if (MatchesFilter(entry))
        {
            InsertRow(entry);
            if (_lv.Items.Count > MaxEntries)
                _lv.Items.RemoveAt(_lv.Items.Count - 1);
        }

        // Auto-surface actionable fix banner on latest error
        if (!string.IsNullOrEmpty(actKind))
            ShowFixAction(entry);
    }

    public IReadOnlyList<ActivityEntry> RecentEntries(int count = 40)
        => _entries.Count <= count ? _entries : _entries.GetRange(_entries.Count - count, count);

    private static (string Fix, string ActionKind, string ActionArg) DiagnoseFix(string lvl, string msg)
    {
        var m = MissingModelRe.Match(msg);
        if (m.Success)
        {
            var tag = !string.IsNullOrEmpty(m.Groups[1].Value) ? m.Groups[1].Value
                    : (!string.IsNullOrEmpty(m.Groups[2].Value) ? m.Groups[2].Value : m.Groups[3].Value);
            return ($"Model missing: Pull '{tag}'", "pull_model", tag);
        }
        if (msg.Contains("Ollama", StringComparison.OrdinalIgnoreCase) &&
            (msg.Contains("Offline", StringComparison.OrdinalIgnoreCase) ||
             msg.Contains("Connection refused", StringComparison.OrdinalIgnoreCase) ||
             msg.Contains("Cannot connect", StringComparison.OrdinalIgnoreCase) ||
             msg.Contains("Failed to establish", StringComparison.OrdinalIgnoreCase)))
        {
            return ("Ollama unreachable: Start Ollama service", "start_ollama", "");
        }
        if (msg.Contains("spilling to CPU", StringComparison.OrdinalIgnoreCase) ||
            msg.Contains("VRAM headroom tight", StringComparison.OrdinalIgnoreCase) ||
            msg.Contains("out of memory", StringComparison.OrdinalIgnoreCase))
        {
            return ("VRAM tight: Lower num_ctx in config.yaml or GPU Cap", "open_config", "");
        }
        if (msg.Contains("timed out", StringComparison.OrdinalIgnoreCase) || msg.Contains("timeout", StringComparison.OrdinalIgnoreCase))
        {
            return ("Request timed out: Resume from checkpoint (safe) or lower GPU Cap", "", "");
        }
        if (lvl is "ERROR" or "CRITICAL")
        {
            return ("Click 'Copy Diagnostics' to inspect details", "", "");
        }
        return ("", "", "");
    }

    private bool MatchesFilter(ActivityEntry e) => _cmbFilter.SelectedIndex switch
    {
        1 => e.Severity is "WARNING" or "ERROR" or "CRITICAL" or "QA",
        2 => e.Severity is "STAGE" or "SUCCESS",
        3 => e.Severity is "GLOSSARY" or "KB",
        _ => true,
    };

    private void RebuildList()
    {
        _lv.BeginUpdate();
        try
        {
            _lv.Items.Clear();
            for (int i = _entries.Count - 1; i >= 0; i--)
            {
                if (MatchesFilter(_entries[i]))
                    _lv.Items.Add(MakeItem(_entries[i]));
            }
        }
        finally
        {
            _lv.EndUpdate();
        }
    }

    private void InsertRow(ActivityEntry e)
    {
        _lv.Items.Insert(0, MakeItem(e));
    }

    private static ListViewItem MakeItem(ActivityEntry e)
    {
        string badge = e.Severity switch
        {
            "ERROR" or "CRITICAL" => "✕ ERROR",
            "WARNING" => "▲ WARN",
            "QA" => "⚑ QA",
            "SUCCESS" => "✓ DONE",
            "STAGE" => "▸ STAGE",
            "KB" => "◆ KB",
            "GLOSSARY" => "◆ TERMS",
            _ => e.Severity,
        };
        var it = new ListViewItem(e.Time) { Tag = e };
        it.SubItems.Add(badge);
        it.SubItems.Add(e.Message);
        it.SubItems.Add(e.SuggestedFix);
        it.ForeColor = e.Severity switch
        {
            "ERROR" or "CRITICAL" => Color.FromArgb(182, 32, 32),
            "WARNING" or "QA" => Color.FromArgb(156, 88, 8),
            "SUCCESS" => Color.FromArgb(24, 118, 46),
            "STAGE" => Color.FromArgb(22, 86, 170),
            _ => Color.FromArgb(38, 44, 52),
        };
        if (e.Severity is "ERROR" or "CRITICAL")
            it.BackColor = Color.FromArgb(254, 242, 242);
        else if (!string.IsNullOrEmpty(e.ActionKind))
            it.BackColor = Color.FromArgb(255, 249, 234);
        return it;
    }

    private void UpdateFixBar()
    {
        if (_lv.SelectedItems.Count > 0 && _lv.SelectedItems[0].Tag is ActivityEntry e && !string.IsNullOrEmpty(e.ActionKind))
        {
            ShowFixAction(e);
            return;
        }
        // Otherwise keep the most recent actionable error visible if any
        var recentAction = _entries.LastOrDefault(x => !string.IsNullOrEmpty(x.ActionKind));
        if (recentAction != null)
            ShowFixAction(recentAction);
        else
        {
            _btnFix.Visible = false;
            _lblFixHint.Text = "";
        }
    }

    private void ShowFixAction(ActivityEntry e)
    {
        _btnFix.Tag = e;
        _btnFix.Text = e.ActionKind switch
        {
            "pull_model" => $"Pull '{e.ActionArg}'",
            "start_ollama" => "Start Ollama",
            "open_config" => "Open config.yaml",
            _ => "Apply Fix",
        };
        _btnFix.Visible = true;
        _lblFixHint.Text = e.SuggestedFix;
    }

    private bool _fixBusy;

    private async Task TriggerSelectedFixAsync()
    {
        if (_fixBusy || IsDisposed) return;
        ActivityEntry? e = null;
        if (_lv.SelectedItems.Count > 0 && _lv.SelectedItems[0].Tag is ActivityEntry sel && !string.IsNullOrEmpty(sel.ActionKind))
            e = sel;
        else if (_btnFix.Tag is ActivityEntry btnE)
            e = btnE;
        if (e == null) return;

        _fixBusy = true;
        _btnFix.Enabled = false;
        try
        {
            if (e.ActionKind == "pull_model" && OnPullModelRequested != null)
                await OnPullModelRequested.Invoke(e.ActionArg);
            else if (e.ActionKind == "start_ollama" && OnStartOllamaRequested != null)
                await OnStartOllamaRequested.Invoke();
            else if (e.ActionKind == "open_config")
                OnOpenConfigRequested?.Invoke();
        }
        finally
        {
            _fixBusy = false;
            if (!IsDisposed)
                _btnFix.Enabled = true;
        }
    }

    private void CopyDiagnostics()
    {
        try
        {
            var text = OnBuildDiagnostics?.Invoke() ?? "No diagnostics provider attached.";
            Clipboard.SetText(text);
            _btnCopyDiag.Text = "✓ Copied!";
            var t = new System.Windows.Forms.Timer { Interval = 1600 };
            t.Tick += (_, _) =>
            {
                t.Stop();
                t.Dispose();
                if (!IsDisposed) _btnCopyDiag.Text = "Copy Diagnostics";
            };
            t.Start();
        }
        catch { }
    }

    private void ResizeColumns()
    {
        if (_updatingCols || _lv.Columns.Count < 4) return;
        int avail = _lv.ClientSize.Width - 6;
        if (avail < 200) return;
        _updatingCols = true;
        try
        {
            int wTime = 66;
            int wType = 78;
            int wFix = Math.Max(150, (int)(avail * 0.30));
            int wEvent = Math.Max(140, avail - wTime - wType - wFix);
            _lv.Columns[0].Width = wTime;
            _lv.Columns[1].Width = wType;
            _lv.Columns[2].Width = wEvent;
            _lv.Columns[3].Width = wFix;
        }
        finally
        {
            _updatingCols = false;
        }
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing) _fontList.Dispose();
        base.Dispose(disposing);
    }
}
