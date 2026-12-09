using System.Diagnostics;
using System.Drawing;
using System.Reflection;

namespace JltDesktop;

/// <summary>
/// Classic WinForms dialog for browsing, inspecting, exporting partial DOCX from,
/// and resuming saved .jlt_snapshot.json files and live work/*/project.db checkpoints.
/// </summary>
public sealed class SnapshotBrowserDialog : Form
{
    private readonly PythonBridge _bridge;
    private readonly ListView _lv = new();
    private readonly Label _lblDetail = new();
    private readonly Button _btnRefresh = new();
    private readonly Button _btnBrowseFile = new();
    private readonly Button _btnExportPartial = new();
    private readonly Button _btnOpenPartial = new();
    private readonly Button _btnDeleteSnap = new();
    private readonly Button _btnLoad = new();
    private readonly Button _btnResumeNow = new();
    private readonly Button _btnCancel = new();

    private readonly Font _fontNormal = new("Segoe UI", 9f);
    private readonly Font _fontBold = new("Segoe UI", 9f, FontStyle.Bold);
    private readonly Font _fontMono = new("Consolas", 8.5f);

    private List<SnapshotItem> _items = new();

    public SnapshotItem? SelectedSnapshot { get; private set; }
    public string? BrowsedExternalFile { get; private set; }
    public bool StartImmediately { get; private set; }

    public SnapshotBrowserDialog(PythonBridge bridge, IEnumerable<SnapshotItem>? initialItems = null)
    {
        _bridge = bridge;
        Text = "Snapshots & Resumable Checkpoints";
        Font = _fontNormal;
        StartPosition = FormStartPosition.CenterParent;
        MinimizeBox = false;
        Size = new Size(860, 480);
        MinimumSize = new Size(680, 380);

        BuildUi();
        if (initialItems != null)
        {
            _items = initialItems.ToList();
            PopulateList();
        }

        Shown += async (_, _) =>
        {
            if (_items.Count == 0)
                await RefreshAsync();
        };
        FormClosed += (_, _) =>
        {
            _fontNormal.Dispose();
            _fontBold.Dispose();
            _fontMono.Dispose();
        };
    }

    private void BuildUi()
    {
        var root = new Panel { Dock = DockStyle.Fill, Padding = new Padding(10) };

        // Top bar
        var topBar = new Panel { Dock = DockStyle.Top, Height = 32, Padding = new Padding(0, 0, 0, 4) };
        var lblIntro = new Label
        {
            Text = "Select a saved snapshot or paused checkpoint to resume mid-phase right where you left off:",
            Dock = DockStyle.Fill,
            TextAlign = ContentAlignment.MiddleLeft,
            AutoEllipsis = true
        };
        var topBtns = new FlowLayoutPanel
        {
            Dock = DockStyle.Right,
            AutoSize = true,
            FlowDirection = FlowDirection.RightToLeft,
            WrapContents = false,
            Padding = new Padding(0)
        };

        _btnBrowseFile.Text = "Browse File...";
        _btnBrowseFile.AutoSize = true;
        _btnBrowseFile.AutoSizeMode = AutoSizeMode.GrowAndShrink;
        _btnBrowseFile.Padding = new Padding(7, 1, 7, 1);
        _btnBrowseFile.Margin = new Padding(4, 1, 0, 1);
        _btnBrowseFile.Click += (_, _) => BrowseExternalSnapshot();

        _btnRefresh.Text = "Refresh";
        _btnRefresh.AutoSize = true;
        _btnRefresh.AutoSizeMode = AutoSizeMode.GrowAndShrink;
        _btnRefresh.Padding = new Padding(7, 1, 7, 1);
        _btnRefresh.Margin = new Padding(4, 1, 4, 1);
        _btnRefresh.Click += async (_, _) => await RefreshAsync();

        topBtns.Controls.Add(_btnBrowseFile);
        topBtns.Controls.Add(_btnRefresh);
        topBar.Controls.Add(lblIntro);
        topBar.Controls.Add(topBtns);

        // Details box
        var grpDetail = new GroupBox { Text = "Selected Snapshot Details", Dock = DockStyle.Bottom, Height = 92, Padding = new Padding(8, 2, 8, 6) };
        _lblDetail.Dock = DockStyle.Fill;
        _lblDetail.Font = _fontMono;
        _lblDetail.ForeColor = Color.FromArgb(40, 44, 50);
        _lblDetail.Text = "Select an item above to inspect stage-by-stage checkpoint progress.";
        grpDetail.Controls.Add(_lblDetail);

        // Bottom actions bar
        var bottomBar = new Panel { Dock = DockStyle.Bottom, Height = 38, Padding = new Padding(0, 8, 0, 0) };
        var leftFlow = new FlowLayoutPanel
        {
            Dock = DockStyle.Left,
            AutoSize = true,
            FlowDirection = FlowDirection.LeftToRight,
            WrapContents = false
        };
        var rightFlow = new FlowLayoutPanel
        {
            Dock = DockStyle.Right,
            AutoSize = true,
            FlowDirection = FlowDirection.RightToLeft,
            WrapContents = false
        };

        _btnExportPartial.Text = "Export Partial DOCX + Snapshot";
        _btnExportPartial.AutoSize = true;
        _btnExportPartial.AutoSizeMode = AutoSizeMode.GrowAndShrink;
        _btnExportPartial.MinimumSize = new Size(165, 28);
        _btnExportPartial.Padding = new Padding(7, 1, 7, 1);
        _btnExportPartial.Margin = new Padding(0, 0, 6, 0);
        _btnExportPartial.Enabled = false;
        _btnExportPartial.Click += async (_, _) => await ExportSelectedSnapshotAsync();

        _btnOpenPartial.Text = "Open Partial DOCX";
        _btnOpenPartial.AutoSize = true;
        _btnOpenPartial.AutoSizeMode = AutoSizeMode.GrowAndShrink;
        _btnOpenPartial.MinimumSize = new Size(116, 28);
        _btnOpenPartial.Padding = new Padding(7, 1, 7, 1);
        _btnOpenPartial.Margin = new Padding(0, 0, 6, 0);
        _btnOpenPartial.Enabled = false;
        _btnOpenPartial.Click += (_, _) => OpenSelectedPartialDocx();

        _btnDeleteSnap.Text = "Delete Snapshot";
        _btnDeleteSnap.AutoSize = true;
        _btnDeleteSnap.AutoSizeMode = AutoSizeMode.GrowAndShrink;
        _btnDeleteSnap.MinimumSize = new Size(104, 28);
        _btnDeleteSnap.Padding = new Padding(7, 1, 7, 1);
        _btnDeleteSnap.Margin = new Padding(0, 0, 0, 0);
        _btnDeleteSnap.Enabled = false;
        _btnDeleteSnap.Click += async (_, _) => await DeleteSelectedSnapshotAsync();

        leftFlow.Controls.AddRange(new Control[] { _btnExportPartial, _btnOpenPartial, _btnDeleteSnap });

        _btnCancel.Text = "Close";
        _btnCancel.AutoSize = true;
        _btnCancel.AutoSizeMode = AutoSizeMode.GrowAndShrink;
        _btnCancel.MinimumSize = new Size(72, 28);
        _btnCancel.Margin = new Padding(6, 0, 0, 0);
        _btnCancel.DialogResult = DialogResult.Cancel;

        _btnLoad.Text = "Select Snapshot";
        _btnLoad.AutoSize = true;
        _btnLoad.AutoSizeMode = AutoSizeMode.GrowAndShrink;
        _btnLoad.MinimumSize = new Size(108, 28);
        _btnLoad.Padding = new Padding(8, 1, 8, 1);
        _btnLoad.Margin = new Padding(6, 0, 0, 0);
        _btnLoad.Enabled = false;
        _btnLoad.Click += (_, _) => ConfirmSelection(startImmediately: false);

        _btnResumeNow.Text = "▶  Resume Now";
        _btnResumeNow.Font = _fontBold;
        _btnResumeNow.AutoSize = true;
        _btnResumeNow.AutoSizeMode = AutoSizeMode.GrowAndShrink;
        _btnResumeNow.MinimumSize = new Size(124, 28);
        _btnResumeNow.FlatStyle = FlatStyle.Flat;
        _btnResumeNow.FlatAppearance.BorderSize = 1;
        _btnResumeNow.FlatAppearance.MouseOverBackColor = Color.FromArgb(44, 214, 90);
        _btnResumeNow.FlatAppearance.MouseDownBackColor = Color.FromArgb(22, 162, 62);
        _btnResumeNow.Padding = new Padding(10, 1, 10, 1);
        _btnResumeNow.Margin = new Padding(0, 0, 0, 0);
        _btnResumeNow.Cursor = Cursors.Hand;
        _btnResumeNow.Enabled = false;
        _btnResumeNow.Click += (_, _) => ConfirmSelection(startImmediately: true);

        rightFlow.Controls.Add(_btnCancel);
        rightFlow.Controls.Add(_btnLoad);
        rightFlow.Controls.Add(_btnResumeNow);

        bottomBar.Controls.Add(leftFlow);
        bottomBar.Controls.Add(rightFlow);

        // Main ListView
        _lv.Dock = DockStyle.Fill;
        _lv.View = View.Details;
        _lv.FullRowSelect = true;
        _lv.MultiSelect = false;
        _lv.HideSelection = false;
        _lv.GridLines = true;
        typeof(Control).GetProperty("DoubleBuffered", BindingFlags.Instance | BindingFlags.NonPublic)?.SetValue(_lv, true);
        _lv.Columns.Add("Book / Project", 260);
        _lv.Columns.Add("Stage", 130);
        _lv.Columns.Add("Overall", 64);
        _lv.Columns.Add("Lines Ready", 104);
        _lv.Columns.Add("Source", 84);
        _lv.Columns.Add("Saved At", 134);
        _lv.SelectedIndexChanged += (_, _) => UpdateSelectionUi();
        _lv.DoubleClick += (_, _) =>
        {
            if (CurrentItem() != null)
                ConfirmSelection(startImmediately: false);
        };

        root.Controls.Add(_lv);
        root.Controls.Add(grpDetail);
        root.Controls.Add(bottomBar);
        root.Controls.Add(topBar);
        Controls.Add(root);
        CancelButton = _btnCancel;
    }

    private SnapshotItem? CurrentItem()
        => _lv.SelectedItems.Count > 0 ? _lv.SelectedItems[0].Tag as SnapshotItem : null;

    private async Task RefreshAsync()
    {
        if (IsDisposed) return;
        _btnRefresh.Enabled = false;
        _lblDetail.Text = "Scanning output/ and work/ for snapshots and resumable checkpoints...";
        try
        {
            _items = await _bridge.ListSnapshotsAsync();
            if (IsDisposed) return;
            PopulateList();
        }
        catch (Exception ex)
        {
            if (!IsDisposed)
                _lblDetail.Text = $"Could not scan snapshots: {ex.Message}";
        }
        finally
        {
            if (!IsDisposed)
                _btnRefresh.Enabled = true;
        }
    }

    private void PopulateList()
    {
        _lv.BeginUpdate();
        _lv.Items.Clear();
        foreach (var it in _items)
        {
            var lvi = new ListViewItem(it.DisplayTitle) { Tag = it };
            lvi.SubItems.Add(FormatStageName(it.StoppedStage));
            lvi.SubItems.Add($"{it.OverallPct:F0}%");
            lvi.SubItems.Add($"{it.TranslatedBlocks:N0} / {it.TotalBlocks:N0}");
            lvi.SubItems.Add(it.Kind.Equals("snapshot", StringComparison.OrdinalIgnoreCase) ? "Snapshot" : "Checkpoint");
            lvi.SubItems.Add(it.SavedAt);

            if (it.Completed)
            {
                lvi.ForeColor = Color.FromArgb(100, 110, 104);
            }
            else
            {
                lvi.Font = _fontBold;
                lvi.ForeColor = Color.FromArgb(20, 70, 140);
            }
            _lv.Items.Add(lvi);
        }
        _lv.EndUpdate();

        if (_lv.Items.Count > 0)
            _lv.Items[0].Selected = true;
        else
            _lblDetail.Text = "No snapshots or paused checkpoints found yet. Use 'Stop & Save' during a run to create one, or click 'Browse File...' to open an external .jlt_snapshot.json.";

        UpdateSelectionUi();
    }

    private void UpdateSelectionUi()
    {
        var it = CurrentItem();
        bool has = it != null;
        _btnLoad.Enabled = has;
        _btnResumeNow.Enabled = has;
        if (has)
        {
            _btnResumeNow.BackColor = Color.FromArgb(32, 196, 78);
            _btnResumeNow.ForeColor = Color.White;
            _btnResumeNow.FlatAppearance.BorderColor = Color.FromArgb(20, 142, 54);
        }
        else
        {
            _btnResumeNow.BackColor = Color.FromArgb(158, 226, 176);
            _btnResumeNow.ForeColor = Color.FromArgb(55, 105, 68);
            _btnResumeNow.FlatAppearance.BorderColor = Color.FromArgb(100, 178, 120);
        }

        _btnExportPartial.Enabled = has && it!.TranslatedBlocks > 0;
        _btnOpenPartial.Enabled = has && !string.IsNullOrWhiteSpace(it!.PartialDocx) && File.Exists(it.PartialDocx);
        _btnDeleteSnap.Enabled = has && !string.IsNullOrWhiteSpace(it!.SnapshotPath) && File.Exists(it.SnapshotPath);

        if (it == null) return;

        int tc = Math.Max(1, it.TotalChunks);
        string StageCount(string k) => it.StageChunks.TryGetValue(k, out var v) ? $"{v}/{tc}" : $"0/{tc}";
        var glStr = it.GlossaryBuilt ? "Done" : "Pending";
        var partialStr = (!string.IsNullOrWhiteSpace(it.PartialDocx) && File.Exists(it.PartialDocx))
            ? Path.GetFileName(it.PartialDocx)
            : "(not exported yet — click 'Export Partial DOCX + Snapshot')";

        _lblDetail.Text =
            $"Stages: Glossary={glStr} | T1={StageCount("translate:fidelity")} | T2={StageCount("translate:literary")} | T3={StageCount("translate:balanced")} | Judge={StageCount("judge")} | Editor={StageCount("edit")}\n" +
            $"Chapters: {it.Chapters} (filter: {(string.IsNullOrEmpty(it.ChaptersSpec) ? "all" : it.ChaptersSpec)}) | Partial DOCX: {partialStr}\n" +
            $"Target: {it.Target}";
    }

    private void ConfirmSelection(bool startImmediately)
    {
        var it = CurrentItem();
        if (it == null) return;
        SelectedSnapshot = it;
        BrowsedExternalFile = null;
        StartImmediately = startImmediately;
        DialogResult = DialogResult.OK;
        Close();
    }

    private void BrowseExternalSnapshot()
    {
        using var dlg = new OpenFileDialog
        {
            Title = "Select a .jlt_snapshot.json File",
            Filter = "Resume Snapshots (*.jlt_snapshot.json)|*.jlt_snapshot.json|All JSON Files (*.json)|*.json"
        };
        var outDir = Path.Combine(_bridge.RepoRoot, "output");
        if (Directory.Exists(outDir)) dlg.InitialDirectory = outDir;
        if (dlg.ShowDialog(this) == DialogResult.OK)
        {
            BrowsedExternalFile = dlg.FileName;
            SelectedSnapshot = null;
            StartImmediately = false;
            DialogResult = DialogResult.OK;
            Close();
        }
    }

    private async Task ExportSelectedSnapshotAsync()
    {
        var it = CurrentItem();
        if (it == null || IsDisposed) return;
        _btnExportPartial.Enabled = false;
        _lblDetail.Text = "Exporting partial DOCX and writing portable .jlt_snapshot.json...";
        try
        {
            var res = await _bridge.CreateSnapshotAsync(it.Target);
            if (IsDisposed) return;
            await RefreshAsync();
            if (IsDisposed) return;
            if (res != null && !string.IsNullOrWhiteSpace(res.PartialDocx))
            {
                MessageBox.Show(
                    $"Partial DOCX and resume snapshot created!\n\n" +
                    $"Partial DOCX: {res.PartialDocx}\n" +
                    $"Snapshot: {res.SnapshotPath}\n" +
                    $"Translated lines: {res.TranslatedBlocks:N0} / {res.TotalBlocks:N0}",
                    "Snapshot Exported",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Information);
            }
        }
        catch (Exception ex)
        {
            if (!IsDisposed)
                MessageBox.Show($"Snapshot export failed:\n{ex.Message}", "Error", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
        finally
        {
            if (!IsDisposed)
                UpdateSelectionUi();
        }
    }

    private void OpenSelectedPartialDocx()
    {
        var it = CurrentItem();
        if (it == null || string.IsNullOrWhiteSpace(it.PartialDocx) || !File.Exists(it.PartialDocx)) return;
        try
        {
            using var _ = Process.Start(new ProcessStartInfo(it.PartialDocx) { UseShellExecute = true });
        }
        catch (Exception ex)
        {
            MessageBox.Show($"Could not open file:\n{it.PartialDocx}\n\n{ex.Message}", "Open Failed", MessageBoxButtons.OK, MessageBoxIcon.Warning);
        }
    }

    private async Task DeleteSelectedSnapshotAsync()
    {
        var it = CurrentItem();
        if (it == null || string.IsNullOrWhiteSpace(it.SnapshotPath) || !File.Exists(it.SnapshotPath)) return;
        var ans = MessageBox.Show(
            $"Delete snapshot manifest file?\n\n{it.SnapshotPath}\n\n(Your underlying SQLite checkpoint in work/ will stay intact.)",
            "Delete Snapshot",
            MessageBoxButtons.YesNo,
            MessageBoxIcon.Question);
        if (ans != DialogResult.Yes) return;

        try
        {
            File.Delete(it.SnapshotPath);
            var workSnap = Path.Combine(it.ProjDir, "latest.jlt_snapshot.json");
            if (File.Exists(workSnap)) File.Delete(workSnap);
        }
        catch (Exception ex)
        {
            MessageBox.Show($"Could not delete snapshot:\n{ex.Message}", "Error", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
        await RefreshAsync();
    }

    private static string FormatStageName(string stageKey) => stageKey switch
    {
        "Glossary Mining" => "Glossary",
        "Translate (fidelity)" => "T1 (Fidelity)",
        "Translate (literary)" => "T2 (Literary)",
        "Translate (balanced)" => "T3 (Balanced)",
        "Judge & Synthesize" => "Judge (Merge)",
        "Editorial Pass" => "Editor (Polish)",
        _ => stageKey
    };
}
