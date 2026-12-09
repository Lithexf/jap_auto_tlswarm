using System.Diagnostics;
using System.Drawing;
using System.Reflection;

namespace EnKamiSetupWizard;

/// <summary>
/// Simple, classic white Windows Setup & Dependency Wizard for EnKami JP-EN Translator.
/// Guides the user through install directory confirmation, Python/.venv setup, Ollama detection/install,
/// and downloading any missing AI models from config.yaml.
/// </summary>
public sealed class SetupWizardForm : Form
{
    private static readonly Color BgWhite = Color.White;
    private static readonly Color BgSubtle = Color.FromArgb(247, 248, 250);
    private static readonly Color BorderGray = Color.FromArgb(208, 213, 221);
    private static readonly Color TextDark = Color.FromArgb(24, 28, 34);
    private static readonly Color TextMuted = Color.FromArgb(95, 104, 118);
    private static readonly Color AccentGreen = Color.FromArgb(38, 152, 68);
    private static readonly Color AccentGreenDark = Color.FromArgb(28, 125, 54);
    private static readonly Color AccentAmber = Color.FromArgb(166, 98, 12);

    private readonly SetupEngine _engine = new();
    private EnvironmentStatus? _env;
    private List<ModelRequirement> _models = [];
    private CancellationTokenSource? _cts;
    private int _step; // 0=Env/Ollama, 1=Models, 2=Installing, 3=Finish
    private bool _installRunning;
    private bool _installSucceeded;

    // Cached GDI resources (disposed on FormClosed)
    private readonly Font _fontBase = new("Segoe UI", 9.5f);
    private readonly Font _fontBold = new("Segoe UI", 9.5f, FontStyle.Bold);
    private readonly Font _fontHeaderTitle = new("Segoe UI", 13.5f, FontStyle.Bold);
    private readonly Font _fontStepRegular = new("Segoe UI", 9f);
    private readonly Font _fontStepBold = new("Segoe UI", 9f, FontStyle.Bold);
    private readonly Font _fontMono = new("Consolas", 9f);
    private readonly Font _fontFinish = new("Segoe UI", 12f, FontStyle.Bold);
    private readonly Bitmap? _headerBitmap;
    private readonly Icon? _ownedIcon;

    // Header
    private readonly Label _lblHeaderTitle;
    private readonly Label _lblHeaderSubtitle;
    private readonly Label[] _stepLabels = new Label[4];

    // Step Panels
    private readonly Panel _contentHost;
    private readonly Panel _panelEnv;
    private readonly Panel _panelModels;
    private readonly Panel _panelProgress;
    private readonly Panel _panelFinish;

    // Step 1 controls
    private readonly TextBox _txtInstallDir;
    private readonly Button _btnBrowseDir;
    private readonly Label _lblPythonStatus;
    private readonly CheckBox _chkSetupPython;
    private readonly Label _lblOllamaStatus;
    private readonly RadioButton _rbOllamaHave;
    private readonly RadioButton _rbOllamaInstall;
    private readonly RadioButton _rbOllamaSkip;
    private readonly Button _btnRescan;

    // Step 2 controls
    private readonly Label _lblModelsIntro;
    private readonly ListView _lvModels;
    private readonly Label _lblDownloadSummary;
    private readonly Button _btnSelectMissing;
    private readonly Button _btnSelectNone;
    private readonly Button _btnRefreshModels;

    // Step 3 controls
    private readonly Label _lblCurrentTask;
    private readonly ProgressBar _progressBar;
    private readonly TextBox _txtLog;

    // Step 4 controls
    private readonly Label _lblFinishHeadline;
    private readonly TextBox _txtFinishSummary;
    private readonly CheckBox _chkLaunchApp;

    // Footer buttons
    private readonly Button _btnBack;
    private readonly Button _btnNext;
    private readonly Button _btnCancel;

    public SetupWizardForm(string initialInstallDir)
    {
        Text = "EnKami JP-EN Translator — Setup Wizard";
        StartPosition = FormStartPosition.CenterScreen;
        MinimumSize = new Size(720, 560);
        Size = new Size(780, 600);
        BackColor = BgWhite;
        ForeColor = TextDark;
        Font = _fontBase;
        _ownedIcon = LoadEmbeddedIcon();
        if (_ownedIcon is not null) Icon = _ownedIcon;
        _headerBitmap = _ownedIcon?.ToBitmap();

        // ── Top White Header ──────────────────────────────────────────────────
        var header = new Panel
        {
            Dock = DockStyle.Top,
            Height = 76,
            BackColor = BgWhite,
            Padding = new Padding(20, 12, 20, 10),
        };
        header.Paint += (_, e) =>
        {
            using var pen = new Pen(BorderGray);
            e.Graphics.DrawLine(pen, 0, header.Height - 1, header.Width, header.Height - 1);
        };

        var picIcon = new PictureBox
        {
            Size = new Size(42, 42),
            Location = new Point(20, 16),
            SizeMode = PictureBoxSizeMode.Zoom,
            Image = _headerBitmap,
        };
        _lblHeaderTitle = new Label
        {
            Text = "EnKami JP-EN Translator Setup",
            Font = _fontHeaderTitle,
            ForeColor = TextDark,
            AutoSize = true,
            Location = new Point(74, 13),
        };
        _lblHeaderSubtitle = new Label
        {
            Text = "Configure installation location, Python libraries, Ollama inference engine, and local AI models.",
            Font = _fontStepRegular,
            ForeColor = TextMuted,
            AutoSize = true,
            Location = new Point(75, 41),
        };
        header.Controls.AddRange([picIcon, _lblHeaderTitle, _lblHeaderSubtitle]);

        // ── Step Breadcrumb Strip ─────────────────────────────────────────────
        var stepBar = new FlowLayoutPanel
        {
            Dock = DockStyle.Top,
            Height = 36,
            BackColor = BgSubtle,
            Padding = new Padding(20, 8, 20, 6),
            WrapContents = false,
        };
        stepBar.Paint += (_, e) =>
        {
            using var pen = new Pen(BorderGray);
            e.Graphics.DrawLine(pen, 0, stepBar.Height - 1, stepBar.Width, stepBar.Height - 1);
        };
        string[] stepNames = ["1. Location & Ollama", "2. AI Models", "3. Installing", "4. Finish"];
        for (int i = 0; i < stepNames.Length; i++)
        {
            var lbl = new Label
            {
                Text = stepNames[i],
                AutoSize = true,
                Font = _fontStepRegular,
                ForeColor = TextMuted,
                Margin = new Padding(0, 0, 6, 0),
            };
            _stepLabels[i] = lbl;
            stepBar.Controls.Add(lbl);
            if (i < stepNames.Length - 1)
            {
                stepBar.Controls.Add(new Label
                {
                    Text = "›",
                    AutoSize = true,
                    ForeColor = Color.FromArgb(160, 168, 180),
                    Margin = new Padding(0, 0, 8, 0),
                });
            }
        }

        // ── Bottom Footer ─────────────────────────────────────────────────────
        var footer = new Panel
        {
            Dock = DockStyle.Bottom,
            Height = 58,
            BackColor = BgSubtle,
            Padding = new Padding(20, 12, 20, 12),
        };
        footer.Paint += (_, e) =>
        {
            using var pen = new Pen(BorderGray);
            e.Graphics.DrawLine(pen, 0, 0, footer.Width, 0);
        };

        _btnCancel = new Button
        {
            Text = "Cancel",
            Width = 92,
            Height = 32,
            BackColor = BgWhite,
            ForeColor = TextDark,
            FlatStyle = FlatStyle.Standard,
            Anchor = AnchorStyles.Right | AnchorStyles.Top,
        };
        _btnNext = new Button
        {
            Text = "Next >",
            Width = 112,
            Height = 32,
            BackColor = AccentGreen,
            ForeColor = Color.White,
            FlatStyle = FlatStyle.Flat,
            Font = _fontBold,
            Anchor = AnchorStyles.Right | AnchorStyles.Top,
        };
        _btnNext.FlatAppearance.BorderColor = AccentGreenDark;
        _btnBack = new Button
        {
            Text = "< Back",
            Width = 92,
            Height = 32,
            BackColor = BgWhite,
            ForeColor = TextDark,
            FlatStyle = FlatStyle.Standard,
            Anchor = AnchorStyles.Right | AnchorStyles.Top,
        };

        footer.Resize += (_, _) =>
        {
            int right = footer.ClientSize.Width - 20;
            _btnCancel.Location = new Point(right - _btnCancel.Width, 13);
            _btnNext.Location = new Point(_btnCancel.Left - _btnNext.Width - 10, 13);
            _btnBack.Location = new Point(_btnNext.Left - _btnBack.Width - 8, 13);
        };
        footer.Controls.AddRange([_btnBack, _btnNext, _btnCancel]);

        // ── Content Host ──────────────────────────────────────────────────────
        _contentHost = new Panel
        {
            Dock = DockStyle.Fill,
            BackColor = BgWhite,
            Padding = new Padding(20, 14, 20, 14),
        };

        // ── STEP 1 PANEL: Location, Python & Ollama ───────────────────────────
        _panelEnv = new Panel { Dock = DockStyle.Fill, BackColor = BgWhite };
        var envLayout = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            ColumnCount = 1,
            RowCount = 4,
            BackColor = BgWhite,
        };
        envLayout.RowStyles.Add(new RowStyle(SizeType.Absolute, 84));
        envLayout.RowStyles.Add(new RowStyle(SizeType.Absolute, 96));
        envLayout.RowStyles.Add(new RowStyle(SizeType.Absolute, 152));
        envLayout.RowStyles.Add(new RowStyle(SizeType.Percent, 100));

        // 1A. Install Directory
        var gbDir = new GroupBox
        {
            Text = "Installation Folder",
            Dock = DockStyle.Fill,
            BackColor = BgWhite,
            Padding = new Padding(12, 8, 12, 10),
        };
        var dirRow = new TableLayoutPanel { Dock = DockStyle.Top, Height = 32, ColumnCount = 2 };
        dirRow.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        dirRow.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 106));
        _txtInstallDir = new TextBox
        {
            Text = initialInstallDir,
            Dock = DockStyle.Fill,
            Margin = new Padding(0, 3, 8, 0),
        };
        _btnBrowseDir = new Button
        {
            Text = "Browse...",
            Dock = DockStyle.Fill,
            BackColor = BgWhite,
        };
        dirRow.Controls.Add(_txtInstallDir, 0, 0);
        dirRow.Controls.Add(_btnBrowseDir, 1, 0);
        gbDir.Controls.Add(dirRow);
        envLayout.Controls.Add(gbDir, 0, 0);

        // 1B. Python & Dependencies
        var gbPy = new GroupBox
        {
            Text = "Python Runtime & Required Libraries",
            Dock = DockStyle.Fill,
            BackColor = BgWhite,
            Padding = new Padding(12, 8, 12, 8),
        };
        _lblPythonStatus = new Label
        {
            Text = "Checking Python installation...",
            AutoSize = true,
            ForeColor = TextMuted,
            Location = new Point(14, 24),
        };
        _chkSetupPython = new CheckBox
        {
            Text = "Install Python 3.13 (if missing) and set up .venv + required libraries (PyMuPDF, python-docx, EbookLib, SudachiPy)",
            Checked = true,
            AutoSize = true,
            Location = new Point(14, 52),
        };
        gbPy.Controls.AddRange([_lblPythonStatus, _chkSetupPython]);
        envLayout.Controls.Add(gbPy, 0, 1);

        // 1C. Ollama Inference Engine
        var gbOllama = new GroupBox
        {
            Text = "Ollama Inference Engine — Do you already have Ollama installed?",
            Dock = DockStyle.Fill,
            BackColor = BgWhite,
            Padding = new Padding(12, 8, 12, 8),
        };
        _lblOllamaStatus = new Label
        {
            Text = "Checking Ollama status...",
            AutoSize = true,
            ForeColor = TextMuted,
            Location = new Point(14, 24),
        };
        _rbOllamaHave = new RadioButton
        {
            Text = "Yes — Ollama is already installed on this PC (verify and start service if stopped)",
            AutoSize = true,
            Location = new Point(14, 52),
        };
        _rbOllamaInstall = new RadioButton
        {
            Text = "No — Download and install Ollama automatically (official OllamaSetup.exe / winget)",
            AutoSize = true,
            Location = new Point(14, 78),
            Checked = true,
        };
        _rbOllamaSkip = new RadioButton
        {
            Text = "Skip Ollama setup for now (install models later)",
            AutoSize = true,
            Location = new Point(14, 104),
        };
        gbOllama.Controls.AddRange([_lblOllamaStatus, _rbOllamaHave, _rbOllamaInstall, _rbOllamaSkip]);
        envLayout.Controls.Add(gbOllama, 0, 2);

        // 1D. Rescan row
        var rescanRow = new Panel { Dock = DockStyle.Fill, BackColor = BgWhite };
        _btnRescan = new Button
        {
            Text = "Re-scan Environment",
            Width = 150,
            Height = 30,
            Location = new Point(0, 8),
            BackColor = BgWhite,
        };
        rescanRow.Controls.Add(_btnRescan);
        envLayout.Controls.Add(rescanRow, 0, 3);
        _panelEnv.Controls.Add(envLayout);

        // ── STEP 2 PANEL: Required AI Models ──────────────────────────────────
        _panelModels = new Panel { Dock = DockStyle.Fill, BackColor = BgWhite, Visible = false };
        var modLayout = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            ColumnCount = 1,
            RowCount = 3,
            BackColor = BgWhite,
        };
        modLayout.RowStyles.Add(new RowStyle(SizeType.Absolute, 42));
        modLayout.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        modLayout.RowStyles.Add(new RowStyle(SizeType.Absolute, 42));

        _lblModelsIntro = new Label
        {
            Text = "Check which required local AI models (from config.yaml) are already installed. Missing models are pre-selected to download via Ollama:",
            Dock = DockStyle.Fill,
            ForeColor = TextDark,
        };
        _lvModels = new ListView
        {
            Dock = DockStyle.Fill,
            View = View.Details,
            CheckBoxes = true,
            FullRowSelect = true,
            GridLines = true,
            BackColor = BgWhite,
        };
        _lvModels.Columns.Add("Role", 250);
        _lvModels.Columns.Add("Ollama Model Tag", 265);
        _lvModels.Columns.Add("Size", 74);
        _lvModels.Columns.Add("Status", 110);

        var modBtnPanel = new FlowLayoutPanel
        {
            Dock = DockStyle.Fill,
            BackColor = BgWhite,
            Padding = new Padding(0, 8, 0, 0),
        };
        _btnSelectMissing = new Button { Text = "Select All Missing", Width = 132, Height = 28, BackColor = BgWhite };
        _btnSelectNone = new Button { Text = "Select None", Width = 96, Height = 28, BackColor = BgWhite };
        _btnRefreshModels = new Button { Text = "Refresh Status", Width = 112, Height = 28, BackColor = BgWhite };
        _lblDownloadSummary = new Label
        {
            Text = "",
            AutoSize = true,
            ForeColor = TextMuted,
            Margin = new Padding(14, 6, 0, 0),
        };
        modBtnPanel.Controls.AddRange([_btnSelectMissing, _btnSelectNone, _btnRefreshModels, _lblDownloadSummary]);

        modLayout.Controls.Add(_lblModelsIntro, 0, 0);
        modLayout.Controls.Add(_lvModels, 0, 1);
        modLayout.Controls.Add(modBtnPanel, 0, 2);
        _panelModels.Controls.Add(modLayout);

        // ── STEP 3 PANEL: Live Installation Progress ──────────────────────────
        _panelProgress = new Panel { Dock = DockStyle.Fill, BackColor = BgWhite, Visible = false };
        var progLayout = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            ColumnCount = 1,
            RowCount = 3,
            BackColor = BgWhite,
        };
        progLayout.RowStyles.Add(new RowStyle(SizeType.Absolute, 28));
        progLayout.RowStyles.Add(new RowStyle(SizeType.Absolute, 32));
        progLayout.RowStyles.Add(new RowStyle(SizeType.Percent, 100));

        _lblCurrentTask = new Label
        {
            Text = "Preparing installation...",
            Dock = DockStyle.Fill,
            Font = _fontBold,
            ForeColor = TextDark,
        };
        _progressBar = new ProgressBar
        {
            Dock = DockStyle.Top,
            Height = 22,
            Minimum = 0,
            Maximum = 100,
            Style = ProgressBarStyle.Continuous,
        };
        _txtLog = new TextBox
        {
            Dock = DockStyle.Fill,
            Multiline = true,
            ReadOnly = true,
            MaxLength = 0,
            ScrollBars = ScrollBars.Vertical,
            Font = _fontMono,
            BackColor = BgSubtle,
            ForeColor = TextDark,
            BorderStyle = BorderStyle.FixedSingle,
        };

        progLayout.Controls.Add(_lblCurrentTask, 0, 0);
        progLayout.Controls.Add(_progressBar, 0, 1);
        progLayout.Controls.Add(_txtLog, 0, 2);
        _panelProgress.Controls.Add(progLayout);

        // ── STEP 4 PANEL: Finish ──────────────────────────────────────────────
        _panelFinish = new Panel { Dock = DockStyle.Fill, BackColor = BgWhite, Visible = false };
        var finLayout = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            ColumnCount = 1,
            RowCount = 3,
            BackColor = BgWhite,
        };
        finLayout.RowStyles.Add(new RowStyle(SizeType.Absolute, 34));
        finLayout.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        finLayout.RowStyles.Add(new RowStyle(SizeType.Absolute, 38));

        _lblFinishHeadline = new Label
        {
            Text = "Setup Complete",
            Font = _fontFinish,
            ForeColor = AccentGreenDark,
            Dock = DockStyle.Fill,
        };
        _txtFinishSummary = new TextBox
        {
            Dock = DockStyle.Fill,
            Multiline = true,
            ReadOnly = true,
            ScrollBars = ScrollBars.Vertical,
            Font = _fontBase,
            BackColor = BgSubtle,
            ForeColor = TextDark,
            BorderStyle = BorderStyle.FixedSingle,
        };
        _chkLaunchApp = new CheckBox
        {
            Text = "Launch EnKami JP-EN Translator now",
            Checked = true,
            AutoSize = true,
            Margin = new Padding(0, 10, 0, 0),
        };

        finLayout.Controls.Add(_lblFinishHeadline, 0, 0);
        finLayout.Controls.Add(_txtFinishSummary, 0, 1);
        finLayout.Controls.Add(_chkLaunchApp, 0, 2);
        _panelFinish.Controls.Add(finLayout);

        _contentHost.Controls.AddRange([_panelEnv, _panelModels, _panelProgress, _panelFinish]);

        Controls.Add(_contentHost);
        Controls.Add(stepBar);
        Controls.Add(header);
        Controls.Add(footer);

        // ── Events ────────────────────────────────────────────────────────────
        _btnBrowseDir.Click += (_, _) => BrowseInstallDir();
        _btnRescan.Click += async (_, _) => await RefreshEnvironmentAsync();
        _btnRefreshModels.Click += async (_, _) => await RefreshEnvironmentAsync();
        _btnSelectMissing.Click += (_, _) => SetMissingModelsChecked(true);
        _btnSelectNone.Click += (_, _) => SetAllModelsChecked(false);
        _lvModels.ItemChecked += (_, _) => UpdateDownloadSummary();

        _btnBack.Click += (_, _) =>
        {
            if (_step == 1) ShowStep(0);
        };
        _btnNext.Click += async (_, _) => await HandleNextOrInstallAsync();
        _btnCancel.Click += (_, _) => HandleCancel();

        Shown += async (_, _) =>
        {
            ShowStep(0);
            await RefreshEnvironmentAsync();
        };
        FormClosing += (_, e) =>
        {
            if (_installRunning)
            {
                var ans = MessageBox.Show(
                    this,
                    "Installation is currently in progress.\n\nCancel the running installation?",
                    "Installation In Progress",
                    MessageBoxButtons.YesNo,
                    MessageBoxIcon.Warning);
                e.Cancel = true;
                if (ans == DialogResult.Yes)
                {
                    _cts?.Cancel();
                    AppendLog("Cancellation requested by user...");
                }
            }
        };
        FormClosed += (_, _) =>
        {
            _cts?.Cancel();
            _cts?.Dispose();
            _cts = null;
            _headerBitmap?.Dispose();
            _ownedIcon?.Dispose();
            _fontBase.Dispose();
            _fontBold.Dispose();
            _fontHeaderTitle.Dispose();
            _fontStepRegular.Dispose();
            _fontStepBold.Dispose();
            _fontMono.Dispose();
            _fontFinish.Dispose();
        };
    }

    private static Icon? LoadEmbeddedIcon()
    {
        try
        {
            var asm = Assembly.GetExecutingAssembly();
            using var s = asm.GetManifestResourceStream("EnKamiSetupWizard.jp_logo.ico");
            if (s is not null) return new Icon(s);
        }
        catch { }
        return null;
    }

    private void BrowseInstallDir()
    {
        using var dlg = new FolderBrowserDialog
        {
            Description = "Choose the EnKami JP-EN Translator installation folder",
            SelectedPath = Directory.Exists(_txtInstallDir.Text) ? _txtInstallDir.Text : Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            UseDescriptionForTitle = true,
        };
        if (dlg.ShowDialog(this) == DialogResult.OK)
        {
            _txtInstallDir.Text = dlg.SelectedPath;
            _ = RefreshEnvironmentAsync();
        }
    }

    private async Task RefreshEnvironmentAsync()
    {
        if (IsDisposed) return;
        _btnRescan.Enabled = false;
        _btnRefreshModels.Enabled = false;
        _btnNext.Enabled = false;
        _lblPythonStatus.Text = "Scanning Python installation...";
        _lblOllamaStatus.Text = "Scanning Ollama service...";

        try
        {
            var dir = _txtInstallDir.Text.Trim();
            _env = await _engine.DetectEnvironmentAsync(dir);
            if (IsDisposed) return;
            _models = _engine.LoadRequiredModels(dir, _env.InstalledModels);

            if (_env.PythonFound)
            {
                _lblPythonStatus.Text = _env.VenvReady
                    ? $"Detected: {_env.PythonVersion} (project .venv already exists)"
                    : $"Detected: {_env.PythonVersion} ({_env.PythonPath}) — will create .venv & install libraries";
                _lblPythonStatus.ForeColor = AccentGreenDark;
            }
            else
            {
                _lblPythonStatus.Text = "Not detected: Python 3.11+ is required and will be installed automatically.";
                _lblPythonStatus.ForeColor = AccentAmber;
            }

            if (_env.OllamaRunning)
            {
                _lblOllamaStatus.Text = $"Detected: Ollama {_env.OllamaVersion} is installed and running ({_env.InstalledModels.Count} model(s) found).";
                _lblOllamaStatus.ForeColor = AccentGreenDark;
                _rbOllamaHave.Checked = true;
            }
            else if (_env.OllamaInstalled)
            {
                _lblOllamaStatus.Text = $"Detected: Ollama is installed at {_env.OllamaPath} (service currently stopped).";
                _lblOllamaStatus.ForeColor = AccentGreenDark;
                _rbOllamaHave.Checked = true;
            }
            else
            {
                _lblOllamaStatus.Text = "Not detected: Ollama is required to run local translation models on your GPU.";
                _lblOllamaStatus.ForeColor = AccentAmber;
                _rbOllamaInstall.Checked = true;
            }

            PopulateModelList();
        }
        finally
        {
            if (!IsDisposed)
            {
                _btnRescan.Enabled = true;
                _btnRefreshModels.Enabled = true;
                if (_step <= 1) _btnNext.Enabled = true;
            }
        }
    }

    private void PopulateModelList()
    {
        _lvModels.BeginUpdate();
        _lvModels.Items.Clear();
        foreach (var m in _models)
        {
            var item = new ListViewItem(m.Role)
            {
                Tag = m,
                Checked = !m.IsInstalled,
            };
            item.SubItems.Add(m.Tag);
            item.SubItems.Add($"~{m.ApproxSizeGb:0.0} GB");
            item.SubItems.Add(m.IsInstalled ? "Installed" : "Missing");
            item.ForeColor = m.IsInstalled ? AccentGreenDark : TextDark;
            _lvModels.Items.Add(item);
        }
        _lvModels.EndUpdate();
        UpdateDownloadSummary();
    }

    private void SetMissingModelsChecked(bool check)
    {
        foreach (ListViewItem it in _lvModels.Items)
        {
            if (it.Tag is ModelRequirement m)
                it.Checked = check && !m.IsInstalled;
        }
        UpdateDownloadSummary();
    }

    private void SetAllModelsChecked(bool check)
    {
        foreach (ListViewItem it in _lvModels.Items)
            it.Checked = check;
        UpdateDownloadSummary();
    }

    private void UpdateDownloadSummary()
    {
        int count = 0;
        double gb = 0.0;
        foreach (ListViewItem it in _lvModels.Items)
        {
            if (it.Checked && it.Tag is ModelRequirement m)
            {
                count++;
                gb += m.ApproxSizeGb;
            }
        }
        _lblDownloadSummary.Text = count == 0
            ? "No model downloads selected."
            : $"{count} model(s) selected (~{gb:0.1} GB download).";
    }

    private void ShowStep(int step)
    {
        _step = step;
        _panelEnv.Visible = step == 0;
        _panelModels.Visible = step == 1;
        _panelProgress.Visible = step == 2;
        _panelFinish.Visible = step == 3;

        for (int i = 0; i < _stepLabels.Length; i++)
        {
            bool active = i == step;
            bool done = i < step;
            _stepLabels[i].Font = active ? _fontStepBold : _fontStepRegular;
            _stepLabels[i].ForeColor = active ? TextDark : (done ? AccentGreenDark : TextMuted);
        }

        _btnBack.Visible = step == 1;
        _btnBack.Enabled = step == 1;
        _btnCancel.Visible = step < 3;
        _btnCancel.Enabled = true;
        _btnCancel.Text = step == 2 ? "Cancel" : "Close";

        if (step == 0)
        {
            _lblHeaderTitle.Text = "EnKami JP-EN Translator — Environment & Ollama";
            _lblHeaderSubtitle.Text = "Confirm installation folder, Python runtime, and whether Ollama is already installed.";
            _btnNext.Text = "Next >";
            _btnNext.Enabled = true;
        }
        else if (step == 1)
        {
            _lblHeaderTitle.Text = "EnKami JP-EN Translator — Required AI Models";
            _lblHeaderSubtitle.Text = "Choose which missing local models to download into Ollama (already installed models are unchecked).";
            _btnNext.Text = "Install";
            _btnNext.Enabled = true;
        }
        else if (step == 2)
        {
            _lblHeaderTitle.Text = "Installing Dependencies & AI Models";
            _lblHeaderSubtitle.Text = "Please wait while Python packages, Ollama, and selected models are configured.";
            _btnNext.Text = "Installing...";
            _btnNext.Enabled = false;
        }
        else
        {
            _lblHeaderTitle.Text = _installSucceeded ? "Setup Complete" : "Setup Finished with Warnings";
            _lblHeaderSubtitle.Text = _installSucceeded
                ? "EnKami JP-EN Translator and its selected dependencies are ready to use."
                : "Review the summary below; you can re-run EnKami Dependency Setup anytime from the Start Menu.";
            _btnNext.Text = "Finish";
            _btnNext.Enabled = true;
        }
    }

    private async Task HandleNextOrInstallAsync()
    {
        if (_step == 0)
        {
            var dir = _txtInstallDir.Text.Trim();
            if (string.IsNullOrWhiteSpace(dir))
            {
                MessageBox.Show(this, "Please select a valid installation folder.", "Install Folder Required", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }
            if (_rbOllamaSkip.Checked)
            {
                // Skip models selection if user explicitly skipped Ollama
                SetAllModelsChecked(false);
            }
            ShowStep(1);
            return;
        }

        if (_step == 1)
        {
            await RunInstallationAsync();
            return;
        }

        if (_step == 3)
        {
            if (_chkLaunchApp.Checked)
            {
                var exe = Path.Combine(_txtInstallDir.Text.Trim(), "JP_EN_Translator.exe");
                if (File.Exists(exe))
                {
                    try
                    {
                        Process.Start(new ProcessStartInfo
                        {
                            FileName = exe,
                            WorkingDirectory = _txtInstallDir.Text.Trim(),
                            UseShellExecute = true,
                        });
                    }
                    catch { }
                }
            }
            Close();
        }
    }

    private void HandleCancel()
    {
        if (_installRunning)
        {
            if (MessageBox.Show(this, "Cancel the running installation?", "Cancel Setup", MessageBoxButtons.YesNo, MessageBoxIcon.Question) == DialogResult.Yes)
            {
                _cts?.Cancel();
                AppendLog("Cancellation requested by user...");
            }
            return;
        }
        Close();
    }

    private async Task RunInstallationAsync()
    {
        var installDir = _txtInstallDir.Text.Trim();
        var selectedModels = new List<ModelRequirement>();
        if (!_rbOllamaSkip.Checked)
        {
            foreach (ListViewItem it in _lvModels.Items)
            {
                if (it.Checked && it.Tag is ModelRequirement m)
                    selectedModels.Add(m);
            }
        }

        bool doPython = _chkSetupPython.Checked;
        bool doOllama = !_rbOllamaSkip.Checked;
        bool installOllamaIfMissing = _rbOllamaInstall.Checked;

        int totalSteps = (doPython ? 2 : 0) + (doOllama ? 1 : 0) + selectedModels.Count;
        if (totalSteps == 0)
        {
            _installSucceeded = true;
            _txtFinishSummary.Text = $"Install folder: {installDir}\r\nNo dependency or model downloads were selected.\r\nYou can launch EnKami JP-EN Translator now or re-run Setup anytime.";
            ShowStep(3);
            return;
        }

        _installRunning = true;
        _installSucceeded = false;
        _cts = new CancellationTokenSource();
        var ct = _cts.Token;

        _txtLog.Clear();
        _progressBar.Value = 0;
        ShowStep(2);

        int completedSteps = 0;
        var summaryLines = new List<string> { $"Install folder: {installDir}" };

        void SetProgress(string taskLabel, int stepSubPct = 0)
        {
            if (IsDisposed) return;
            if (InvokeRequired)
            {
                try { BeginInvoke(() => SetProgress(taskLabel, stepSubPct)); } catch (ObjectDisposedException) { } catch (InvalidOperationException) { }
                return;
            }
            _lblCurrentTask.Text = taskLabel;
            double frac = (completedSteps + Math.Clamp(stepSubPct, 0, 100) / 100.0) / Math.Max(1, totalSteps);
            _progressBar.Value = Math.Clamp((int)Math.Round(frac * 100.0), 0, 100);
        }

        try
        {
            if (doPython)
            {
                SetProgress("Checking / installing Python 3.13...");
                var basePy = await _engine.EnsurePythonInstalledAsync(AppendLog, ct);
                completedSteps++;
                SetProgress("Setting up .venv & installing Python dependencies...");
                await _engine.SetupVenvAndPackagesAsync(installDir, basePy, AppendLog, ct);
                completedSteps++;
                summaryLines.Add("Python & .venv: Ready (all required libraries installed)");
            }

            string ollamaExe = "";
            if (doOllama)
            {
                SetProgress(installOllamaIfMissing ? "Installing & starting Ollama..." : "Verifying Ollama service...");
                ollamaExe = await _engine.EnsureOllamaInstalledAndRunningAsync(installOllamaIfMissing, AppendLog, ct);
                completedSteps++;
                summaryLines.Add($"Ollama: Ready ({ollamaExe})");
            }

            int mIdx = 0;
            foreach (var model in selectedModels)
            {
                mIdx++;
                string label = $"Downloading model {mIdx}/{selectedModels.Count}: {model.Tag}";
                SetProgress(label, 0);
                await _engine.PullModelAsync(
                    ollamaExe,
                    model.Tag,
                    AppendLog,
                    pct => SetProgress($"{label} ({pct}%)", pct),
                    ct);
                completedSteps++;
                summaryLines.Add($"Model ready: {model.Tag}");
            }

            SetProgress("All tasks completed!", 100);
            _installSucceeded = true;
            _lblFinishHeadline.Text = "Setup Completed Successfully";
            _lblFinishHeadline.ForeColor = AccentGreenDark;
            _txtFinishSummary.Text = string.Join("\r\n", summaryLines);
        }
        catch (OperationCanceledException)
        {
            AppendLog("Installation cancelled.");
            _lblFinishHeadline.Text = "Setup Cancelled";
            _lblFinishHeadline.ForeColor = AccentAmber;
            summaryLines.Add("Status: Cancelled before completion. Re-run Setup anytime to resume.");
            _txtFinishSummary.Text = string.Join("\r\n", summaryLines);
        }
        catch (Exception ex)
        {
            AppendLog($"ERROR: {ex.Message}");
            _lblFinishHeadline.Text = "Setup Encountered an Error";
            _lblFinishHeadline.ForeColor = Color.FromArgb(185, 38, 38);
            summaryLines.Add($"Error: {ex.Message}");
            summaryLines.Add("You can re-run 'EnKami Dependency & Model Setup' from the Start Menu to retry.");
            _txtFinishSummary.Text = string.Join("\r\n", summaryLines);
        }
        finally
        {
            _installRunning = false;
            _cts?.Dispose();
            _cts = null;
            if (!IsDisposed) ShowStep(3);
        }
    }

    private void AppendLog(string line)
    {
        if (IsDisposed) return;
        if (InvokeRequired)
        {
            try { BeginInvoke(() => AppendLog(line)); } catch (ObjectDisposedException) { } catch (InvalidOperationException) { }
            return;
        }
        _txtLog.AppendText(line + Environment.NewLine);
    }

    public bool RunLayoutSelfTest()
    {
        CreateControl();
        var sizes = new[] { new Size(720, 560), new Size(780, 600), new Size(960, 700) };
        foreach (var sz in sizes)
        {
            Size = sz;
            PerformLayout();
            for (int s = 0; s < 4; s++)
            {
                ShowStep(s);
                PerformLayout();
                if (_contentHost.ClientSize.Width <= 0 || _contentHost.ClientSize.Height <= 0)
                    return false;
            }
        }
        return true;
    }
}
