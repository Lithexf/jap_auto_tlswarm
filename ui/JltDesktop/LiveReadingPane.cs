using System.Drawing;
using System.Drawing.Drawing2D;
using System.Reflection;
using System.Text.Json;

namespace JltDesktop;

internal sealed class ChunkSentenceSnapshot
{
    public string Sid { get; set; } = "";
    public string Jp { get; set; } = "";
    public string T1 { get; set; } = "";
    public string T2 { get; set; } = "";
    public string T3 { get; set; } = "";
    public string Final { get; set; } = "";
    public string Choice { get; set; } = "";
    public List<string> Flags { get; set; } = new();
    public List<string> Glossary { get; set; } = new();
}

internal sealed class ChunkSnapshot
{
    public int ChunkId { get; init; }
    public int ChunkNum { get; set; }
    public int TotalChunks { get; set; }
    public int Chapter { get; set; }
    public string Stage { get; set; } = "";
    public double Tps { get; set; }
    public double ElapsedSec { get; set; }
    public int FlagCount { get; set; }
    public List<ChunkSentenceSnapshot> Sentences { get; } = new();
}

/// <summary>
/// Compact non-interactive-required heatmap strip across finished chunks (click any tile to inspect).
/// </summary>
internal sealed class ChunkHeatmapStrip : Control
{
    private readonly List<ChunkSnapshot> _items = new();
    private readonly List<Rectangle> _rects = new();
    private int _selectedIndex = -1;
    private int _hoverIndex = -1;
    private ToolTip? _tip;

    public event Action<int>? ChunkClicked;

    public ChunkHeatmapStrip()
    {
        SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
        Height = 24;
        BackColor = Color.White;
        Cursor = Cursors.Hand;
    }

    public void AttachToolTip(ToolTip tip) => _tip = tip;

    public void SetData(IReadOnlyList<ChunkSnapshot> items, int selectedIndex)
    {
        _items.Clear();
        _items.AddRange(items);
        _selectedIndex = selectedIndex;
        Invalidate();
    }

    protected override void OnMouseClick(MouseEventArgs e)
    {
        base.OnMouseClick(e);
        for (int i = 0; i < _rects.Count; i++)
        {
            if (_rects[i].Contains(e.Location))
            {
                ChunkClicked?.Invoke(i);
                return;
            }
        }
    }

    protected override void OnMouseMove(MouseEventArgs e)
    {
        base.OnMouseMove(e);
        int hit = -1;
        for (int i = 0; i < _rects.Count; i++)
        {
            if (_rects[i].Contains(e.Location)) { hit = i; break; }
        }
        if (hit != _hoverIndex)
        {
            _hoverIndex = hit;
            if (_tip != null)
            {
                if (hit >= 0 && hit < _items.Count)
                {
                    var c = _items[hit];
                    _tip.SetToolTip(this, $"Ch.{c.Chapter} · Chunk {c.ChunkNum}/{c.TotalChunks} · {c.Stage} · {c.FlagCount} flag(s) · {c.Tps:F1} tok/s");
                }
                else
                {
                    _tip.SetToolTip(this, "Finished chunk heatmap (green = clean, blue = merged/edited, amber = QA flags, gray = draft)");
                }
            }
        }
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        var g = e.Graphics;
        g.Clear(BackColor);
        _rects.Clear();

        var borderRect = new Rectangle(0, 0, Math.Max(1, Width - 1), Math.Max(1, Height - 1));
        using (var bp = new Pen(Color.FromArgb(204, 210, 218)))
            g.DrawRectangle(bp, borderRect);

        if (_items.Count == 0)
        {
            TextRenderer.DrawText(g, "Waiting for completed chunks — heatmap tiles will populate automatically...", Font, borderRect,
                Color.FromArgb(120, 128, 138), TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis);
            return;
        }

        int pad = 3;
        int availW = Math.Max(20, Width - pad * 2);
        int count = _items.Count;
        int gap = count > 45 ? 1 : 2;
        int cellW = Math.Clamp((availW - gap * Math.Max(0, count - 1)) / Math.Max(1, count), 6, 22);
        int cellH = Math.Max(10, Height - pad * 2);

        for (int i = 0; i < count; i++)
        {
            int x = pad + i * (cellW + gap);
            if (x + cellW > Width - pad) break;
            var r = new Rectangle(x, pad, cellW, cellH);
            _rects.Add(r);

            var c = _items[i];
            Color fill;
            if (c.FlagCount > 0)
                fill = Color.FromArgb(236, 174, 52);          // Amber: has QA flags
            else if (c.Stage.Equals("Editor", StringComparison.OrdinalIgnoreCase))
                fill = Color.FromArgb(46, 160, 78);           // Deep green: polished final
            else if (c.Stage.Equals("Judge", StringComparison.OrdinalIgnoreCase))
            {
                bool hasMerge = c.Sentences.Any(s => s.Choice is "MERGE" or "REWRITE");
                fill = hasMerge ? Color.FromArgb(62, 134, 214) : Color.FromArgb(74, 184, 104); // Blue merged / Green agreed
            }
            else
                fill = Color.FromArgb(164, 198, 224);         // Soft blue-gray: T1/T2/T3 draft

            using (var br = new SolidBrush(fill))
                g.FillRectangle(br, r);

            if (i == _selectedIndex)
            {
                using var selPen = new Pen(Color.FromArgb(20, 42, 78), 2f);
                g.DrawRectangle(selPen, r.X, r.Y, Math.Max(1, r.Width - 1), Math.Max(1, r.Height - 1));
            }
        }
    }
}

/// <summary>
/// Throttled, memory-bounded Live Reading Pane: shows chunk heatmap + JP | T1 | T2 | T3 | Judge | Final | Glossary & QA.
/// Bounded to the last 60 finished chunks in memory and repaints at most once every 1.8s to avoid RAM/GDI bottlenecks.
/// </summary>
internal sealed class LiveReadingPane : UserControl
{
    private const int MaxBufferedChunks = 60;

    private readonly List<ChunkSnapshot> _ring = new();
    private readonly Dictionary<int, ChunkSnapshot> _byChunkId = new();
    private readonly System.Windows.Forms.Timer _refreshTimer = new();
    private bool _dirty;
    private int _viewIndex = -1;
    private bool _followLatest = true;

    private readonly ChunkHeatmapStrip _heatmap = new();
    private readonly Button _btnPrev = new();
    private readonly Button _btnNext = new();
    private readonly CheckBox _chkFollow = new();
    private readonly Label _lblInfo = new();
    private readonly DataGridView _grid = new();
    private readonly Font _fontCell = new("Segoe UI", 8.5f);
    private readonly Font _fontHeader = new("Segoe UI", 8.25f, FontStyle.Bold);
    private readonly Font _fontBadge = new("Segoe UI", 8f, FontStyle.Bold);

    public LiveReadingPane()
    {
        BackColor = Color.White;
        Padding = new Padding(0);

        // Top compact navigation + legend bar
        var topBar = new Panel { Dock = DockStyle.Top, Height = 26, BackColor = SystemColors.Control, Padding = new Padding(0, 1, 0, 2) };
        var navFlow = new FlowLayoutPanel
        {
            Dock = DockStyle.Left,
            AutoSize = true,
            WrapContents = false,
            Padding = new Padding(0),
        };

        _btnPrev.Text = "◀ Prev";
        _btnPrev.AutoSize = true;
        _btnPrev.AutoSizeMode = AutoSizeMode.GrowAndShrink;
        _btnPrev.Padding = new Padding(5, 0, 5, 0);
        _btnPrev.Margin = new Padding(0, 0, 3, 0);
        _btnPrev.Click += (_, _) => StepView(-1);

        _btnNext.Text = "Next ▶";
        _btnNext.AutoSize = true;
        _btnNext.AutoSizeMode = AutoSizeMode.GrowAndShrink;
        _btnNext.Padding = new Padding(5, 0, 5, 0);
        _btnNext.Margin = new Padding(0, 0, 6, 0);
        _btnNext.Click += (_, _) => StepView(1);

        _chkFollow.Text = "Follow latest";
        _chkFollow.Checked = true;
        _chkFollow.AutoSize = true;
        _chkFollow.Margin = new Padding(2, 3, 8, 0);
        _chkFollow.CheckedChanged += (_, _) =>
        {
            _followLatest = _chkFollow.Checked;
            if (_followLatest && _ring.Count > 0)
            {
                _viewIndex = _ring.Count - 1;
                RenderCurrentChunk();
            }
        };

        navFlow.Controls.AddRange(new Control[] { _btnPrev, _btnNext, _chkFollow });

        _lblInfo.Text = "No chunks completed yet · buffered cap: 60 chunks (throttled 1.8s refresh)";
        _lblInfo.Dock = DockStyle.Fill;
        _lblInfo.TextAlign = ContentAlignment.MiddleLeft;
        _lblInfo.ForeColor = Color.FromArgb(65, 72, 82);
        _lblInfo.AutoEllipsis = true;
        _lblInfo.Padding = new Padding(4, 0, 4, 0);

        topBar.Controls.Add(_lblInfo);
        topBar.Controls.Add(navFlow);

        // Heatmap strip directly under navigation
        _heatmap.Dock = DockStyle.Top;
        _heatmap.ChunkClicked += idx =>
        {
            if (idx >= 0 && idx < _ring.Count)
            {
                _viewIndex = idx;
                _followLatest = idx == _ring.Count - 1;
                _chkFollow.Checked = _followLatest;
                RenderCurrentChunk();
            }
        };

        // Side-by-side DataGridView (classic crisp white, read-only, double-buffered)
        _grid.Dock = DockStyle.Fill;
        _grid.ReadOnly = true;
        _grid.AllowUserToAddRows = false;
        _grid.AllowUserToDeleteRows = false;
        _grid.AllowUserToResizeRows = false;
        _grid.RowHeadersVisible = false;
        _grid.SelectionMode = DataGridViewSelectionMode.FullRowSelect;
        _grid.MultiSelect = false;
        _grid.BackgroundColor = Color.White;
        _grid.GridColor = Color.FromArgb(222, 226, 232);
        _grid.BorderStyle = BorderStyle.FixedSingle;
        _grid.AutoSizeRowsMode = DataGridViewAutoSizeRowsMode.DisplayedCells;
        _grid.DefaultCellStyle.WrapMode = DataGridViewTriState.True;
        _grid.DefaultCellStyle.Font = _fontCell;
        _grid.DefaultCellStyle.SelectionBackColor = Color.FromArgb(234, 243, 255);
        _grid.DefaultCellStyle.SelectionForeColor = Color.FromArgb(20, 24, 30);
        _grid.ColumnHeadersDefaultCellStyle.BackColor = Color.FromArgb(245, 247, 250);
        _grid.ColumnHeadersDefaultCellStyle.Font = _fontHeader;
        _grid.EnableHeadersVisualStyles = false;
        typeof(Control).GetProperty("DoubleBuffered", BindingFlags.Instance | BindingFlags.NonPublic)?.SetValue(_grid, true);

        _grid.Columns.Add(new DataGridViewTextBoxColumn { Name = "Sid", HeaderText = "ID", Width = 68, FillWeight = 8, SortMode = DataGridViewColumnSortMode.NotSortable });
        _grid.Columns.Add(new DataGridViewTextBoxColumn { Name = "JP", HeaderText = "Japanese", FillWeight = 22, SortMode = DataGridViewColumnSortMode.NotSortable });
        _grid.Columns.Add(new DataGridViewTextBoxColumn { Name = "T1", HeaderText = "T1 (Fidelity)", FillWeight = 16, SortMode = DataGridViewColumnSortMode.NotSortable });
        _grid.Columns.Add(new DataGridViewTextBoxColumn { Name = "T2", HeaderText = "T2 (Literary)", FillWeight = 16, SortMode = DataGridViewColumnSortMode.NotSortable });
        _grid.Columns.Add(new DataGridViewTextBoxColumn { Name = "T3", HeaderText = "T3", FillWeight = 12, SortMode = DataGridViewColumnSortMode.NotSortable });
        _grid.Columns.Add(new DataGridViewTextBoxColumn { Name = "Choice", HeaderText = "Judge", Width = 68, FillWeight = 8, SortMode = DataGridViewColumnSortMode.NotSortable });
        _grid.Columns.Add(new DataGridViewTextBoxColumn { Name = "Final", HeaderText = "Final English", FillWeight = 22, SortMode = DataGridViewColumnSortMode.NotSortable });
        _grid.Columns.Add(new DataGridViewTextBoxColumn { Name = "Meta", HeaderText = "Glossary & QA Flags", FillWeight = 14, SortMode = DataGridViewColumnSortMode.NotSortable });
        _grid.AutoSizeColumnsMode = DataGridViewAutoSizeColumnsMode.Fill;
        _grid.CellFormatting += Grid_CellFormatting;

        Controls.Add(_grid);
        Controls.Add(_heatmap);
        Controls.Add(topBar);

        // Throttled UI refresh timer (1.8 seconds) — coalesces updates so WinForms stays light on CPU/RAM.
        _refreshTimer.Interval = 1800;
        _refreshTimer.Tick += (_, _) =>
        {
            if (!_dirty || IsDisposed) return;
            _dirty = false;
            RenderCurrentChunk();
        };
        _refreshTimer.Start();
    }

    public void AttachToolTip(ToolTip tip) => _heatmap.AttachToolTip(tip);

    public void ClearAll()
    {
        _ring.Clear();
        _byChunkId.Clear();
        _viewIndex = -1;
        _dirty = false;
        _followLatest = true;
        _chkFollow.Checked = true;
        _grid.Rows.Clear();
        _heatmap.SetData(_ring, -1);
        _lblInfo.Text = "No chunks completed yet · buffered cap: 60 chunks (throttled 1.8s refresh)";
        UpdateNavButtons();
    }

    public void IngestChunkResult(JsonElement d)
    {
        int chunkId = d.TryGetProperty("chunk_id", out var cidEl) && cidEl.ValueKind == JsonValueKind.Number ? cidEl.GetInt32() : _ring.Count;
        int chunkNum = d.TryGetProperty("chunk_num", out var cnEl) && cnEl.ValueKind == JsonValueKind.Number ? cnEl.GetInt32() : chunkId + 1;
        int totalChunks = d.TryGetProperty("total_chunks", out var tcEl) && tcEl.ValueKind == JsonValueKind.Number ? tcEl.GetInt32() : 0;
        int chapter = d.TryGetProperty("chapter", out var chEl) && chEl.ValueKind == JsonValueKind.Number ? chEl.GetInt32() : 1;
        string stage = d.TryGetProperty("stage", out var stEl) && stEl.ValueKind == JsonValueKind.String ? stEl.GetString() ?? "" : "";
        double tps = d.TryGetProperty("tps", out var tpsEl) && tpsEl.ValueKind == JsonValueKind.Number ? tpsEl.GetDouble() : 0.0;
        double elapsed = d.TryGetProperty("elapsed_s", out var elEl) && elEl.ValueKind == JsonValueKind.Number ? elEl.GetDouble() : 0.0;
        int flagCnt = d.TryGetProperty("flag_count", out var flEl) && flEl.ValueKind == JsonValueKind.Number ? flEl.GetInt32() : 0;

        if (!_byChunkId.TryGetValue(chunkId, out var snap))
        {
            snap = new ChunkSnapshot { ChunkId = chunkId };
            _byChunkId[chunkId] = snap;
            _ring.Add(snap);
            if (_ring.Count > MaxBufferedChunks)
            {
                var dropped = _ring[0];
                _ring.RemoveAt(0);
                _byChunkId.Remove(dropped.ChunkId);
                if (_viewIndex > 0) _viewIndex--;
            }
        }

        snap.ChunkNum = chunkNum;
        snap.TotalChunks = totalChunks;
        snap.Chapter = chapter;
        snap.Stage = stage;
        snap.Tps = tps;
        snap.ElapsedSec = elapsed;
        snap.FlagCount = flagCnt;

        if (d.TryGetProperty("sentences", out var arr) && arr.ValueKind == JsonValueKind.Array)
        {
            var existingBySid = snap.Sentences.ToDictionary(s => s.Sid, StringComparer.OrdinalIgnoreCase);
            foreach (var el in arr.EnumerateArray())
            {
                string sid = el.TryGetProperty("sid", out var sEl) ? sEl.GetString() ?? "" : "";
                if (!existingBySid.TryGetValue(sid, out var row))
                {
                    row = new ChunkSentenceSnapshot { Sid = sid };
                    snap.Sentences.Add(row);
                    existingBySid[sid] = row;
                }
                if (el.TryGetProperty("jp", out var jpEl) && !string.IsNullOrEmpty(jpEl.GetString())) row.Jp = jpEl.GetString()!;
                if (el.TryGetProperty("t1", out var t1El) && !string.IsNullOrEmpty(t1El.GetString())) row.T1 = t1El.GetString()!;
                if (el.TryGetProperty("t2", out var t2El) && !string.IsNullOrEmpty(t2El.GetString())) row.T2 = t2El.GetString()!;
                if (el.TryGetProperty("t3", out var t3El) && !string.IsNullOrEmpty(t3El.GetString())) row.T3 = t3El.GetString()!;
                if (el.TryGetProperty("final", out var fnEl) && !string.IsNullOrEmpty(fnEl.GetString())) row.Final = fnEl.GetString()!;
                if (el.TryGetProperty("choice", out var ch2El) && !string.IsNullOrEmpty(ch2El.GetString())) row.Choice = ch2El.GetString()!;
                if (el.TryGetProperty("flags", out var flArr) && flArr.ValueKind == JsonValueKind.Array)
                {
                    row.Flags.Clear();
                    foreach (var f in flArr.EnumerateArray())
                    {
                        var fs = f.GetString();
                        if (!string.IsNullOrEmpty(fs)) row.Flags.Add(fs);
                    }
                }
                if (el.TryGetProperty("glossary", out var glArr) && glArr.ValueKind == JsonValueKind.Array)
                {
                    foreach (var g in glArr.EnumerateArray())
                    {
                        var gs = g.GetString();
                        if (!string.IsNullOrEmpty(gs) && !row.Glossary.Contains(gs, StringComparer.OrdinalIgnoreCase))
                            row.Glossary.Add(gs);
                    }
                }
            }
        }

        if (_followLatest || _viewIndex < 0 || _viewIndex >= _ring.Count)
            _viewIndex = _ring.Count - 1;

        _dirty = true;
    }

    private void StepView(int delta)
    {
        if (_ring.Count == 0) return;
        _viewIndex = Math.Clamp(_viewIndex + delta, 0, _ring.Count - 1);
        _followLatest = _viewIndex == _ring.Count - 1;
        _chkFollow.Checked = _followLatest;
        RenderCurrentChunk();
    }

    private void RenderCurrentChunk()
    {
        if (IsDisposed) return;
        _heatmap.SetData(_ring, _viewIndex);
        UpdateNavButtons();

        if (_viewIndex < 0 || _viewIndex >= _ring.Count)
        {
            _grid.Rows.Clear();
            return;
        }

        var c = _ring[_viewIndex];
        string flagTxt = c.FlagCount > 0 ? $"⚠ {c.FlagCount} QA flag(s)" : "✓ clean";
        _lblInfo.Text = $"Ch.{c.Chapter} · Chunk {c.ChunkNum}/{(c.TotalChunks > 0 ? c.TotalChunks : _ring.Count)} · Stage: {c.Stage} · {flagTxt} · {c.Tps:F1} tok/s  (showing {_viewIndex + 1}/{_ring.Count} buffered)";

        _grid.SuspendLayout();
        try
        {
            _grid.Rows.Clear();
            foreach (var s in c.Sentences)
            {
                var metaParts = new List<string>();
                if (s.Glossary.Count > 0)
                    metaParts.Add("Terms: " + string.Join(", ", s.Glossary));
                if (s.Flags.Count > 0)
                    metaParts.Add("QA: " + string.Join("; ", s.Flags));
                int idx = _grid.Rows.Add(
                    s.Sid,
                    s.Jp,
                    s.T1,
                    s.T2,
                    s.T3,
                    string.IsNullOrEmpty(s.Choice) ? c.Stage : s.Choice,
                    string.IsNullOrEmpty(s.Final) ? (string.IsNullOrEmpty(s.T2) ? s.T1 : s.T2) : s.Final,
                    string.Join("\n", metaParts)
                );
                _grid.Rows[idx].Tag = s;
            }
        }
        finally
        {
            _grid.ResumeLayout();
        }
    }

    private void Grid_CellFormatting(object? sender, DataGridViewCellFormattingEventArgs e)
    {
        if (e.RowIndex < 0 || e.RowIndex >= _grid.Rows.Count) return;
        if (_grid.Rows[e.RowIndex].Tag is not ChunkSentenceSnapshot s) return;

        var col = _grid.Columns[e.ColumnIndex].Name;
        if (col == "Choice")
        {
            var val = (e.Value?.ToString() ?? "").ToUpperInvariant();
            e.CellStyle.Alignment = DataGridViewContentAlignment.MiddleCenter;
            e.CellStyle.Font = _fontBadge;
            (e.CellStyle.BackColor, e.CellStyle.ForeColor) = val switch
            {
                "AGREED" => (Color.FromArgb(232, 247, 236), Color.FromArgb(20, 112, 46)),
                "MERGE" => (Color.FromArgb(232, 242, 255), Color.FromArgb(20, 82, 168)),
                "EDIT" => (Color.FromArgb(243, 236, 255), Color.FromArgb(92, 44, 158)),
                "REWRITE" => (Color.FromArgb(255, 244, 224), Color.FromArgb(155, 86, 8)),
                "FALLBACK" => (Color.FromArgb(254, 234, 234), Color.FromArgb(176, 32, 32)),
                _ => (Color.FromArgb(242, 244, 247), Color.FromArgb(55, 62, 72))
            };
        }
        else if (col == "Final" && s.Glossary.Count > 0)
        {
            // Subtle highlight tint when glossary terms are matched in this line
            e.CellStyle.BackColor = Color.FromArgb(244, 252, 247);
        }
        else if (col == "Meta")
        {
            if (s.Flags.Count > 0)
            {
                e.CellStyle.BackColor = Color.FromArgb(255, 246, 224);
                e.CellStyle.ForeColor = Color.FromArgb(148, 82, 6);
            }
            else if (s.Glossary.Count > 0)
            {
                e.CellStyle.BackColor = Color.FromArgb(236, 249, 246);
                e.CellStyle.ForeColor = Color.FromArgb(14, 108, 92);
            }
        }
    }

    private void UpdateNavButtons()
    {
        _btnPrev.Enabled = _viewIndex > 0;
        _btnNext.Enabled = _viewIndex >= 0 && _viewIndex < _ring.Count - 1;
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            _refreshTimer.Dispose();
            _fontCell.Dispose();
            _fontHeader.Dispose();
            _fontBadge.Dispose();
        }
        base.Dispose(disposing);
    }
}
