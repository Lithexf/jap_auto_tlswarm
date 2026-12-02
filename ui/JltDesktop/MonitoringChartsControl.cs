using System.Drawing;
using System.Drawing.Drawing2D;

namespace JltDesktop;

internal sealed class ModelWaveEntry
{
    public required string Role { get; init; }
    public required string ModelTag { get; init; }
    public DateTime StartUtc { get; init; }
    public DateTime? EndUtc { get; set; }
    public double LoadSec { get; init; }
    public double VramGb { get; init; }
    public bool Reused { get; init; }
}

/// <summary>
/// Classic white telemetry control: Model Wave Timeline (with load times) + tok/s Sparkline + VRAM Graph.
/// Uses bounded 120-point ring buffers for negligible memory footprint.
/// </summary>
internal sealed class MonitoringChartsControl : Control
{
    private const int MaxSamples = 120;

    private readonly List<ModelWaveEntry> _waves = new();
    private readonly List<double> _tpsHistory = new();
    private readonly List<double> _vramGbHistory = new();
    private double _vramTotalGb = 12.0;

    private readonly Font _fontTitle = new("Segoe UI", 8.25f, FontStyle.Bold);
    private readonly Font _fontSmall = new("Segoe UI", 7.5f);
    private readonly Font _fontMono = new("Consolas", 8f, FontStyle.Bold);

    public MonitoringChartsControl()
    {
        SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
        BackColor = Color.White;
        MinimumSize = new Size(200, 90);
    }

    public void ResetRun()
    {
        _waves.Clear();
        _tpsHistory.Clear();
        Invalidate();
    }

    public void RecordModelLoad(string role, string tag, double loadSec, double vramGb, bool reused)
    {
        var now = DateTime.UtcNow;
        if (_waves.Count > 0 && !_waves[^1].EndUtc.HasValue)
            _waves[^1].EndUtc = now;

        _waves.Add(new ModelWaveEntry
        {
            Role = NormalizeRole(role),
            ModelTag = tag,
            StartUtc = now,
            LoadSec = loadSec,
            VramGb = vramGb,
            Reused = reused,
        });
        if (_waves.Count > 24) _waves.RemoveAt(0);
        Invalidate();
    }

    public void RecordModelUnload()
    {
        if (_waves.Count > 0 && !_waves[^1].EndUtc.HasValue)
        {
            _waves[^1].EndUtc = DateTime.UtcNow;
            Invalidate();
        }
    }

    public void RecordTps(double tps)
    {
        if (tps <= 0) return;
        _tpsHistory.Add(tps);
        if (_tpsHistory.Count > MaxSamples) _tpsHistory.RemoveAt(0);
        Invalidate();
    }

    public void RecordVram(double usedGb, double totalGb)
    {
        if (totalGb > 0) _vramTotalGb = totalGb;
        _vramGbHistory.Add(Math.Max(0, usedGb));
        if (_vramGbHistory.Count > MaxSamples) _vramGbHistory.RemoveAt(0);
        Invalidate();
    }

    public string BuildDiagnosticsSummary()
    {
        var lines = new List<string>();
        if (_waves.Count > 0)
        {
            lines.Add("Model Waves:");
            foreach (var w in _waves)
            {
                var dur = ((w.EndUtc ?? DateTime.UtcNow) - w.StartUtc).TotalSeconds;
                string loadStr = w.Reused ? "reused (0.0s)" : $"load {w.LoadSec:F1}s";
                lines.Add($"  - {w.Role}: {w.ModelTag} ({loadStr}, ran {dur:F0}s, VRAM {w.VramGb:F1} GiB)");
            }
        }
        if (_tpsHistory.Count > 0)
            lines.Add($"Speed (tok/s): last={_tpsHistory[^1]:F1}, avg={_tpsHistory.Average():F1}, peak={_tpsHistory.Max():F1}");
        if (_vramGbHistory.Count > 0)
            lines.Add($"VRAM (GB): last={_vramGbHistory[^1]:F1}/{_vramTotalGb:F1}, peak={_vramGbHistory.Max():F1}");
        return string.Join(Environment.NewLine, lines);
    }

    private static string NormalizeRole(string role)
    {
        var r = (role ?? "").ToLowerInvariant();
        if (r.Contains("glossary")) return "Glossary";
        if (r.Contains("fidelity") || r.Contains("t1")) return "T1 Fidelity";
        if (r.Contains("literary") || r.Contains("t2")) return "T2 Literary";
        if (r.Contains("balanced") || r.Contains("t3")) return "T3 Balanced";
        if (r.Contains("judge")) return "Judge";
        if (r.Contains("edit")) return "Editor";
        return string.IsNullOrWhiteSpace(role) ? "Model" : role;
    }

    private static Color RoleColor(string role) => role switch
    {
        "Glossary" => Color.FromArgb(24, 146, 150),
        "T1 Fidelity" => Color.FromArgb(36, 118, 204),
        "T2 Literary" => Color.FromArgb(116, 76, 186),
        "T3 Balanced" => Color.FromArgb(52, 136, 168),
        "Judge" => Color.FromArgb(174, 52, 128),
        "Editor" => Color.FromArgb(42, 154, 78),
        _ => Color.FromArgb(95, 110, 128),
    };

    protected override void OnPaint(PaintEventArgs e)
    {
        var g = e.Graphics;
        g.SmoothingMode = SmoothingMode.AntiAlias;
        g.Clear(Color.White);

        int pad = 6;
        int w = Math.Max(40, Width - pad * 2);
        int h = Math.Max(40, Height - pad * 2);

        int topH = Math.Clamp((int)(h * 0.42), 42, 76);
        var waveRect = new Rectangle(pad, pad, w, topH);

        int botY = waveRect.Bottom + 6;
        int botH = Math.Max(36, Height - botY - pad);
        int halfW = Math.Max(40, (w - 8) / 2);
        var tpsRect = new Rectangle(pad, botY, halfW, botH);
        var vramRect = new Rectangle(tpsRect.Right + 8, botY, Math.Max(40, w - halfW - 8), botH);

        DrawWaveTimeline(g, waveRect);
        DrawSparkline(g, tpsRect, "Tokens / sec", _tpsHistory, 0, Math.Max(20.0, _tpsHistory.Count > 0 ? _tpsHistory.Max() * 1.15 : 60.0),
            Color.FromArgb(30, 115, 210), Color.FromArgb(40, 30, 115, 210),
            _tpsHistory.Count > 0 ? $"Now {_tpsHistory[^1]:F1} · Avg {_tpsHistory.Average():F1} · Peak {_tpsHistory.Max():F1} t/s" : "Waiting for tokens/s...");
        DrawSparkline(g, vramRect, "VRAM Usage (GB)", _vramGbHistory, 0, Math.Max(4.0, _vramTotalGb),
            Color.FromArgb(110, 78, 185), Color.FromArgb(38, 110, 78, 185),
            _vramGbHistory.Count > 0 ? $"{_vramGbHistory[^1]:F1} / {_vramTotalGb:F1} GB · Peak {_vramGbHistory.Max():F1} GB" : "Sampling VRAM...");
    }

    private void DrawWaveTimeline(Graphics g, Rectangle rect)
    {
        DrawCardFrame(g, rect, "Model Wave Timeline (model · load time · active span)");
        var plot = new Rectangle(rect.X + 8, rect.Y + 20, Math.Max(20, rect.Width - 16), Math.Max(16, rect.Height - 26));
        if (_waves.Count == 0)
        {
            TextRenderer.DrawText(g, "No model waves recorded yet — timeline populates as each stage loads a model.", _fontSmall, plot,
                Color.FromArgb(125, 132, 142), TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis);
            return;
        }

        var now = DateTime.UtcNow;
        var minT = _waves[0].StartUtc;
        var maxT = _waves.Max(w => w.EndUtc ?? now);
        double totalSec = Math.Max(1.0, (maxT - minT).TotalSeconds);

        int n = _waves.Count;
        int gap = 3;
        int curX = plot.X;
        for (int i = 0; i < n; i++)
        {
            var w = _waves[i];
            double dur = Math.Max(0.5, ((w.EndUtc ?? now) - w.StartUtc).TotalSeconds);
            int segW = (int)Math.Round((dur / totalSec) * Math.Max(20, plot.Width - gap * Math.Max(0, n - 1)));
            segW = Math.Max(48, segW);
            if (i == n - 1) segW = Math.Max(24, plot.Right - curX);
            if (curX >= plot.Right) break;
            if (curX + segW > plot.Right) segW = plot.Right - curX;

            var bar = new Rectangle(curX, plot.Y + 2, segW, Math.Max(16, plot.Height - 4));
            var c = RoleColor(w.Role);
            using (var br = new SolidBrush(Color.FromArgb(228, c)))
                g.FillRectangle(br, bar);
            using (var pen = new Pen(c))
                g.DrawRectangle(pen, bar);

            string shortModel = w.ModelTag.Contains('/') ? w.ModelTag.Split('/')[^1] : w.ModelTag;
            if (shortModel.Length > 20) shortModel = shortModel[..19] + "…";
            string loadNote = w.Reused ? "0s" : $"+{w.LoadSec:F1}s";
            string txt = $"{w.Role} ({loadNote}) · {shortModel}";
            TextRenderer.DrawText(g, txt, _fontSmall, bar, Color.White,
                TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.SingleLine | TextFormatFlags.EndEllipsis);

            curX += segW + gap;
        }
    }

    private void DrawSparkline(Graphics g, Rectangle rect, string title, List<double> values, double minV, double maxV, Color lineColor, Color fillColor, string summary)
    {
        DrawCardFrame(g, rect, title, summary);
        var plot = new Rectangle(rect.X + 8, rect.Y + 20, Math.Max(20, rect.Width - 16), Math.Max(14, rect.Height - 26));

        // Subtle horizontal mid-line grid
        using (var gridPen = new Pen(Color.FromArgb(236, 239, 244)))
        {
            int midY = plot.Y + plot.Height / 2;
            g.DrawLine(gridPen, plot.Left, midY, plot.Right, midY);
        }

        if (values.Count < 2)
        {
            TextRenderer.DrawText(g, summary, _fontSmall, plot, Color.FromArgb(125, 132, 142),
                TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis);
            return;
        }

        double span = Math.Max(0.001, maxV - minV);
        var pts = new PointF[values.Count];
        for (int i = 0; i < values.Count; i++)
        {
            float x = plot.Left + (float)i / (values.Count - 1) * plot.Width;
            float norm = (float)Math.Clamp((values[i] - minV) / span, 0.0, 1.0);
            float y = plot.Bottom - norm * (plot.Height - 2) - 1;
            pts[i] = new PointF(x, y);
        }

        using (var gp = new GraphicsPath())
        {
            gp.AddLines(pts);
            gp.AddLine(pts[^1].X, plot.Bottom, pts[0].X, plot.Bottom);
            gp.CloseFigure();
            using var fillBr = new SolidBrush(fillColor);
            g.FillPath(fillBr, gp);
        }

        using (var pen = new Pen(lineColor, 1.8f))
            g.DrawLines(pen, pts);
    }

    private void DrawCardFrame(Graphics g, Rectangle rect, string title, string? rightSummary = null)
    {
        g.SmoothingMode = SmoothingMode.None;
        using (var bg = new SolidBrush(Color.FromArgb(250, 251, 253)))
            g.FillRectangle(bg, rect);
        using (var border = new Pen(Color.FromArgb(204, 210, 218)))
            g.DrawRectangle(border, rect.X, rect.Y, rect.Width - 1, rect.Height - 1);
        g.SmoothingMode = SmoothingMode.AntiAlias;

        var titleRect = new Rectangle(rect.X + 8, rect.Y + 3, rect.Width - 16, 16);
        TextRenderer.DrawText(g, title, _fontTitle, titleRect, Color.FromArgb(35, 42, 52),
            TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.SingleLine);
        if (!string.IsNullOrEmpty(rightSummary))
        {
            TextRenderer.DrawText(g, rightSummary, _fontSmall, titleRect, Color.FromArgb(88, 96, 108),
                TextFormatFlags.Right | TextFormatFlags.VerticalCenter | TextFormatFlags.SingleLine | TextFormatFlags.EndEllipsis);
        }
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            _fontTitle.Dispose();
            _fontSmall.Dispose();
            _fontMono.Dispose();
        }
        base.Dispose(disposing);
    }
}
