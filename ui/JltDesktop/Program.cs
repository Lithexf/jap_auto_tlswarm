using System.Drawing.Imaging;
using System.Runtime.InteropServices;

namespace JltDesktop;

internal static class Program
{
    [DllImport("user32.dll")]
    private static extern bool PrintWindow(IntPtr hWnd, IntPtr hdcBlt, uint nFlags);

    [STAThread]
    static void Main(string[] args)
    {
        if (args.Contains("--probe-telemetry"))
        {
            using var mon = new SystemMonitor();
            Thread.Sleep(600);
            var s = mon.Sample();
            Console.WriteLine($"GPU={s.GpuName} | CPU={s.CpuPct:F0}% | RAM={s.RamUsedGb:F1}/{s.RamTotalGb:F1} GB ({s.RamPct:F0}%) | GPU={s.GpuPct:F0}% | VRAM={s.VramUsedGb:F1}/{s.VramTotalGb:F1} GB ({s.VramPct:F0}%)");
            return;
        }
        int ssIdx = Array.FindIndex(args, a => a.Equals("--screenshot", StringComparison.OrdinalIgnoreCase));
        if (ssIdx >= 0)
        {
            string outPath = (ssIdx + 1 < args.Length && !args[ssIdx + 1].StartsWith("--"))
                ? args[ssIdx + 1]
                : Path.Combine(LocateRepoRoot(), "assets", "desktop_ui.png");
            ApplicationConfiguration.Initialize();
            var root = LocateRepoRoot();
            using var form = new MainForm(root, enableFileLogging: false);
            form.ShowInTaskbar = false;
            form.StartPosition = FormStartPosition.Manual;
            form.Location = new Point(0, 0);
            form.Size = new Size(1240, 880);
            form.Show();
            Application.DoEvents();
            Thread.Sleep(400);
            Application.DoEvents();

            int w = Math.Max(1, form.Width);
            int h = Math.Max(1, form.Height);
            using var bmp = new Bitmap(w, h, PixelFormat.Format32bppArgb);
            using (var g = Graphics.FromImage(bmp))
            {
                g.Clear(form.BackColor);
                IntPtr hdc = g.GetHdc();
                bool ok = PrintWindow(form.Handle, hdc, 2); // PW_RENDERFULLCONTENT
                if (!ok) ok = PrintWindow(form.Handle, hdc, 0);
                g.ReleaseHdc(hdc);
            }
            // Trim invisible Win11 shadow border (7px left/right/bottom)
            int pad = 7;
            int cw = Math.Max(100, w - pad * 2);
            int ch = Math.Max(100, h - pad);
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(outPath))!);
            using (var cropped = bmp.Clone(new Rectangle(pad, 0, cw, ch), PixelFormat.Format32bppArgb))
            {
                cropped.Save(outPath, ImageFormat.Png);
            }
            Console.WriteLine($"SCREENSHOT OK {cw}x{ch} -> {outPath}");
            Environment.Exit(0);
            return;
        }
        if (args.Contains("--test-layout"))
        {
            ApplicationConfiguration.Initialize();
            var root = LocateRepoRoot();
            using var form = new MainForm(root, enableFileLogging: false);
            form.ShowInTaskbar = false;
            form.Opacity = 0;
            form.Show();
            var sizes = new[]
            {
                new Size(1280, 860),
                new Size(1040, 720),
                new Size(900, 640),
                new Size(780, 580)
            };
            int failures = 0;
            foreach (var sz in sizes)
            {
                form.Size = sz;
                Application.DoEvents();
                var issues = form.VerifyLayout();
                if (issues.Count == 0)
                {
                    Console.WriteLine($"LAYOUT OK @ {sz.Width}x{sz.Height}");
                }
                else
                {
                    failures += issues.Count;
                    Console.WriteLine($"LAYOUT FAIL @ {sz.Width}x{sz.Height}:");
                    foreach (var iss in issues) Console.WriteLine($"  - {iss}");
                }
            }
            form.Close();
            Environment.Exit(failures == 0 ? 0 : 1);
            return;
        }
        ApplicationConfiguration.Initialize();
        var repoRoot = LocateRepoRoot();
        Application.Run(new MainForm(repoRoot));
    }

    private static string LocateRepoRoot()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        for (int i = 0; i < 8 && dir != null; i++)
        {
            if (File.Exists(Path.Combine(dir.FullName, "translate.py")))
                return dir.FullName;
            dir = dir.Parent;
        }
        var cwd = Environment.CurrentDirectory;
        if (File.Exists(Path.Combine(cwd, "translate.py")))
            return cwd;
        return AppContext.BaseDirectory;
    }
}
