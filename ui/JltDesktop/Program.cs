namespace JltDesktop;

internal static class Program
{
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
