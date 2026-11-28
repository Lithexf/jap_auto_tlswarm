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
            Console.WriteLine($"GPU={s.GpuName} | RAM={s.RamUsedGb:F1}/{s.RamTotalGb:F1} GB ({s.RamPct:F0}%) | GPU={s.GpuPct:F0}% | VRAM={s.VramUsedGb:F1}/{s.VramTotalGb:F1} GB ({s.VramPct:F0}%)");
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
