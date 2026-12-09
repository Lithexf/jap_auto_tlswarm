namespace EnKamiSetupWizard;

internal static class Program
{
    [STAThread]
    private static int Main(string[] args)
    {
        ApplicationConfiguration.Initialize();

        string? installDir = null;
        bool testLayout = false;
        for (int i = 0; i < args.Length; i++)
        {
            if (args[i].Equals("--install-dir", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
            {
                var raw = args[++i].Trim().Trim('"');
                if (!string.IsNullOrWhiteSpace(raw))
                {
                    try
                    {
                        var norm = Path.GetFullPath(raw);
                        installDir = norm.Length > 3 ? norm.TrimEnd('\\', '/') : norm;
                    }
                    catch
                    {
                        installDir = raw;
                    }
                }
            }
            else if (args[i].Equals("--test-layout", StringComparison.OrdinalIgnoreCase))
            {
                testLayout = true;
            }
        }

        if (string.IsNullOrWhiteSpace(installDir))
        {
            var baseDir = Path.GetFullPath(AppContext.BaseDirectory);
            installDir = baseDir.Length > 3 ? baseDir.TrimEnd('\\', '/') : baseDir;
        }
        using var form = new SetupWizardForm(installDir);
        if (testLayout)
        {
            return form.RunLayoutSelfTest() ? 0 : 1;
        }

        Application.Run(form);
        return 0;
    }
}
