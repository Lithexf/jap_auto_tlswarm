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
                installDir = args[++i].Trim().Trim('"');
            }
            else if (args[i].Equals("--test-layout", StringComparison.OrdinalIgnoreCase))
            {
                testLayout = true;
            }
        }

        installDir ??= AppContext.BaseDirectory.TrimEnd('\\', '/');
        using var form = new SetupWizardForm(installDir);
        if (testLayout)
        {
            return form.RunLayoutSelfTest() ? 0 : 1;
        }

        Application.Run(form);
        return 0;
    }
}
