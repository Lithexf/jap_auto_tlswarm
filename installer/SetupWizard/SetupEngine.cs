using System.Diagnostics;
using System.Net.Http;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace EnKamiSetupWizard;

public sealed record ModelRequirement(
    string Alias,
    string Tag,
    string Role,
    double ApproxSizeGb,
    bool IsInstalled
);

public sealed record EnvironmentStatus(
    bool PythonFound,
    string PythonPath,
    string PythonVersion,
    bool VenvReady,
    bool OllamaInstalled,
    bool OllamaRunning,
    string OllamaPath,
    string OllamaVersion,
    HashSet<string> InstalledModels
);

/// <summary>
/// Environment detection and installation engine for Python, .venv libraries, Ollama, and required GGUF/Ollama models.
/// </summary>
public sealed class SetupEngine
{
    private static readonly HttpClient Http = new() { Timeout = TimeSpan.FromSeconds(5) };
    private static readonly HttpClient DownloadHttp = new() { Timeout = TimeSpan.FromMinutes(30) };

    public string OllamaHost { get; set; } = "http://localhost:11434";

    public static string ResolveOllamaHost(string installDir)
    {
        var envHost = Environment.GetEnvironmentVariable("OLLAMA_HOST")?.Trim();
        if (!string.IsNullOrWhiteSpace(envHost))
            return NormalizeOllamaHost(envHost);

        try
        {
            var cfgPath = Path.Combine(installDir, "config.yaml");
            if (File.Exists(cfgPath))
            {
                bool inOllama = false;
                foreach (var raw in File.ReadLines(cfgPath, Encoding.UTF8))
                {
                    var trimmed = raw.Trim();
                    if (string.IsNullOrEmpty(trimmed) || trimmed.StartsWith('#'))
                        continue;
                    if (!char.IsWhiteSpace(raw[0]))
                    {
                        inOllama = trimmed.StartsWith("ollama:", StringComparison.Ordinal);
                        continue;
                    }
                    if (inOllama && trimmed.StartsWith("host:", StringComparison.Ordinal))
                    {
                        var val = trimmed["host:".Length..].Trim();
                        var hashIdx = val.IndexOf(" #", StringComparison.Ordinal);
                        if (hashIdx >= 0) val = val[..hashIdx].Trim();
                        val = val.Trim('"', '\'');
                        if (!string.IsNullOrWhiteSpace(val))
                            return NormalizeOllamaHost(val);
                    }
                }
            }
        }
        catch { }

        return "http://localhost:11434";
    }

    private static string NormalizeOllamaHost(string raw)
    {
        var s = raw.Trim().TrimEnd('/');
        if (!s.Contains("://", StringComparison.Ordinal))
            s = "http://" + s;
        return s;
    }

    private static readonly Dictionary<string, (string Role, double SizeGb)> KnownModelInfo = new(StringComparer.OrdinalIgnoreCase)
    {
        ["translategemma12b"] = ("T1 Fidelity Translator (TranslateGemma 12B)", 8.1),
        ["shisa8b"] = ("T2 Literary Translator (Shisa Qwen3 8B)", 6.7),
        ["qwen35_9b"] = ("Glossary Miner & T3 Tiebreaker (Qwen 3.5 9B)", 6.6),
        ["judge14b"] = ("Judge & Synthesizer (Shisa Phi-4 14B)", 9.1),
        ["gemma4_12b"] = ("Editorial Polish (Gemma 4 12B)", 8.0),
    };

    private static readonly List<(string Alias, string Tag, string Role, double SizeGb)> DefaultModels =
    [
        ("translategemma12b", "translategemma:12b", "T1 Fidelity Translator (TranslateGemma 12B)", 8.1),
        ("shisa8b", "hf.co/mradermacher/shisa-v2.1-qwen3-8b-GGUF:Q6_K", "T2 Literary Translator (Shisa Qwen3 8B)", 6.7),
        ("qwen35_9b", "qwen3.5:9b", "Glossary Miner & T3 Tiebreaker (Qwen 3.5 9B)", 6.6),
        ("judge14b", "hf.co/mradermacher/shisa-v2.1-unphi4-14b-GGUF:Q4_K_M", "Judge & Synthesizer (Shisa Phi-4 14B)", 9.1),
        ("gemma4_12b", "gemma4:12b", "Editorial Polish (Gemma 4 12B)", 8.0),
    ];

    public List<ModelRequirement> LoadRequiredModels(string installDir, HashSet<string> installedModels)
    {
        var parsed = new List<(string Alias, string Tag, string Role, double SizeGb)>();
        var cfgPath = Path.Combine(installDir, "config.yaml");
        if (File.Exists(cfgPath))
        {
            try
            {
                bool inModels = false;
                string? currentAlias = null;
                foreach (var rawLine in File.ReadAllLines(cfgPath, Encoding.UTF8))
                {
                    var line = rawLine.Split('#')[0];
                    if (string.IsNullOrWhiteSpace(line)) continue;
                    if (!char.IsWhiteSpace(line[0]))
                    {
                        inModels = line.Trim().StartsWith("models:", StringComparison.Ordinal);
                        currentAlias = null;
                        continue;
                    }
                    if (!inModels) continue;

                    var mAlias = Regex.Match(line, @"^  ([A-Za-z0-9_\-]+):\s*$");
                    if (mAlias.Success)
                    {
                        currentAlias = mAlias.Groups[1].Value;
                        continue;
                    }

                    if (currentAlias is not null)
                    {
                        var mTag = Regex.Match(line, @"^\s+tag:\s*[""']?([^""'\s]+)[""']?");
                        if (mTag.Success)
                        {
                            var tag = mTag.Groups[1].Value.Trim();
                            var info = KnownModelInfo.TryGetValue(currentAlias, out var ki)
                                ? ki
                                : (Role: $"Configured Model ({currentAlias})", SizeGb: 7.5);
                            parsed.Add((currentAlias, tag, info.Role, info.SizeGb));
                        }
                    }
                }
            }
            catch
            {
                // Fall back to default model list if config.yaml cannot be read.
            }
        }

        if (parsed.Count == 0)
            parsed = DefaultModels;

        return parsed
            .Select(m => new ModelRequirement(m.Alias, m.Tag, m.Role, m.SizeGb, IsModelPresent(m.Tag, installedModels)))
            .ToList();
    }

    public static bool IsModelPresent(string requiredTag, HashSet<string> installed)
    {
        var req = requiredTag.Trim();
        if (installed.Contains(req)) return true;
        if (!req.Contains(':') && installed.Contains(req + ":latest")) return true;
        foreach (var item in installed)
        {
            if (item.Equals(req, StringComparison.OrdinalIgnoreCase)) return true;
            if (item.Equals(req + ":latest", StringComparison.OrdinalIgnoreCase)) return true;
        }
        return false;
    }

    public async Task<EnvironmentStatus> DetectEnvironmentAsync(string installDir, CancellationToken ct = default)
    {
        OllamaHost = ResolveOllamaHost(installDir);
        var (pyFound, pyPath, pyVer) = await DetectPythonAsync(ct);
        var venvPy = Path.Combine(installDir, ".venv", "Scripts", "python.exe");
        bool venvReady = File.Exists(venvPy);

        var ollamaPath = FindOllamaExe();
        bool ollamaInstalled = !string.IsNullOrEmpty(ollamaPath);
        bool ollamaRunning = false;
        string ollamaVer = "";
        var models = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        try
        {
            using var resp = await Http.GetAsync($"{OllamaHost.TrimEnd('/')}/api/version", ct);
            if (resp.IsSuccessStatusCode)
            {
                var json = await resp.Content.ReadAsStringAsync(ct);
                using var doc = JsonDocument.Parse(json);
                ollamaVer = doc.RootElement.TryGetProperty("version", out var v) ? (v.GetString() ?? "") : "";
                ollamaRunning = true;
                ollamaInstalled = true;
            }
        }
        catch { }

        if (ollamaRunning)
        {
            try
            {
                using var resp = await Http.GetAsync($"{OllamaHost.TrimEnd('/')}/api/tags", ct);
                if (resp.IsSuccessStatusCode)
                {
                    var json = await resp.Content.ReadAsStringAsync(ct);
                    using var doc = JsonDocument.Parse(json);
                    if (doc.RootElement.TryGetProperty("models", out var arr) && arr.ValueKind == JsonValueKind.Array)
                    {
                        foreach (var el in arr.EnumerateArray())
                        {
                            if (el.TryGetProperty("name", out var n) && n.GetString() is { Length: > 0 } name)
                                models.Add(name.Trim());
                            if (el.TryGetProperty("model", out var m) && m.GetString() is { Length: > 0 } mname)
                                models.Add(mname.Trim());
                        }
                    }
                }
            }
            catch { }
        }
        else if (ollamaInstalled)
        {
            // Try `ollama list` CLI if daemon isn't running yet
            var (code, stdout) = await RunCaptureAsync(ollamaPath, "list", ct);
            if (code == 0)
            {
                foreach (var line in stdout.Split('\n', StringSplitOptions.RemoveEmptyEntries).Skip(1))
                {
                    var parts = line.Trim().Split(' ', StringSplitOptions.RemoveEmptyEntries);
                    if (parts.Length > 0) models.Add(parts[0].Trim());
                }
            }
        }

        return new EnvironmentStatus(
            pyFound,
            pyPath,
            pyVer,
            venvReady,
            ollamaInstalled,
            ollamaRunning,
            ollamaPath,
            ollamaVer,
            models
        );
    }

    public static string FindOllamaExe()
    {
        var candidates = new List<string>
        {
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Programs", "Ollama", "ollama.exe"),
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), "Ollama", "ollama.exe"),
        };
        foreach (var c in candidates)
        {
            if (File.Exists(c)) return c;
        }
        var fromPath = FindOnPath("ollama.exe");
        return fromPath ?? "";
    }

    private static string? FindOnPath(string exeName)
    {
        var pathParts = new List<string>();
        foreach (var scope in new[] { EnvironmentVariableTarget.Process, EnvironmentVariableTarget.User, EnvironmentVariableTarget.Machine })
        {
            try
            {
                var p = Environment.GetEnvironmentVariable("PATH", scope);
                if (!string.IsNullOrEmpty(p))
                    pathParts.AddRange(p.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries));
            }
            catch { }
        }
        foreach (var dir in pathParts.Distinct(StringComparer.OrdinalIgnoreCase))
        {
            try
            {
                var full = Path.Combine(dir.Trim(), exeName);
                if (File.Exists(full) && !full.Contains("WindowsApps", StringComparison.OrdinalIgnoreCase))
                    return full;
            }
            catch { }
        }
        return null;
    }

    public static async Task<(bool Found, string Path, string Version)> DetectPythonAsync(CancellationToken ct = default)
    {
        var localApp = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        var progFiles = Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles);
        var candidates = new List<string>
        {
            Path.Combine(localApp, "Programs", "Python", "Python314", "python.exe"),
            Path.Combine(localApp, "Programs", "Python", "Python313", "python.exe"),
            Path.Combine(localApp, "Programs", "Python", "Python312", "python.exe"),
            Path.Combine(localApp, "Programs", "Python", "Python311", "python.exe"),
            Path.Combine(progFiles, "Python314", "python.exe"),
            Path.Combine(progFiles, "Python313", "python.exe"),
            Path.Combine(progFiles, "Python312", "python.exe"),
            Path.Combine(progFiles, "Python311", "python.exe"),
        };

        var fromPath = FindOnPath("python.exe");
        if (!string.IsNullOrEmpty(fromPath)) candidates.Add(fromPath);

        foreach (var py in candidates.Distinct(StringComparer.OrdinalIgnoreCase))
        {
            if (!File.Exists(py)) continue;
            var (code, outStr) = await RunCaptureAsync(py, "--version", ct);
            if (code == 0 && outStr.Contains("Python 3.", StringComparison.OrdinalIgnoreCase))
            {
                var m = Regex.Match(outStr, @"Python\s+3\.(\d+)(?:\.(\d+))?");
                if (m.Success && int.TryParse(m.Groups[1].Value, out int minor) && minor >= 11)
                    return (true, py, outStr.Trim());
            }
        }

        // Also try `py -3` launcher
        var pyLauncher = FindOnPath("py.exe");
        if (!string.IsNullOrEmpty(pyLauncher))
        {
            var (code, outStr) = await RunCaptureAsync(pyLauncher, "-3 -c \"import sys; print(sys.executable); print(sys.version.split()[0])\"", ct);
            if (code == 0)
            {
                var lines = outStr.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
                if (lines.Length >= 2 && File.Exists(lines[0]))
                {
                    var m = Regex.Match(lines[1], @"^3\.(\d+)");
                    if (m.Success && int.TryParse(m.Groups[1].Value, out int minor) && minor >= 11)
                        return (true, lines[0], $"Python {lines[1]}");
                }
            }
        }

        return (false, "", "");
    }

    public async Task<string> EnsurePythonInstalledAsync(Action<string> log, CancellationToken ct)
    {
        var (found, pyPath, pyVer) = await DetectPythonAsync(ct);
        if (found)
        {
            log($"Found {pyVer} at {pyPath}");
            return pyPath;
        }

        log("Python 3.11+ not found. Installing Python 3.13...");
        var winget = FindOnPath("winget.exe") ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Microsoft", "WindowsApps", "winget.exe");
        if (File.Exists(winget))
        {
            log("Running winget install Python.Python.3.13 (this may take 1-2 minutes)...");
            int rc = await RunStreamingAsync(
                winget,
                "install -e --id Python.Python.3.13 --scope user --silent --accept-package-agreements --accept-source-agreements",
                workingDir: null,
                log,
                ct);
            log($"winget exited with code {rc}.");
        }

        (found, pyPath, pyVer) = await DetectPythonAsync(ct);
        if (found)
        {
            log($"Python ready: {pyVer} ({pyPath})");
            return pyPath;
        }

        // Direct fallback from python.org
        var tmpInstaller = Path.Combine(Path.GetTempPath(), "python-3.13.3-amd64.exe");
        log("Downloading official Python 3.13 installer from python.org...");
        await DownloadFileAsync("https://www.python.org/ftp/python/3.13.3/python-3.13.3-amd64.exe", tmpInstaller, log, ct);
        log("Running silent Python 3.13 installation...");
        int pRc = await RunStreamingAsync(tmpInstaller, "/quiet InstallAllUsers=0 PrependPath=1 Include_pip=1 Include_test=0", null, log, ct);
        if (pRc != 0)
            throw new InvalidOperationException($"Python installer exited with code {pRc}. Please install Python 3.13 manually from python.org.");

        (found, pyPath, pyVer) = await DetectPythonAsync(ct);
        if (!found)
            throw new InvalidOperationException("Python installation finished, but python.exe could not be located. Please restart the setup wizard.");
        log($"Python installed successfully: {pyVer}");
        return pyPath;
    }

    public async Task SetupVenvAndPackagesAsync(string installDir, string basePython, Action<string> log, CancellationToken ct)
    {
        Directory.CreateDirectory(installDir);
        foreach (var sub in new[] { "books", "work", "output", "logs" })
            Directory.CreateDirectory(Path.Combine(installDir, sub));

        var venvDir = Path.Combine(installDir, ".venv");
        var venvPy = Path.Combine(venvDir, "Scripts", "python.exe");
        if (!File.Exists(venvPy))
        {
            log($"Creating Python virtual environment at {venvDir}...");
            int rc = await RunStreamingArgsAsync(basePython, ["-m", "venv", venvDir], installDir, log, ct);
            if (rc != 0 || !File.Exists(venvPy))
                throw new InvalidOperationException($"Failed to create virtual environment (exit code {rc}).");
        }
        else
        {
            log("Existing .venv detected — verifying/updating packages...");
        }

        var reqPath = Path.Combine(installDir, "requirements.txt");
        if (!File.Exists(reqPath))
            throw new FileNotFoundException("requirements.txt not found in install directory.", reqPath);

        var wheelDir = Path.Combine(installDir, "packages", "wheels");
        string[] pipArgList = Directory.Exists(wheelDir) && Directory.GetFiles(wheelDir, "*.whl").Length > 0
            ? ["-m", "pip", "install", "--find-links", wheelDir, "-r", reqPath]
            : ["-m", "pip", "install", "--upgrade", "-r", reqPath];

        log("Installing required Python libraries (PyMuPDF, python-docx, EbookLib, SudachiPy, etc.)...");
        int pipRc = await RunStreamingArgsAsync(venvPy, pipArgList, installDir, log, ct);
        if (pipRc != 0)
            throw new InvalidOperationException($"pip install failed (exit code {pipRc}). Check internet connection and retry.");

        log("Registering local src/jlt package in .venv...");
        var srcDir = Path.Combine(installDir, "src");
        int pthRc = await RunStreamingArgsAsync(
            venvPy,
            [
                "-c",
                "import pathlib, site, sys; p = pathlib.Path(site.getsitepackages()[-1]) / 'jlt_src.pth'; p.write_text(sys.argv[1] + '\\n', encoding='utf-8'); print('Registered:', p)",
                srcDir,
            ],
            installDir,
            log,
            ct);
        if (pthRc != 0)
            throw new InvalidOperationException($"Failed to register jlt_src.pth (exit code {pthRc}).");
    }

    public async Task<string> EnsureOllamaInstalledAndRunningAsync(bool installIfMissing, Action<string> log, CancellationToken ct)
    {
        var ollamaExe = FindOllamaExe();
        if (string.IsNullOrEmpty(ollamaExe) && installIfMissing)
        {
            log("Downloading official Ollama installer from ollama.com...");
            var tmpSetup = Path.Combine(Path.GetTempPath(), "OllamaSetup.exe");
            try
            {
                await DownloadFileAsync("https://ollama.com/download/OllamaSetup.exe", tmpSetup, log, ct);
                log("Running Ollama installer (silent mode)...");
                int rc = await RunStreamingAsync(tmpSetup, "/VERYSILENT /NORESTART", null, log, ct);
                log($"OllamaSetup.exe exited with code {rc}.");
            }
            catch (Exception ex)
            {
                log($"Direct download failed ({ex.Message}); trying winget install Ollama.Ollama...");
                var winget = FindOnPath("winget.exe") ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Microsoft", "WindowsApps", "winget.exe");
                if (File.Exists(winget))
                {
                    await RunStreamingAsync(
                        winget,
                        "install -e --id Ollama.Ollama --silent --accept-package-agreements --accept-source-agreements",
                        null,
                        log,
                        ct);
                }
            }
            ollamaExe = FindOllamaExe();
        }

        if (string.IsNullOrEmpty(ollamaExe))
            throw new InvalidOperationException("Ollama was not found after installation. Please install Ollama from https://ollama.com/download and re-run Setup.");

        // Ensure Ollama server is responding on http://localhost:11434
        if (!await IsOllamaApiUpAsync(ct))
        {
            log("Starting Ollama background service...");
            try
            {
                var psi = new ProcessStartInfo
                {
                    FileName = ollamaExe,
                    Arguments = "serve",
                    UseShellExecute = false,
                    CreateNoWindow = true,
                };
                Process.Start(psi);
            }
            catch (Exception ex)
            {
                log($"Could not start `ollama serve`: {ex.Message}");
            }

            for (int i = 0; i < 20; i++)
            {
                ct.ThrowIfCancellationRequested();
                await Task.Delay(750, ct);
                if (await IsOllamaApiUpAsync(ct)) break;
            }
        }

        if (!await IsOllamaApiUpAsync(ct))
            log($"Warning: Ollama API did not respond yet on {OllamaHost} — attempting CLI model pulls directly.");
        else
            log("Ollama service is online and ready.");

        return ollamaExe;
    }

    public async Task PullModelAsync(string ollamaExe, string modelTag, Action<string> log, Action<int>? onPercent, CancellationToken ct)
    {
        log($"Pulling model: {modelTag}");
        var pctRegex = new Regex(@"(\d{1,3})%", RegexOptions.Compiled);
        int lastPct = -1;
        int rc = await RunStreamingArgsAsync(
            ollamaExe,
            ["pull", modelTag.Trim()],
            null,
            line =>
            {
                var clean = StripAnsi(line).Trim();
                if (string.IsNullOrEmpty(clean)) return;
                var m = pctRegex.Match(clean);
                if (m.Success && int.TryParse(m.Groups[1].Value, out int pct))
                {
                    if (pct != lastPct && (pct % 5 == 0 || pct == 100))
                    {
                        lastPct = pct;
                        onPercent?.Invoke(Math.Clamp(pct, 0, 100));
                        log($"  [{modelTag}] {clean}");
                    }
                }
                else
                {
                    log($"  {clean}");
                }
            },
            ct);

        if (rc != 0)
            throw new InvalidOperationException($"Failed to pull model '{modelTag}' (exit code {rc}).");
        onPercent?.Invoke(100);
        log($"Model ready: {modelTag}");
    }

    private async Task<bool> IsOllamaApiUpAsync(CancellationToken ct)
    {
        try
        {
            using var resp = await Http.GetAsync($"{OllamaHost.TrimEnd('/')}/api/version", ct);
            return resp.IsSuccessStatusCode;
        }
        catch
        {
            return false;
        }
    }

    private static async Task DownloadFileAsync(string url, string destPath, Action<string> log, CancellationToken ct)
    {
        using var resp = await DownloadHttp.GetAsync(url, HttpCompletionOption.ResponseHeadersRead, ct);
        resp.EnsureSuccessStatusCode();
        var total = resp.Content.Headers.ContentLength ?? -1L;
        await using var src = await resp.Content.ReadAsStreamAsync(ct);
        await using var dst = File.Create(destPath);
        var buf = new byte[81920];
        long readTotal = 0;
        int lastReport = -1;
        int n;
        while ((n = await src.ReadAsync(buf, ct)) > 0)
        {
            await dst.WriteAsync(buf.AsMemory(0, n), ct);
            readTotal += n;
            if (total > 0)
            {
                int pct = (int)(readTotal * 100 / total);
                if (pct / 10 != lastReport)
                {
                    lastReport = pct / 10;
                    log($"  Downloading... {pct}% ({readTotal / (1024 * 1024)} / {total / (1024 * 1024)} MB)");
                }
            }
        }
    }

    private static async Task<(int Code, string Stdout)> RunCaptureAsync(string fileName, string arguments, CancellationToken ct)
    {
        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = fileName,
                Arguments = arguments,
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true,
                StandardOutputEncoding = Encoding.UTF8,
            };
            using var proc = Process.Start(psi);
            if (proc is null) return (-1, "");
            var stdoutTask = proc.StandardOutput.ReadToEndAsync(ct);
            var stderrTask = proc.StandardError.ReadToEndAsync(ct);
            await Task.WhenAll(stdoutTask, stderrTask, proc.WaitForExitAsync(ct));
            var stdout = await stdoutTask;
            var stderr = await stderrTask;
            return (proc.ExitCode, !string.IsNullOrWhiteSpace(stdout) ? stdout : stderr);
        }
        catch
        {
            return (-1, "");
        }
    }

    private static async Task<int> RunStreamingArgsAsync(
        string fileName,
        IEnumerable<string> argumentList,
        string? workingDir,
        Action<string> onLine,
        CancellationToken ct)
    {
        var psi = new ProcessStartInfo
        {
            FileName = fileName,
            WorkingDirectory = string.IsNullOrWhiteSpace(workingDir) ? Environment.CurrentDirectory : workingDir,
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8,
        };
        foreach (var a in argumentList)
            psi.ArgumentList.Add(a);
        return await RunStreamingPsiAsync(psi, onLine, ct);
    }

    private static async Task<int> RunStreamingAsync(
        string fileName,
        string arguments,
        string? workingDir,
        Action<string> onLine,
        CancellationToken ct)
    {
        var psi = new ProcessStartInfo
        {
            FileName = fileName,
            Arguments = arguments,
            WorkingDirectory = string.IsNullOrWhiteSpace(workingDir) ? Environment.CurrentDirectory : workingDir,
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8,
        };
        return await RunStreamingPsiAsync(psi, onLine, ct);
    }

    private static async Task<int> RunStreamingPsiAsync(
        ProcessStartInfo psi,
        Action<string> onLine,
        CancellationToken ct)
    {
        psi.Environment["PYTHONIOENCODING"] = "utf-8";

        using var proc = Process.Start(psi) ?? throw new InvalidOperationException($"Could not start {psi.FileName}");
        using var reg = ct.Register(() =>
        {
            try { if (!proc.HasExited) proc.Kill(entireProcessTree: true); } catch { }
        });

        var t1 = ReadStreamLinesAsync(proc.StandardOutput, onLine, ct);
        var t2 = ReadStreamLinesAsync(proc.StandardError, onLine, ct);
        await Task.WhenAll(t1, t2);
        await proc.WaitForExitAsync(ct);
        return proc.ExitCode;
    }

    private static async Task ReadStreamLinesAsync(StreamReader reader, Action<string> onLine, CancellationToken ct)
    {
        var sb = new StringBuilder();
        var buf = new char[512];
        while (!ct.IsCancellationRequested)
        {
            int n = await reader.ReadAsync(buf, 0, buf.Length);
            if (n <= 0) break;
            for (int i = 0; i < n; i++)
            {
                char ch = buf[i];
                if (ch == '\n' || ch == '\r')
                {
                    if (sb.Length > 0)
                    {
                        onLine(sb.ToString());
                        sb.Clear();
                    }
                }
                else
                {
                    sb.Append(ch);
                }
            }
        }
        if (sb.Length > 0)
            onLine(sb.ToString());
    }

    private static readonly Regex AnsiRe = new(@"\x1B\[[0-9;?]*[A-Za-z]", RegexOptions.Compiled);
    private static string StripAnsi(string s) => AnsiRe.Replace(s, "");
}
