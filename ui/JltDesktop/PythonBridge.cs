using System.Diagnostics;
using System.Globalization;
using System.Net.Http;
using System.Text;
using System.Text.Json;

namespace JltDesktop;

public sealed record PipelineEvent(string Type, JsonElement Data);

public sealed record ChapterPreview(int Idx, string Title, int Chars);

public sealed record InspectSummary(
    string Title,
    string Author,
    int Chapters,
    int Blocks,
    int Chunks,
    int Chars,
    double EstMinutes,
    List<ChapterPreview> ChapterList
);

/// <summary>
/// Clean subprocess bridge to the Python CLI via structured @@JLT@@ NDJSON events.
/// </summary>
public sealed class PythonBridge : IDisposable
{
    private const string EventPrefix = "@@JLT@@";
    private static readonly HttpClient Http = new() { Timeout = TimeSpan.FromSeconds(5) };

    public string RepoRoot { get; }
    public string PythonExe { get; }
    public string TranslateScript { get; }
    public string OllamaHost { get; set; } = "http://localhost:11434";

    private Process? _activeProc;
    private string? _activeModelTag;
    private readonly object _procLock = new();

    public event Action<PipelineEvent>? OnEvent;
    public event Action<string, string>? OnLog; // (level, message)
    public event Action<int>? OnExited;

    public bool IsRunning
    {
        get
        {
            lock (_procLock)
            {
                return _activeProc is { HasExited: false };
            }
        }
    }

    public PythonBridge(string repoRoot)
    {
        RepoRoot = repoRoot;
        var venvPy = Path.Combine(repoRoot, ".venv", "Scripts", "python.exe");
        PythonExe = File.Exists(venvPy) ? venvPy : "python";
        TranslateScript = Path.Combine(repoRoot, "translate.py");
    }

    public async Task<(bool Ok, string Info)> CheckOllamaAsync()
    {
        try
        {
            using var resp = await Http.GetAsync($"{OllamaHost.TrimEnd('/')}/api/version");
            if (!resp.IsSuccessStatusCode)
                return (false, $"HTTP {(int)resp.StatusCode}");
            var json = await resp.Content.ReadAsStringAsync();
            using var doc = JsonDocument.Parse(json);
            var ver = doc.RootElement.TryGetProperty("version", out var v) ? v.GetString() : "?";
            return (true, $"Ollama {ver}");
        }
        catch
        {
            return (false, "Offline");
        }
    }

    public async Task<InspectSummary?> InspectFileAsync(string inputPath, string? chapters = null, string? skipChapters = null)
    {
        var args = new List<string> { "-u", TranslateScript, "--json-events", "inspect", inputPath };
        if (!string.IsNullOrWhiteSpace(chapters))
        {
            args.Add("--chapters");
            args.Add(chapters.Trim());
        }
        if (!string.IsNullOrWhiteSpace(skipChapters))
        {
            args.Add("--skip");
            args.Add(skipChapters.Trim());
        }

        InspectSummary? result = null;
        var psi = CreateStartInfo(args);
        using var proc = new Process { StartInfo = psi };
        proc.Start();

        while (await proc.StandardOutput.ReadLineAsync() is { } line)
        {
            if (!line.StartsWith(EventPrefix, StringComparison.Ordinal)) continue;
            try
            {
                using var doc = JsonDocument.Parse(line[EventPrefix.Length..]);
                var root = doc.RootElement;
                if (root.TryGetProperty("type", out var t) && t.GetString() == "inspect")
                {
                    var chList = new List<ChapterPreview>();
                    if (root.TryGetProperty("chapter_list", out var cl) && cl.ValueKind == JsonValueKind.Array)
                    {
                        foreach (var el in cl.EnumerateArray())
                        {
                            chList.Add(new ChapterPreview(
                                el.TryGetProperty("idx", out var ix) ? ix.GetInt32() : chList.Count + 1,
                                el.TryGetProperty("title", out var tt) ? tt.GetString() ?? "(untitled)" : "(untitled)",
                                el.TryGetProperty("chars", out var cc) ? cc.GetInt32() : 0
                            ));
                        }
                    }
                    result = new InspectSummary(
                        root.GetProperty("title").GetString() ?? Path.GetFileNameWithoutExtension(inputPath),
                        root.TryGetProperty("author", out var a) ? a.GetString() ?? "" : "",
                        root.GetProperty("chapters").GetInt32(),
                        root.GetProperty("blocks").GetInt32(),
                        root.GetProperty("chunks").GetInt32(),
                        root.GetProperty("chars").GetInt32(),
                        root.GetProperty("est_minutes").GetDouble(),
                        chList
                    );
                }
            }
            catch { }
        }
        await proc.WaitForExitAsync();
        return result;
    }

    public void StartBench()
    {
        if (IsRunning)
            throw new InvalidOperationException("A job is already running.");
        LaunchProcess(new List<string> { "-u", TranslateScript, "--json-events", "bench" });
    }

    public void StartTranslation(
        string inputPath,
        string? chapters,
        string? skipChapters,
        string? glossaryFile,
        bool bilingualReview,
        bool glossaryOnly,
        bool forceFresh,
        int maxGpuPct = 80,
        double maxRuntimeHours = 0)
    {
        if (IsRunning)
            throw new InvalidOperationException("A translation job is already running.");

        var args = new List<string> { "-u", TranslateScript, "--json-events", "--max-gpu-pct", maxGpuPct.ToString() };
        if (glossaryOnly)
        {
            args.Add("glossary");
            args.Add(inputPath);
            args.Add("--rebuild");
            if (!string.IsNullOrWhiteSpace(chapters)) { args.Add("--chapters"); args.Add(chapters.Trim()); }
            if (glossaryFile != null) { args.Add("--glossary-file"); args.Add(glossaryFile); }
        }
        else
        {
            args.Add("run");
            args.Add(inputPath);
            if (!string.IsNullOrWhiteSpace(chapters)) { args.Add("--chapters"); args.Add(chapters.Trim()); }
            if (!string.IsNullOrWhiteSpace(skipChapters)) { args.Add("--skip"); args.Add(skipChapters.Trim()); }
            if (glossaryFile != null) { args.Add("--glossary-file"); args.Add(glossaryFile); }
            if (bilingualReview) args.Add("--bilingual");
            if (forceFresh) args.Add("--fresh");
            if (maxRuntimeHours > 0)
            {
                args.Add("--max-hours");
                args.Add(maxRuntimeHours.ToString("0.###", CultureInfo.InvariantCulture));
            }
            args.Add("--no-pause");
        }

        LaunchProcess(args, lowPriority: maxGpuPct < 100);
    }

    private void LaunchProcess(List<string> args, bool lowPriority = true)
    {
        var psi = CreateStartInfo(args);
        var proc = new Process { StartInfo = psi, EnableRaisingEvents = true };

        proc.OutputDataReceived += (_, e) =>
        {
            if (string.IsNullOrEmpty(e.Data)) return;
            HandleStdoutLine(e.Data);
        };
        proc.ErrorDataReceived += (_, e) =>
        {
            if (string.IsNullOrWhiteSpace(e.Data)) return;
            OnLog?.Invoke("ERROR", e.Data);
        };
        proc.Exited += (_, _) =>
        {
            int code = -1;
            try { code = proc.ExitCode; } catch { }
            lock (_procLock)
            {
                if (_activeProc == proc) _activeProc = null;
            }
            _activeModelTag = null;
            OnExited?.Invoke(code);
        };

        lock (_procLock)
        {
            _activeProc = proc;
        }

        OnLog?.Invoke("INFO", $"Launching: {Path.GetFileName(PythonExe)} translate.py {string.Join(" ", args.Skip(2))}");
        proc.Start();
        if (lowPriority)
        {
            try { proc.PriorityClass = ProcessPriorityClass.BelowNormal; } catch { }
        }
        proc.BeginOutputReadLine();
        proc.BeginErrorReadLine();
    }

    public async Task StopAsync()
    {
        Process? proc;
        lock (_procLock) { proc = _activeProc; }
        var tagToUnload = _activeModelTag;

        if (proc != null && !proc.HasExited)
        {
            OnLog?.Invoke("WARNING", "Stopping translation job and saving completed chunks...");
            try
            {
                proc.Kill(entireProcessTree: true);
            }
            catch (Exception ex)
            {
                OnLog?.Invoke("ERROR", $"Failed to stop process cleanly: {ex.Message}");
            }
        }

        if (!string.IsNullOrEmpty(tagToUnload))
        {
            await UnloadModelAsync(tagToUnload);
        }
    }

    private async Task UnloadModelAsync(string modelTag)
    {
        try
        {
            var payload = JsonSerializer.Serialize(new { model = modelTag, prompt = "", stream = false, keep_alive = 0 });
            using var content = new StringContent(payload, Encoding.UTF8, "application/json");
            await Http.PostAsync($"{OllamaHost.TrimEnd('/')}/api/generate", content);
            OnLog?.Invoke("INFO", $"Unloaded {modelTag} from VRAM.");
        }
        catch { }
    }

    private void HandleStdoutLine(string line)
    {
        if (line.StartsWith(EventPrefix, StringComparison.Ordinal))
        {
            try
            {
                using var doc = JsonDocument.Parse(line[EventPrefix.Length..]);
                var clone = doc.RootElement.Clone();
                var type = clone.TryGetProperty("type", out var tp) ? tp.GetString() ?? "" : "";
                if (type == "model")
                {
                    var action = clone.TryGetProperty("action", out var a) ? a.GetString() : "";
                    var tag = clone.TryGetProperty("tag", out var tg) ? tg.GetString() : null;
                    _activeModelTag = action == "load" ? tag : null;
                }
                OnEvent?.Invoke(new PipelineEvent(type, clone));
                return;
            }
            catch (Exception ex)
            {
                OnLog?.Invoke("WARNING", $"Malformed IPC event: {ex.Message}");
            }
        }
        OnLog?.Invoke("INFO", line);
    }

    private ProcessStartInfo CreateStartInfo(IEnumerable<string> args)
    {
        var psi = new ProcessStartInfo
        {
            FileName = PythonExe,
            WorkingDirectory = RepoRoot,
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8,
        };
        psi.Environment["PYTHONUTF8"] = "1";
        psi.Environment["PYTHONIOENCODING"] = "utf-8";
        psi.Environment["JLT_JSON_EVENTS"] = "1";
        foreach (var a in args)
            psi.ArgumentList.Add(a);
        return psi;
    }

    public void Dispose()
    {
        lock (_procLock)
        {
            if (_activeProc is { HasExited: false })
            {
                try { _activeProc.Kill(entireProcessTree: true); } catch { }
            }
        }
    }
}
