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

public sealed record SnapshotItem(
    string Kind,            // "snapshot" | "checkpoint"
    string Target,          // .jlt_snapshot.json path OR work/<proj> path
    string SnapshotPath,    // .jlt_snapshot.json path if present
    string ProjDir,
    string ProjectName,
    string Title,
    string TitleEn,
    string SavedAt,
    string StoppedStage,
    bool Completed,
    double OverallPct,
    int Chapters,
    string ChaptersSpec,
    string SkipSpec,
    bool Bilingual,
    int TotalChunks,
    int TotalBlocks,
    int TranslatedBlocks,
    bool GlossaryBuilt,
    Dictionary<string, int> StageChunks,
    string ProgressSummary,
    string PartialDocx
)
{
    public string DisplayTitle => !string.IsNullOrWhiteSpace(TitleEn) ? TitleEn : (!string.IsNullOrWhiteSpace(Title) ? Title : ProjectName);
}

public sealed record SnapshotCreatedResult(
    string SnapshotPath,
    string PartialDocx,
    int TranslatedBlocks,
    int TotalBlocks,
    string ProgressSummary
);

public sealed record EpubConvertResult(
    string DocxPath,
    string EpubPath,
    string Title,
    string Author,
    int Chapters,
    int Paragraphs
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
    private TaskCompletionSource<int>? _exitTcs;
    private string? _activeModelTag;
    private string? _activeStopFile;
    private volatile bool _isStopping;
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
                try { return _activeProc is { HasExited: false }; }
                catch (ObjectDisposedException) { return false; }
                catch (InvalidOperationException) { return false; }
            }
        }
    }

    public bool IsStopping => _isStopping;

    public PythonBridge(string repoRoot)
    {
        RepoRoot = repoRoot;
        var venvPy = Path.Combine(repoRoot, ".venv", "Scripts", "python.exe");
        PythonExe = File.Exists(venvPy) ? venvPy : "python";
        TranslateScript = Path.Combine(repoRoot, "translate.py");
        OllamaHost = ResolveOllamaHost(repoRoot);
    }

    public static string ResolveOllamaHost(string repoRoot)
    {
        // Match Python's config.py precedence: OLLAMA_HOST env -> ollama.host in config.yaml -> http://localhost:11434
        var envHost = Environment.GetEnvironmentVariable("OLLAMA_HOST")?.Trim();
        if (!string.IsNullOrWhiteSpace(envHost))
            return NormalizeOllamaHost(envHost);

        try
        {
            var cfgPath = Path.Combine(repoRoot, "config.yaml");
            if (File.Exists(cfgPath))
            {
                bool inOllama = false;
                foreach (var raw in File.ReadLines(cfgPath))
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

    public async Task<(bool Ok, string Info)> CheckOllamaAsync()
    {
        OllamaHost = ResolveOllamaHost(RepoRoot);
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
        string? errorMsg = null;
        var psi = CreateStartInfo(args);
        using var proc = new Process { StartInfo = psi };
        proc.Start();
        var stderrTask = proc.StandardError.ReadToEndAsync();

        while (await proc.StandardOutput.ReadLineAsync() is { } line)
        {
            if (!line.StartsWith(EventPrefix, StringComparison.Ordinal)) continue;
            try
            {
                using var doc = JsonDocument.Parse(line[EventPrefix.Length..]);
                var root = doc.RootElement;
                var evType = root.TryGetProperty("type", out var t) ? t.GetString() : null;
                if (evType == "error" && root.TryGetProperty("msg", out var m))
                {
                    errorMsg = m.GetString();
                }
                else if (evType == "inspect")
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
        var stderrText = await stderrTask;
        await proc.WaitForExitAsync();
        if (result == null && (proc.ExitCode != 0 || !string.IsNullOrWhiteSpace(errorMsg)))
        {
            var detail = !string.IsNullOrWhiteSpace(errorMsg)
                ? errorMsg
                : (!string.IsNullOrWhiteSpace(stderrText) ? stderrText.Trim() : $"Inspect exited with code {proc.ExitCode}");
            throw new InvalidOperationException(detail);
        }
        return result;
    }

    public async Task<List<SnapshotItem>> ListSnapshotsAsync()
    {
        var items = new List<SnapshotItem>();
        var psi = CreateStartInfo(new[] { "-u", TranslateScript, "--json-events", "snapshots" });
        using var proc = new Process { StartInfo = psi };
        proc.Start();
        var stderrTask = proc.StandardError.ReadToEndAsync();

        while (await proc.StandardOutput.ReadLineAsync() is { } line)
        {
            if (!line.StartsWith(EventPrefix, StringComparison.Ordinal)) continue;
            try
            {
                using var doc = JsonDocument.Parse(line[EventPrefix.Length..]);
                var root = doc.RootElement;
                if (root.TryGetProperty("type", out var t) && t.GetString() == "snapshots" &&
                    root.TryGetProperty("items", out var arr) && arr.ValueKind == JsonValueKind.Array)
                {
                    foreach (var el in arr.EnumerateArray())
                    {
                        var sc = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
                        if (el.TryGetProperty("stage_chunks", out var scEl) && scEl.ValueKind == JsonValueKind.Object)
                        {
                            foreach (var prop in scEl.EnumerateObject())
                            {
                                if (prop.Value.ValueKind == JsonValueKind.Number)
                                    sc[prop.Name] = prop.Value.GetInt32();
                            }
                        }

                        static string S(JsonElement e, string k, string fb = "")
                            => e.TryGetProperty(k, out var p) && p.ValueKind == JsonValueKind.String ? p.GetString() ?? fb : fb;
                        static int I(JsonElement e, string k)
                            => e.TryGetProperty(k, out var p) && p.ValueKind == JsonValueKind.Number ? p.GetInt32() : 0;
                        static double D(JsonElement e, string k)
                            => e.TryGetProperty(k, out var p) && p.ValueKind == JsonValueKind.Number ? p.GetDouble() : 0.0;
                        static bool B(JsonElement e, string k, bool fb = false)
                            => e.TryGetProperty(k, out var p) && (p.ValueKind == JsonValueKind.True || p.ValueKind == JsonValueKind.False) ? p.GetBoolean() : fb;

                        items.Add(new SnapshotItem(
                            Kind: S(el, "kind", "checkpoint"),
                            Target: S(el, "target"),
                            SnapshotPath: S(el, "snapshot_path"),
                            ProjDir: S(el, "proj_dir"),
                            ProjectName: S(el, "project_name"),
                            Title: S(el, "title"),
                            TitleEn: S(el, "title_en"),
                            SavedAt: S(el, "saved_at"),
                            StoppedStage: S(el, "stopped_stage"),
                            Completed: B(el, "completed"),
                            OverallPct: D(el, "overall_pct"),
                            Chapters: I(el, "chapters"),
                            ChaptersSpec: S(el, "chapters_spec"),
                            SkipSpec: S(el, "skip_spec"),
                            Bilingual: B(el, "bilingual", true),
                            TotalChunks: I(el, "total_chunks"),
                            TotalBlocks: I(el, "total_blocks"),
                            TranslatedBlocks: I(el, "translated_blocks"),
                            GlossaryBuilt: B(el, "glossary_built"),
                            StageChunks: sc,
                            ProgressSummary: S(el, "progress_summary"),
                            PartialDocx: S(el, "partial_docx")
                        ));
                    }
                }
            }
            catch { }
        }
        await stderrTask;
        await proc.WaitForExitAsync();
        return items;
    }

    public async Task<SnapshotCreatedResult?> CreateSnapshotAsync(string projectOrSnapshotTarget)
    {
        SnapshotCreatedResult? result = null;
        string? errorMsg = null;
        var psi = CreateStartInfo(new[] { "-u", TranslateScript, "--json-events", "snapshot", projectOrSnapshotTarget });
        using var proc = new Process { StartInfo = psi };
        proc.Start();
        var stderrTask = proc.StandardError.ReadToEndAsync();

        while (await proc.StandardOutput.ReadLineAsync() is { } line)
        {
            if (!line.StartsWith(EventPrefix, StringComparison.Ordinal)) continue;
            try
            {
                using var doc = JsonDocument.Parse(line[EventPrefix.Length..]);
                var root = doc.RootElement;
                var evType = root.TryGetProperty("type", out var t) ? t.GetString() : null;
                if (evType == "error" && root.TryGetProperty("msg", out var m))
                {
                    errorMsg = m.GetString();
                }
                else if (evType == "snapshot_created")
                {
                    result = new SnapshotCreatedResult(
                        SnapshotPath: root.TryGetProperty("snapshot_path", out var sp) ? sp.GetString() ?? "" : "",
                        PartialDocx: root.TryGetProperty("partial_docx", out var pd) ? pd.GetString() ?? "" : "",
                        TranslatedBlocks: root.TryGetProperty("translated_blocks", out var tb) ? tb.GetInt32() : 0,
                        TotalBlocks: root.TryGetProperty("total_blocks", out var tot) ? tot.GetInt32() : 0,
                        ProgressSummary: root.TryGetProperty("progress_summary", out var ps) ? ps.GetString() ?? "" : ""
                    );
                }
            }
            catch { }
        }
        var stderrText = await stderrTask;
        await proc.WaitForExitAsync();
        if (result == null && (proc.ExitCode != 0 || !string.IsNullOrWhiteSpace(errorMsg)))
        {
            var detail = !string.IsNullOrWhiteSpace(errorMsg)
                ? errorMsg
                : (!string.IsNullOrWhiteSpace(stderrText) ? stderrText.Trim() : $"Snapshot export exited with code {proc.ExitCode}");
            throw new InvalidOperationException(detail);
        }
        return result;
    }

    public async Task<EpubConvertResult> ConvertDocxToEpubAsync(string docxPath, string? outPath = null)
    {
        EpubConvertResult? result = null;
        string? errorMsg = null;
        var args = new List<string> { "-u", TranslateScript, "--json-events", "to-epub", docxPath };
        if (!string.IsNullOrWhiteSpace(outPath))
        {
            args.Add("--out");
            args.Add(outPath);
        }

        var psi = CreateStartInfo(args);
        using var proc = new Process { StartInfo = psi };
        proc.Start();
        var stderrTask = proc.StandardError.ReadToEndAsync();

        while (await proc.StandardOutput.ReadLineAsync() is { } line)
        {
            if (!line.StartsWith(EventPrefix, StringComparison.Ordinal)) continue;
            try
            {
                using var doc = JsonDocument.Parse(line[EventPrefix.Length..]);
                var root = doc.RootElement;
                var evType = root.TryGetProperty("type", out var t) ? t.GetString() : null;
                if (evType == "error" && root.TryGetProperty("msg", out var m))
                {
                    errorMsg = m.GetString();
                }
                else if (evType == "epub_converted")
                {
                    result = new EpubConvertResult(
                        DocxPath: root.TryGetProperty("docx_path", out var dp) ? dp.GetString() ?? docxPath : docxPath,
                        EpubPath: root.TryGetProperty("epub_path", out var ep) ? ep.GetString() ?? "" : "",
                        Title: root.TryGetProperty("title", out var tt) ? tt.GetString() ?? "" : "",
                        Author: root.TryGetProperty("author", out var au) ? au.GetString() ?? "" : "",
                        Chapters: root.TryGetProperty("chapters", out var ch) ? ch.GetInt32() : 0,
                        Paragraphs: root.TryGetProperty("paragraphs", out var pa) ? pa.GetInt32() : 0
                    );
                }
            }
            catch { }
        }
        var stderrText = await stderrTask;
        await proc.WaitForExitAsync();
        if (result == null || proc.ExitCode != 0 || !string.IsNullOrWhiteSpace(errorMsg))
        {
            var detail = !string.IsNullOrWhiteSpace(errorMsg)
                ? errorMsg
                : (!string.IsNullOrWhiteSpace(stderrText) ? stderrText.Trim() : $"EPUB conversion exited with code {proc.ExitCode}");
            throw new InvalidOperationException(detail);
        }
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
        double maxRuntimeHours = 0,
        bool checkOnlineVocab = true)
    {
        if (IsRunning)
            throw new InvalidOperationException("A translation job is already running.");

        var args = new List<string> { "-u", TranslateScript, "--json-events", "--max-gpu-pct", maxGpuPct.ToString() };
        if (!checkOnlineVocab) args.Add("--offline");
        if (glossaryOnly)
        {
            args.Add("glossary");
            args.Add(inputPath);
            args.Add("--rebuild");
            if (!string.IsNullOrWhiteSpace(chapters)) { args.Add("--chapters"); args.Add(chapters.Trim()); }
            if (!string.IsNullOrWhiteSpace(skipChapters)) { args.Add("--skip"); args.Add(skipChapters.Trim()); }
            if (glossaryFile != null) { args.Add("--glossary-file"); args.Add(glossaryFile); }
        }
        else
        {
            args.Add("run");
            args.Add(inputPath);
            if (!string.IsNullOrWhiteSpace(chapters)) { args.Add("--chapters"); args.Add(chapters.Trim()); }
            if (!string.IsNullOrWhiteSpace(skipChapters)) { args.Add("--skip"); args.Add(skipChapters.Trim()); }
            if (glossaryFile != null) { args.Add("--glossary-file"); args.Add(glossaryFile); }
            args.Add(bilingualReview ? "--bilingual" : "--no-bilingual");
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

    public void StartResumeSnapshot(
        string snapshotOrProjectPath,
        string? glossaryFile,
        bool bilingualReview,
        int maxGpuPct = 80,
        double maxRuntimeHours = 0,
        bool checkOnlineVocab = true)
    {
        if (IsRunning)
            throw new InvalidOperationException("A translation job is already running.");

        var args = new List<string>
        {
            "-u", TranslateScript, "--json-events", "--max-gpu-pct", maxGpuPct.ToString()
        };
        if (!checkOnlineVocab) args.Add("--offline");
        args.Add("resume");
        args.Add(snapshotOrProjectPath);
        args.Add("--trust-checkpoints");
        if (glossaryFile != null) { args.Add("--glossary-file"); args.Add(glossaryFile); }
        args.Add(bilingualReview ? "--bilingual" : "--no-bilingual");
        if (maxRuntimeHours > 0)
        {
            args.Add("--max-hours");
            args.Add(maxRuntimeHours.ToString("0.###", CultureInfo.InvariantCulture));
        }

        LaunchProcess(args, lowPriority: maxGpuPct < 100);
    }

    private void LaunchProcess(List<string> args, bool lowPriority = true)
    {
        var stopFile = Path.Combine(Path.GetTempPath(), $"jlt_stop_{Guid.NewGuid():N}.flag");
        try { if (File.Exists(stopFile)) File.Delete(stopFile); } catch { }

        var psi = CreateStartInfo(args, stopFile);
        var proc = new Process { StartInfo = psi, EnableRaisingEvents = true };
        var exitTcs = new TaskCompletionSource<int>(TaskCreationOptions.RunContinuationsAsynchronously);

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
            _ = Task.Run(() =>
            {
                // Ensure BeginOutputReadLine/BeginErrorReadLine finish draining final @@JLT@@ lines before OnExited fires.
                try { proc.WaitForExit(); } catch { }
                int code = -1;
                try { code = proc.ExitCode; } catch { }
                string? sfToClean = null;
                lock (_procLock)
                {
                    if (_activeProc == proc)
                    {
                        _activeProc = null;
                        _exitTcs = null;
                        sfToClean = _activeStopFile;
                        _activeStopFile = null;
                    }
                }
                _isStopping = false;
                _activeModelTag = null;
                exitTcs.TrySetResult(code);
                try { proc.Dispose(); } catch { }
                if (!string.IsNullOrEmpty(sfToClean))
                {
                    try { if (File.Exists(sfToClean)) File.Delete(sfToClean); } catch { }
                }
                OnExited?.Invoke(code);
            });
        };

        lock (_procLock)
        {
            _activeProc = proc;
            _exitTcs = exitTcs;
            _activeStopFile = stopFile;
            _isStopping = false;
        }

        OnLog?.Invoke("INFO", $"Launching: {Path.GetFileName(PythonExe)} translate.py {string.Join(" ", args.Skip(2))}");
        try
        {
            proc.Start();
            if (lowPriority)
            {
                try { proc.PriorityClass = ProcessPriorityClass.BelowNormal; } catch { }
            }
            proc.BeginOutputReadLine();
            proc.BeginErrorReadLine();
        }
        catch
        {
            lock (_procLock)
            {
                if (_activeProc == proc)
                {
                    _activeProc = null;
                    _exitTcs = null;
                    _activeStopFile = null;
                }
            }
            exitTcs.TrySetResult(-1);
            try { proc.Dispose(); } catch { }
            throw;
        }
    }

    /// <summary>
    /// Gracefully stops the running job after the active chunk finishes, allowing Python to checkpoint SQLite,
    /// export any ready translated pages as a partial .docx, write a portable resume snapshot, and unload VRAM.
    /// </summary>
    public async Task StopGracefulAsync(int timeoutMs = 120_000)
    {
        TaskCompletionSource<int>? exitTcs;
        string? stopFile;
        lock (_procLock)
        {
            exitTcs = _exitTcs;
            stopFile = _activeStopFile;
        }
        if (exitTcs == null || exitTcs.Task.IsCompleted)
            return;

        _isStopping = true;
        OnLog?.Invoke("WARNING", "Stop & Save requested — finishing active chunk, exporting partial DOCX & resume snapshot...");

        if (!string.IsNullOrEmpty(stopFile))
        {
            try
            {
                File.WriteAllText(stopFile, "stop");
            }
            catch (Exception ex)
            {
                OnLog?.Invoke("ERROR", $"Could not write graceful stop signal: {ex.Message}");
            }

            try
            {
                using var cts = new CancellationTokenSource(timeoutMs);
                await exitTcs.Task.WaitAsync(cts.Token);
                return;
            }
            catch (OperationCanceledException)
            {
                OnLog?.Invoke("WARNING", "Graceful stop timed out while waiting for Ollama — forcing process stop and unloading VRAM...");
            }
            catch { }
        }

        // Fallback if signal file failed or timed out
        await ForceKillAndUnloadAsync();
    }

    /// <summary>
    /// Immediately kills the running job, unloads VRAM, and deletes all files created in output/ by this run.
    /// </summary>
    public async Task<List<string>> TerminateAndCleanupAsync(
        IEnumerable<string> emittedOutputFiles,
        IReadOnlyDictionary<string, (bool ExistedBefore, HashSet<string> PreexistingFiles)> trackedOutputDirs)
    {
        OnLog?.Invoke("WARNING", "TERMINATE requested — aborting process immediately and cleaning up output files created by this run...");
        await ForceKillAndUnloadAsync();
        // Give OS a brief moment to release file handles after process termination.
        await Task.Delay(250);
        return CleanupRunOutputs(emittedOutputFiles, trackedOutputDirs);
    }

    public async Task StopAsync() => await ForceKillAndUnloadAsync();

    private async Task ForceKillAndUnloadAsync()
    {
        Process? proc;
        TaskCompletionSource<int>? exitTcs;
        string? sfToClean;
        lock (_procLock)
        {
            proc = _activeProc;
            exitTcs = _exitTcs;
            sfToClean = _activeStopFile;
        }
        var tagToUnload = _activeModelTag;

        if (proc != null && exitTcs != null && !exitTcs.Task.IsCompleted)
        {
            try
            {
                lock (_procLock)
                {
                    if (_activeProc == proc)
                    {
                        try
                        {
                            if (!proc.HasExited)
                                proc.Kill(entireProcessTree: true);
                        }
                        catch (ObjectDisposedException) { }
                        catch (InvalidOperationException) { }
                    }
                }
                using var cts = new CancellationTokenSource(4000);
                await exitTcs.Task.WaitAsync(cts.Token);
            }
            catch (OperationCanceledException) { }
            catch (Exception ex)
            {
                OnLog?.Invoke("ERROR", $"Failed to kill process cleanly: {ex.Message}");
            }
        }

        if (!string.IsNullOrEmpty(sfToClean))
        {
            try { if (File.Exists(sfToClean)) File.Delete(sfToClean); } catch { }
        }
        _isStopping = false;

        if (!string.IsNullOrEmpty(tagToUnload))
        {
            await UnloadModelAsync(tagToUnload);
        }
    }

    private List<string> CleanupRunOutputs(
        IEnumerable<string> emittedOutputFiles,
        IReadOnlyDictionary<string, (bool ExistedBefore, HashSet<string> PreexistingFiles)> trackedOutputDirs)
    {
        var deleted = new List<string>();
        var outputRoot = Path.GetFullPath(Path.Combine(RepoRoot, "output"))
            .TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar)
            + Path.DirectorySeparatorChar;

        bool IsInsideOutputDir(string path)
        {
            try
            {
                var full = Path.GetFullPath(path);
                return full.StartsWith(outputRoot, StringComparison.OrdinalIgnoreCase);
            }
            catch
            {
                return false;
            }
        }

        var filesToDelete = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var f in emittedOutputFiles)
        {
            if (!string.IsNullOrWhiteSpace(f) && IsInsideOutputDir(f))
                filesToDelete.Add(Path.GetFullPath(f));
        }

        foreach (var (dirPath, info) in trackedOutputDirs)
        {
            if (!IsInsideOutputDir(dirPath) || !Directory.Exists(dirPath))
                continue;
            try
            {
                foreach (var f in Directory.GetFiles(dirPath))
                {
                    var name = Path.GetFileName(f);
                    if (!info.ExistedBefore || !info.PreexistingFiles.Contains(name))
                        filesToDelete.Add(Path.GetFullPath(f));
                }
            }
            catch { }
        }

        foreach (var f in filesToDelete)
        {
            try
            {
                if (File.Exists(f))
                {
                    File.Delete(f);
                    deleted.Add(f);
                }
            }
            catch (Exception ex)
            {
                OnLog?.Invoke("WARNING", $"Could not delete '{f}': {ex.Message}");
            }
        }

        // Remove newly created / now-empty book folders inside output/
        foreach (var (dirPath, info) in trackedOutputDirs)
        {
            if (!IsInsideOutputDir(dirPath) || !Directory.Exists(dirPath))
                continue;
            try
            {
                if (!Directory.EnumerateFileSystemEntries(dirPath).Any())
                {
                    Directory.Delete(dirPath, recursive: false);
                    deleted.Add(dirPath);
                }
            }
            catch { }
        }

        return deleted;
    }

    private async Task UnloadModelAsync(string modelTag)
    {
        try
        {
            OllamaHost = ResolveOllamaHost(RepoRoot);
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

    private ProcessStartInfo CreateStartInfo(IEnumerable<string> args, string? stopFile = null)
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
        if (!string.IsNullOrEmpty(stopFile))
            psi.Environment["JLT_STOP_FILE"] = stopFile;
        foreach (var a in args)
            psi.ArgumentList.Add(a);
        return psi;
    }

    public void Dispose()
    {
        lock (_procLock)
        {
            if (_activeProc != null)
            {
                try
                {
                    if (!_activeProc.HasExited)
                        _activeProc.Kill(entireProcessTree: true);
                }
                catch { }
                try { _activeProc.Dispose(); } catch { }
                _activeProc = null;
            }
        }
    }
}
