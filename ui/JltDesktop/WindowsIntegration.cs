using System.Diagnostics;
using System.Drawing;
using System.Runtime.InteropServices;

namespace JltDesktop;

/// <summary>
/// Windows 7+ taskbar progress bar via COM ITaskbarList3 (green normal, amber paused, red error).
/// </summary>
internal static class TaskbarProgress
{
    public enum State
    {
        NoProgress = 0,
        Indeterminate = 0x1,
        Normal = 0x2,
        Error = 0x4,
        Paused = 0x8,
    }

    [ComImport]
    [Guid("EA1AFB91-9E28-4B86-90E9-9E9F8A5EEFAF")]
    [InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface ITaskbarList3
    {
        void HrInit();
        void AddTab(nint hwnd);
        void DeleteTab(nint hwnd);
        void ActivateTab(nint hwnd);
        void SetActiveAlt(nint hwnd);
        void MarkFullscreenWindow(nint hwnd, [MarshalAs(UnmanagedType.Bool)] bool fFullscreen);
        void SetProgressValue(nint hwnd, ulong ullCompleted, ulong ullTotal);
        void SetProgressState(nint hwnd, State tbpFlags);
    }

    [ComImport]
    [Guid("56FDF344-FD6D-11D0-958A-006097C9A090")]
    [ClassInterface(ClassInterfaceType.None)]
    private sealed class TaskbarInstance { }

    private static ITaskbarList3? _instance;
    private static bool _initTried;

    private static ITaskbarList3? Get()
    {
        if (!_initTried)
        {
            _initTried = true;
            try
            {
                _instance = (ITaskbarList3)(object)new TaskbarInstance();
                _instance.HrInit();
            }
            catch
            {
                _instance = null;
            }
        }
        return _instance;
    }

    public static void SetState(nint hwnd, State state)
    {
        if (hwnd == 0) return;
        try { Get()?.SetProgressState(hwnd, state); } catch { }
    }

    public static void SetValue(nint hwnd, double pct)
    {
        if (hwnd == 0) return;
        try
        {
            var t = Get();
            if (t == null) return;
            ulong v = (ulong)Math.Clamp(Math.Round(pct * 10.0), 0, 1000);
            t.SetProgressValue(hwnd, v, 1000);
        }
        catch { }
    }
}

/// <summary>
/// Prevents Windows from entering idle sleep while overnight translation or scheduled wait is active.
/// </summary>
internal static class SleepPreventer
{
    private const uint ES_CONTINUOUS = 0x80000000;
    private const uint ES_SYSTEM_REQUIRED = 0x00000001;

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern uint SetThreadExecutionState(uint esFlags);

    private static bool _preventing;

    public static void SetActive(bool preventSleep)
    {
        if (preventSleep == _preventing) return;
        try
        {
            SetThreadExecutionState(preventSleep ? (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) : ES_CONTINUOUS);
            _preventing = preventSleep;
        }
        catch { }
    }
}

/// <summary>
/// Post-run unattended power actions (Sleep / Shut down) guarded by a 30-second cancellable countdown.
/// </summary>
internal static class PowerActions
{
    [DllImport("powrprof.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool SetSuspendState(bool hibernate, bool forceCritical, bool disableWakeEvent);

    public static void ExecuteWithCountdown(Form owner, string actionMode, Action<string> log)
    {
        if (actionMode is not ("sleep" or "shutdown")) return;
        string verb = actionMode == "shutdown" ? "Shut down this PC" : "Put this PC to sleep";

        using var dlg = new Form
        {
            Text = "Unattended Power Action",
            StartPosition = FormStartPosition.CenterParent,
            FormBorderStyle = FormBorderStyle.FixedDialog,
            MaximizeBox = false,
            MinimizeBox = false,
            Width = 420,
            Height = 172,
            BackColor = Color.White,
            Font = new Font("Segoe UI", 9.5f),
            TopMost = true,
        };

        int remaining = 30;
        var lbl = new Label
        {
            Text = $"Translation finished.\n\n{verb} in {remaining} seconds...",
            Dock = DockStyle.Top,
            Height = 82,
            Padding = new Padding(16, 14, 16, 6),
            ForeColor = Color.FromArgb(24, 28, 34),
        };

        var pnl = new FlowLayoutPanel
        {
            Dock = DockStyle.Bottom,
            Height = 46,
            FlowDirection = FlowDirection.RightToLeft,
            Padding = new Padding(12, 6, 12, 6),
            BackColor = Color.FromArgb(246, 247, 249),
        };
        var btnCancel = new Button { Text = "Cancel (Stay Awake)", Width = 148, Height = 30, DialogResult = DialogResult.Cancel };
        var btnNow = new Button { Text = "Do It Now", Width = 92, Height = 30, DialogResult = DialogResult.OK };
        pnl.Controls.AddRange([btnCancel, btnNow]);
        dlg.Controls.Add(lbl);
        dlg.Controls.Add(pnl);
        dlg.CancelButton = btnCancel;

        var timer = new System.Windows.Forms.Timer { Interval = 1000 };
        timer.Tick += (_, _) =>
        {
            remaining--;
            if (remaining <= 0)
            {
                timer.Stop();
                dlg.DialogResult = DialogResult.OK;
                dlg.Close();
            }
            else
            {
                lbl.Text = $"Translation finished.\n\n{verb} in {remaining} seconds...";
            }
        };
        dlg.Shown += (_, _) => timer.Start();
        dlg.FormClosed += (_, _) => timer.Dispose();

        var res = dlg.ShowDialog(owner);
        if (res != DialogResult.OK)
        {
            log($"Post-run power action ({actionMode}) cancelled by user.");
            return;
        }

        SleepPreventer.SetActive(false);
        log($"Executing unattended post-run action: {verb}.");
        try
        {
            if (actionMode == "shutdown")
            {
                Process.Start(new ProcessStartInfo("shutdown.exe", "/s /t 5 /c \"EnKami JP-EN Translator completed\"")
                {
                    UseShellExecute = false,
                    CreateNoWindow = true,
                });
            }
            else
            {
                SetSuspendState(hibernate: false, forceCritical: false, disableWakeEvent: false);
            }
        }
        catch (Exception ex)
        {
            log($"Could not execute power action ({actionMode}): {ex.Message}");
        }
    }
}
