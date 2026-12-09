using System.Runtime.InteropServices;

namespace JltDesktop;

public sealed record SystemStats(
    double CpuPct,
    double RamUsedGb,
    double RamTotalGb,
    double RamPct,
    double GpuPct,
    double VramUsedGb,
    double VramTotalGb,
    double VramPct,
    string GpuName
);

/// <summary>
/// Live, zero-dependency Windows hardware monitor:
/// - Total CPU utilization % via Win32 GetSystemTimes delta
/// - System RAM via Win32 GlobalMemoryStatusEx
/// - GPU name & 64-bit dedicated VRAM capacity via DXGI (works on Intel Arc B580, NVIDIA, AMD)
/// - Live GPU engine utilization % & dedicated VRAM usage via Windows PDH counters (Task Manager formula)
/// </summary>
public sealed class SystemMonitor : IDisposable
{
    private const double BytesPerGb = 1024.0 * 1024.0 * 1024.0;

    private readonly string _gpuName;
    private readonly string? _luidToken;
    private readonly double _vramTotalGb;

    private ulong _prevIdleTicks;
    private ulong _prevKernelTicks;
    private ulong _prevUserTicks;
    private bool _hasPrevCpu;

    private readonly object _pdhLock = new();
    private IntPtr _pdhQuery;
    private IntPtr _gpuEngineCounter;
    private IntPtr _gpuMemCounter;
    private bool _pdhReady;
    private bool _disposed;

    public SystemMonitor()
    {
        (_gpuName, _luidToken, _vramTotalGb) = DetectPrimaryGpu();
        InitCpuBaseline();
        InitPdh();
    }

    public SystemStats Sample()
    {
        var cpuPct = ReadCpu();
        var (ramUsed, ramTotal, ramPct) = ReadRam();
        var (gpuPct, vramUsed) = ReadGpuPdh();

        double vramTotal = _vramTotalGb > 0 ? _vramTotalGb : Math.Max(vramUsed, 1.0);
        double vramPct = vramTotal > 0 ? Math.Clamp(vramUsed / vramTotal * 100.0, 0.0, 100.0) : 0.0;

        return new SystemStats(
            Math.Round(Math.Clamp(cpuPct, 0.0, 100.0), 0),
            Math.Round(ramUsed, 1),
            Math.Round(ramTotal, 1),
            Math.Round(ramPct, 0),
            Math.Round(Math.Clamp(gpuPct, 0.0, 100.0), 0),
            Math.Round(vramUsed, 1),
            Math.Round(vramTotal, 1),
            Math.Round(vramPct, 0),
            _gpuName
        );
    }

    // ── CPU (GetSystemTimes) ───────────────────────────────────────────────────
    private void InitCpuBaseline()
    {
        if (GetSystemTimes(out var idle, out var kernel, out var user))
        {
            _prevIdleTicks = ToUInt64(idle);
            _prevKernelTicks = ToUInt64(kernel);
            _prevUserTicks = ToUInt64(user);
            _hasPrevCpu = true;
        }
    }

    private double ReadCpu()
    {
        if (!GetSystemTimes(out var idle, out var kernel, out var user))
            return 0.0;

        ulong curIdle = ToUInt64(idle);
        ulong curKernel = ToUInt64(kernel);
        ulong curUser = ToUInt64(user);

        if (!_hasPrevCpu)
        {
            _prevIdleTicks = curIdle;
            _prevKernelTicks = curKernel;
            _prevUserTicks = curUser;
            _hasPrevCpu = true;
            return 0.0;
        }

        ulong idleDiff = curIdle >= _prevIdleTicks ? curIdle - _prevIdleTicks : 0;
        ulong kernelDiff = curKernel >= _prevKernelTicks ? curKernel - _prevKernelTicks : 0;
        ulong userDiff = curUser >= _prevUserTicks ? curUser - _prevUserTicks : 0;

        _prevIdleTicks = curIdle;
        _prevKernelTicks = curKernel;
        _prevUserTicks = curUser;

        // In Win32 GetSystemTimes, kernel time includes idle time.
        ulong total = kernelDiff + userDiff;
        if (total == 0)
            return 0.0;
        ulong busy = total > idleDiff ? total - idleDiff : 0;
        return Math.Clamp(busy * 100.0 / total, 0.0, 100.0);
    }

    private static ulong ToUInt64(FILETIME ft)
        => ((ulong)ft.dwHighDateTime << 32) | ft.dwLowDateTime;

    // ── RAM (GlobalMemoryStatusEx) ─────────────────────────────────────────────
    private static (double UsedGb, double TotalGb, double Pct) ReadRam()
    {
        var st = new MEMORYSTATUSEX { dwLength = (uint)Marshal.SizeOf<MEMORYSTATUSEX>() };
        if (!GlobalMemoryStatusEx(ref st) || st.ullTotalPhys == 0)
            return (0, 0, 0);
        double total = st.ullTotalPhys / BytesPerGb;
        double used = (st.ullTotalPhys - st.ullAvailPhys) / BytesPerGb;
        double pct = used / total * 100.0;
        return (used, total, pct);
    }

    // ── GPU Counters (PDH) ─────────────────────────────────────────────────────
    private void InitPdh()
    {
        try
        {
            if (PdhOpenQuery(null, IntPtr.Zero, out _pdhQuery) != 0)
                return;
            if (PdhAddEnglishCounterW(_pdhQuery, @"\GPU Engine(*)\Utilization Percentage", IntPtr.Zero, out _gpuEngineCounter) != 0)
                _gpuEngineCounter = IntPtr.Zero;
            if (PdhAddEnglishCounterW(_pdhQuery, @"\GPU Adapter Memory(*)\Dedicated Usage", IntPtr.Zero, out _gpuMemCounter) != 0)
                _gpuMemCounter = IntPtr.Zero;
            // Prime rate counters with an initial collection.
            PdhCollectQueryData(_pdhQuery);
            _pdhReady = true;
        }
        catch
        {
            _pdhReady = false;
        }
    }

    private (double GpuPct, double VramUsedGb) ReadGpuPdh()
    {
        lock (_pdhLock)
        {
            if (_disposed || !_pdhReady || _pdhQuery == IntPtr.Zero)
                return (0, 0);

            if (PdhCollectQueryData(_pdhQuery) != 0)
                return (0, 0);

            // Task Manager GPU %: sum utilization per physical engine (eng_X), then take the max engine.
            double gpuPct = 0.0;
            if (_gpuEngineCounter != IntPtr.Zero)
            {
                var perEngine = new Dictionary<string, double>(StringComparer.OrdinalIgnoreCase);
                foreach (var (name, val) in ReadFormattedArray(_gpuEngineCounter))
                {
                    if (val <= 0) continue;
                    if (_luidToken != null && !name.Contains(_luidToken, StringComparison.OrdinalIgnoreCase))
                        continue;
                    // Extract "luid_..._phys_0_eng_5" key so compute/3D/copy engines stay separate.
                    int idx = name.IndexOf("luid_", StringComparison.OrdinalIgnoreCase);
                    string key = idx >= 0 ? name[idx..] : name;
                    perEngine[key] = perEngine.GetValueOrDefault(key) + val;
                }
                if (perEngine.Count > 0)
                    gpuPct = Math.Min(100.0, perEngine.Values.Max());
            }

            double vramBytes = 0.0;
            if (_gpuMemCounter != IntPtr.Zero)
            {
                foreach (var (name, val) in ReadFormattedArray(_gpuMemCounter))
                {
                    if (_luidToken != null && !name.Contains(_luidToken, StringComparison.OrdinalIgnoreCase))
                        continue;
                    if (val > vramBytes)
                        vramBytes = val;
                }
                // Fallback if LUID format differed: pick highest dedicated memory adapter.
                if (vramBytes == 0 && _luidToken != null)
                {
                    foreach (var (_, val) in ReadFormattedArray(_gpuMemCounter))
                        if (val > vramBytes) vramBytes = val;
                }
            }

            return (gpuPct, vramBytes / BytesPerGb);
        }
    }

    private static List<(string Name, double Value)> ReadFormattedArray(IntPtr counter)
    {
        var results = new List<(string, double)>();
        uint bufSize = 0, itemCount = 0;
        uint status = PdhGetFormattedCounterArrayW(counter, PDH_FMT_DOUBLE, ref bufSize, ref itemCount, IntPtr.Zero);
        if (status != PDH_MORE_DATA || bufSize == 0 || itemCount == 0)
            return results;

        IntPtr buf = Marshal.AllocHGlobal((int)bufSize);
        try
        {
            if (PdhGetFormattedCounterArrayW(counter, PDH_FMT_DOUBLE, ref bufSize, ref itemCount, buf) == 0)
            {
                int stride = Marshal.SizeOf<PDH_FMT_COUNTERVALUE_ITEM>();
                for (int i = 0; i < itemCount; i++)
                {
                    var item = Marshal.PtrToStructure<PDH_FMT_COUNTERVALUE_ITEM>(IntPtr.Add(buf, i * stride));
                    if (item.FmtValue.CStatus == 0 && item.szName != IntPtr.Zero)
                    {
                        var name = Marshal.PtrToStringUni(item.szName) ?? "";
                        results.Add((name, item.FmtValue.doubleValue));
                    }
                }
            }
        }
        finally
        {
            Marshal.FreeHGlobal(buf);
        }
        return results;
    }

    // ── Primary GPU & 64-bit VRAM Size via DXGI ────────────────────────────────
    private static (string Name, string? LuidToken, double VramGb) DetectPrimaryGpu()
    {
        try
        {
            var iid = typeof(IDXGIFactory1).GUID;
            if (CreateDXGIFactory1(ref iid, out var factory) != 0 || factory == null)
                return ("GPU", null, 0);

            try
            {
                string bestName = "GPU";
                string? bestLuid = null;
                ulong bestVram = 0;

                for (uint i = 0; factory.EnumAdapters1(i, out var adapter) == 0; i++)
                {
                    try
                    {
                        if (adapter.GetDesc1(out var desc) == 0)
                        {
                            bool isSoftware = (desc.Flags & 2u) != 0; // DXGI_ADAPTER_FLAG_SOFTWARE
                            ulong vram = desc.DedicatedVideoMemory.ToUInt64();
                            if (!isSoftware && vram > bestVram)
                            {
                                bestVram = vram;
                                bestName = (desc.Description ?? "GPU").Trim('\0', ' ');
                                bestLuid = $"luid_0x{desc.AdapterLuidHigh:x8}_0x{desc.AdapterLuidLow:x8}";
                            }
                        }
                    }
                    finally
                    {
                        Marshal.ReleaseComObject(adapter);
                    }
                }
                return (bestName, bestLuid, bestVram / BytesPerGb);
            }
            finally
            {
                Marshal.ReleaseComObject(factory);
            }
        }
        catch
        {
            return ("GPU", null, 0);
        }
    }

    public void Dispose()
    {
        lock (_pdhLock)
        {
            if (_disposed) return;
            _disposed = true;
            _pdhReady = false;
            if (_pdhQuery != IntPtr.Zero)
            {
                PdhCloseQuery(_pdhQuery);
                _pdhQuery = IntPtr.Zero;
                _gpuEngineCounter = IntPtr.Zero;
                _gpuMemCounter = IntPtr.Zero;
            }
        }
    }

    // ── Native Interop ─────────────────────────────────────────────────────────
    private const uint PDH_FMT_DOUBLE = 0x00000200;
    private const uint PDH_MORE_DATA = 0x800007D2;

    [StructLayout(LayoutKind.Sequential)]
    private struct MEMORYSTATUSEX
    {
        public uint dwLength;
        public uint dwMemoryLoad;
        public ulong ullTotalPhys;
        public ulong ullAvailPhys;
        public ulong ullTotalPageFile;
        public ulong ullAvailPageFile;
        public ulong ullTotalVirtual;
        public ulong ullAvailVirtual;
        public ulong ullAvailExtendedVirtual;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct FILETIME
    {
        public uint dwLowDateTime;
        public uint dwHighDateTime;
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GetSystemTimes(out FILETIME lpIdleTime, out FILETIME lpKernelTime, out FILETIME lpUserTime);

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GlobalMemoryStatusEx(ref MEMORYSTATUSEX lpBuffer);

    [StructLayout(LayoutKind.Sequential)]
    private struct PDH_FMT_COUNTERVALUE
    {
        public uint CStatus;
        public double doubleValue;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct PDH_FMT_COUNTERVALUE_ITEM
    {
        public IntPtr szName;
        public PDH_FMT_COUNTERVALUE FmtValue;
    }

    [DllImport("pdh.dll", CharSet = CharSet.Unicode)]
    private static extern uint PdhOpenQuery(string? szDataSource, IntPtr dwUserData, out IntPtr phQuery);

    [DllImport("pdh.dll", CharSet = CharSet.Unicode)]
    private static extern uint PdhAddEnglishCounterW(IntPtr hQuery, string szFullCounterPath, IntPtr dwUserData, out IntPtr phCounter);

    [DllImport("pdh.dll")]
    private static extern uint PdhCollectQueryData(IntPtr hQuery);

    [DllImport("pdh.dll", CharSet = CharSet.Unicode)]
    private static extern uint PdhGetFormattedCounterArrayW(IntPtr hCounter, uint dwFormat, ref uint lpdwBufferSize, ref uint lpdwBufferCount, IntPtr ItemBuffer);

    [DllImport("pdh.dll")]
    private static extern uint PdhCloseQuery(IntPtr hQuery);

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct DXGI_ADAPTER_DESC1
    {
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 128)]
        public string Description;
        public uint VendorId;
        public uint DeviceId;
        public uint SubSysId;
        public uint Revision;
        public UIntPtr DedicatedVideoMemory;
        public UIntPtr DedicatedSystemMemory;
        public UIntPtr SharedSystemMemory;
        public uint AdapterLuidLow;
        public int AdapterLuidHigh;
        public uint Flags;
    }

    [ComImport, Guid("770aae78-f26f-4dba-a829-253c83d1b387"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IDXGIFactory1
    {
        [PreserveSig] int SetPrivateData();
        [PreserveSig] int SetPrivateDataInterface();
        [PreserveSig] int GetPrivateData();
        [PreserveSig] int GetParent();
        [PreserveSig] int EnumAdapters();
        [PreserveSig] int MakeWindowAssociation();
        [PreserveSig] int GetWindowAssociation();
        [PreserveSig] int CreateSwapChain();
        [PreserveSig] int CreateSoftwareAdapter();
        [PreserveSig] int EnumAdapters1(uint adapter, out IDXGIAdapter1 ppAdapter);
        [PreserveSig] int IsCurrent();
    }

    [ComImport, Guid("29038f61-3839-4626-91fd-086879011a05"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IDXGIAdapter1
    {
        [PreserveSig] int SetPrivateData();
        [PreserveSig] int SetPrivateDataInterface();
        [PreserveSig] int GetPrivateData();
        [PreserveSig] int GetParent();
        [PreserveSig] int EnumOutputs();
        [PreserveSig] int GetDesc();
        [PreserveSig] int CheckInterfaceSupport();
        [PreserveSig] int GetDesc1(out DXGI_ADAPTER_DESC1 pDesc);
    }

    [DllImport("dxgi.dll")]
    private static extern int CreateDXGIFactory1(ref Guid riid, out IDXGIFactory1 ppFactory);
}
