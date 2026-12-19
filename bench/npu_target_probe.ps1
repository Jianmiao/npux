# NPUX cross-generation NPU probe (no Python required, Windows PowerShell 5.1+).
# Usage:
#   powershell -ExecutionPolicy Bypass -File .\npu_target_probe.ps1
#   powershell -ExecutionPolicy Bypass -File .\npu_target_probe.ps1 > probe_b390.txt
# It enumerates Level Zero devices/extensions via ze_loader.dll and prints
# NPU device id, name, ZE_extension_graph availability, and Windows PnP info.

$ErrorActionPreference = "Continue"

$cs = @'
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;

public static class NpuProbe
{
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Ansi)]
    public struct ZeDriverExtProps
    {
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 256)]
        public string name;
        public uint version;
    }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Ansi)]
    public struct ZeDeviceProperties
    {
        public uint stype;
        public IntPtr pNext;
        public uint type;
        public uint vendorId;
        public uint deviceId;
        public uint flags;
        public uint subdeviceId;
        public uint coreClockRate;
        public ulong maxMemAllocSize;
        public uint maxHardwareContexts;
        public uint maxCommandQueuePriority;
        public uint numThreadsPerEU;
        public uint physicalEUSimdWidth;
        public uint numEUsPerSubslice;
        public uint numSubslicesPerSlice;
        public uint numSlices;
        public ulong timerResolution;
        public uint timestampValidBits;
        public uint kernelTimestampValidBits;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 16)]
        public string uuid;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 256)]
        public string name;
    }

    [DllImport("ze_loader.dll", CallingConvention = CallingConvention.Cdecl)]
    static extern int zeInit(uint flags);

    [DllImport("ze_loader.dll", CallingConvention = CallingConvention.Cdecl)]
    static extern int zeDriverGet(ref uint count, IntPtr[] drivers);

    [DllImport("ze_loader.dll", CallingConvention = CallingConvention.Cdecl)]
    static extern int zeDriverGetExtensionProperties(IntPtr driver, ref uint count, [In, Out] ZeDriverExtProps[] props);

    [DllImport("ze_loader.dll", CallingConvention = CallingConvention.Cdecl)]
    static extern int zeDriverGetExtensionFunctionAddress(IntPtr driver, string name, out IntPtr fn);

    [DllImport("ze_loader.dll", CallingConvention = CallingConvention.Cdecl)]
    static extern int zeDeviceGet(IntPtr driver, ref uint count, IntPtr[] devices);

    [DllImport("ze_loader.dll", CallingConvention = CallingConvention.Cdecl)]
    static extern int zeDeviceGetProperties(IntPtr device, ref ZeDeviceProperties props);

    public static string Run()
    {
        StringBuilder sb = new StringBuilder();
        try
        {
            uint st = (uint)zeInit(0);
            sb.AppendLine("zeInit=0x" + st.ToString("x"));
            if (st != 0)
            {
                sb.AppendLine("ERROR: zeInit failed");
                return sb.ToString();
            }

            uint nd = 0;
            zeDriverGet(ref nd, null);
            IntPtr[] drivers = new IntPtr[nd];
            if (nd > 0) zeDriverGet(ref nd, drivers);
            sb.AppendLine("drivers=" + nd);

            for (int di = 0; di < drivers.Length; di++)
            {
                IntPtr drv = drivers[di];
                uint ne = 0;
                zeDriverGetExtensionProperties(drv, ref ne, null);
                List<string> exts = new List<string>();
                bool hasGraphExt = false;
                uint extensionCount = ne;
                int extResult = 0;
                if (ne > 0)
                {
                    ZeDriverExtProps[] arr = new ZeDriverExtProps[ne];
                    extResult = zeDriverGetExtensionProperties(drv, ref ne, arr);
                    if (extResult == 0)
                    {
                        for (int i = 0; i < arr.Length; i++)
                        {
                            string nm = arr[i].name == null ? "" : arr[i].name;
                            if (nm.Length > 0) exts.Add(nm);
                        }
                    }
                }
                exts.Sort(StringComparer.Ordinal);
                string[] tokens = new string[] { "ZE_extension_graph", "ZE_extension_graph::" };
                for (int ti = 0; ti < tokens.Length; ti++)
                {
                    IntPtr fn = IntPtr.Zero;
                    if (zeDriverGetExtensionFunctionAddress(drv, tokens[ti], out fn) == 0 && fn != IntPtr.Zero)
                    {
                        hasGraphExt = true;
                        break;
                    }
                }
                sb.AppendLine("driver[" + di + "] extensions=" + extensionCount + " parsed=" + exts.Count + " ext_result=" + extResult + " graph_extension=" + hasGraphExt);
                StringBuilder sample = new StringBuilder();
                int lim = exts.Count < 12 ? exts.Count : 12;
                for (int i = 0; i < lim; i++)
                {
                    if (i > 0) sample.Append(",");
                    sample.Append(exts[i]);
                }
                sb.AppendLine("driver[" + di + "] sample=" + sample.ToString());

                uint ndv = 0;
                zeDeviceGet(drv, ref ndv, null);
                if (ndv > 0)
                {
                    IntPtr[] devs = new IntPtr[ndv];
                    zeDeviceGet(drv, ref ndv, devs);
                    for (int vi = 0; vi < devs.Length; vi++)
                    {
                        ZeDeviceProperties p = new ZeDeviceProperties();
                        p.stype = 3;
                        if (zeDeviceGetProperties(devs[vi], ref p) == 0)
                        {
                            sb.AppendLine(string.Format(
                                "device driver={0} vendor=0x{1:x} device=0x{2:x} name=\"{3}\"",
                                di, p.vendorId, p.deviceId, p.name == null ? "" : p.name));
                        }
                    }
                }
            }
            return sb.ToString();
        }
        catch (Exception ex)
        {
            sb.AppendLine("ERROR: " + ex.GetType().Name + ": " + ex.Message);
            return sb.ToString();
        }
    }
}
'@

try {
    Add-Type -TypeDefinition $cs -Language CSharp -ErrorAction Stop
    [NpuProbe]::Run()
} catch {
    Write-Output ("ADD_TYPE_ERROR: " + $_.Exception.Message)
}

Write-Output "=== Windows PnP / driver info ==="
try {
    $devs = Get-PnpDevice -PresentOnly -ErrorAction Stop | Where-Object {
        $_.FriendlyName -match 'AI Boost|\bNPU\b|Neural' -or $_.Class -eq 'ComputeAccelerator'
    }
    foreach ($d in $devs) {
        Write-Output ("pnp: " + $d.Status + " | " + $d.Class + " | " + $d.FriendlyName + " | " + $d.InstanceId)
        try {
            $ver = (Get-PnpDeviceProperty -InstanceId $d.InstanceId -KeyName 'DEVPKEY_Device_DriverVersion' -ErrorAction Stop).Data
            Write-Output ("  driver_version=" + $ver)
        } catch {}
    }
} catch {
    Write-Output ("PNP_QUERY_ERROR: " + $_.Exception.Message)
}

Write-Output "=== OS ==="
try {
    $os = Get-CimInstance Win32_OperatingSystem -ErrorAction Stop
    Write-Output ($os.Caption + " " + $os.Version + " " + $os.OSArchitecture)
}
catch { Write-Output ("OS_QUERY_ERROR: " + $_.Exception.Message) }