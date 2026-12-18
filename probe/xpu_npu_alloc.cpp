// 探针：给 PyTorch XPU 提供自定义 allocator，内存由 NPU 的 zeMemAllocHost 分配。
// 若 XPU kernel 能直接读写这些指针，说明 GPU/NPU 可共享 NPU 拥有的 DRAM 缓冲。
#include <windows.h>
#include <cstdint>
#include <cstdio>
#include <cstddef>

typedef uint32_t ze_result_t;
typedef void* ze_driver_handle_t;
typedef void* ze_device_handle_t;
typedef void* ze_context_handle_t;

struct ze_context_desc_t { uint32_t stype; void* pNext; uint32_t flags; };
struct ze_host_mem_alloc_desc_t { uint32_t stype; void* pNext; uint32_t flags; };
struct ze_device_properties_t {
    uint32_t stype; void* pNext;
    uint32_t type; uint32_t vendorId; uint32_t deviceId; uint32_t flags;
    uint32_t subdeviceId; uint32_t coreClockRate; uint64_t maxMemAllocSize;
    uint32_t maxHardwareContexts; uint32_t maxCommandQueuePriority;
    uint32_t numThreadsPerEU; uint32_t physicalEUSimdWidth;
    uint32_t numEUsPerSubslice; uint32_t numSubslicesPerSlice; uint32_t numSlices;
    uint64_t timerResolution; uint32_t timestampValidBits; uint32_t kernelTimestampValidBits;
    uint8_t uuid[16]; char name[256];
};

typedef ze_result_t (*PFN_zeInit)(uint32_t);
typedef ze_result_t (*PFN_zeDriverGet)(uint32_t*, ze_driver_handle_t*);
typedef ze_result_t (*PFN_zeDeviceGet)(ze_driver_handle_t, uint32_t*, ze_device_handle_t*);
typedef ze_result_t (*PFN_zeDeviceGetProperties)(ze_device_handle_t, ze_device_properties_t*);
typedef ze_result_t (*PFN_zeContextCreate)(ze_driver_handle_t, const ze_context_desc_t*, ze_context_handle_t*);
typedef ze_result_t (*PFN_zeMemAllocHost)(ze_context_handle_t, const ze_host_mem_alloc_desc_t*, size_t, size_t, void**);
typedef ze_result_t (*PFN_zeMemFree)(ze_context_handle_t, void*);

static ze_context_handle_t g_ctx = nullptr;
static PFN_zeMemFree g_free = nullptr;
static FILE* g_log = nullptr;

static void logmsg(const char* s) {
    if (!g_log) { g_log = _wfopen(L"E:\\Intel NPU推理后端自建\\artifacts\\layout\\_xpu_npu_alloc.log", L"a"); }
    if (g_log) { fprintf(g_log, "%s\n", s); fflush(g_log); }
}

static bool ensure_ctx() {
    if (g_ctx) return true;
    HMODULE h = LoadLibraryA("ze_loader.dll");
    if (!h) { logmsg("LoadLibrary ze_loader failed"); return false; }
    auto zeInit = (PFN_zeInit)GetProcAddress(h, "zeInit");
    auto zeDriverGet = (PFN_zeDriverGet)GetProcAddress(h, "zeDriverGet");
    auto zeDeviceGet = (PFN_zeDeviceGet)GetProcAddress(h, "zeDeviceGet");
    auto zeDeviceGetProperties = (PFN_zeDeviceGetProperties)GetProcAddress(h, "zeDeviceGetProperties");
    auto zeContextCreate = (PFN_zeContextCreate)GetProcAddress(h, "zeContextCreate");
    auto zeMemAllocHost = (PFN_zeMemAllocHost)GetProcAddress(h, "zeMemAllocHost");
    g_free = (PFN_zeMemFree)GetProcAddress(h, "zeMemFree");
    if (!zeInit || !zeDriverGet || !zeDeviceGet || !zeDeviceGetProperties || !zeContextCreate || !zeMemAllocHost || !g_free) {
        logmsg("missing ze symbols"); return false;
    }
    ze_result_t r = zeInit(0);
    uint32_t n = 0;
    zeDriverGet(&n, nullptr);
    if (!n) { logmsg("no ze drivers"); return false; }
    ze_driver_handle_t* drivers = new ze_driver_handle_t[n];
    zeDriverGet(&n, drivers);
    ze_driver_handle_t drv = nullptr; ze_device_handle_t dev = nullptr;
    for (uint32_t i = 0; i < n && !drv; ++i) {
        uint32_t dn = 0; zeDeviceGet(drivers[i], &dn, nullptr);
        ze_device_handle_t* devs = new ze_device_handle_t[dn];
        zeDeviceGet(drivers[i], &dn, devs);
        for (uint32_t j = 0; j < dn; ++j) {
            ze_device_properties_t p{}; p.stype = 0x3;
            if (zeDeviceGetProperties(devs[j], &p) == 0 && p.deviceId == 0x7D1D) {
                drv = drivers[i]; dev = devs[j]; break;
            }
        }
        delete[] devs;
    }
    delete[] drivers;
    if (!drv) { logmsg("NPU device 0x7D1D not found"); return false; }
    ze_context_desc_t cd{}; cd.stype = 0xD;
    r = zeContextCreate(drv, &cd, &g_ctx);
    if (r != 0) { char b[128]; sprintf(b, "zeContextCreate failed %u", r); logmsg(b); g_ctx = nullptr; return false; }
    logmsg("NPU context ready");
    return true;
}

extern "C" __declspec(dllexport) void* npu_alloc(size_t size, int device, void* queue) {
    (void)device; (void)queue;
    if (!ensure_ctx()) return nullptr;
    if (size == 0) size = 256;
    ze_host_mem_alloc_desc_t d{}; d.stype = 0x16;
    void* ptr = nullptr;
    // zeMemAllocHost symbol is local to ensure_ctx; fetch again cheaply
    static PFN_zeMemAllocHost alloc = nullptr;
    if (!alloc) {
        HMODULE h = GetModuleHandleA("ze_loader.dll");
        alloc = (PFN_zeMemAllocHost)GetProcAddress(h, "zeMemAllocHost");
    }
    ze_result_t r = alloc(g_ctx, &d, size, 64, &ptr);
    if (r != 0 || !ptr) {
        char b[128]; sprintf(b, "zeMemAllocHost size=%zu failed %u", size, r); logmsg(b);
        return nullptr;
    }
    return ptr;
}

extern "C" __declspec(dllexport) void npu_free(void* ptr, size_t size, int device, void* queue) {
    (void)size; (void)device; (void)queue;
    if (!ptr) return;
    if (g_free && g_ctx) g_free(g_ctx, ptr);
}