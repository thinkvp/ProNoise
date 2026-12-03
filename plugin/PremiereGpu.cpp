// See PremiereGpu.h. Premiere SDK headers only (sdk/premiere/Examples/Headers).

#include "PremiereGpu.h"

#ifdef NOMINMAX
    #undef NOMINMAX // the build defines it; PrSDKTypes.h defines it again
#endif
#include "PrSDKGPUDeviceSuite.h"

#include <dxgi1_4.h>

#include <atomic>
#include <cstdio>
#include <mutex>

namespace pn::premiere
{
namespace
{
constexpr csSDK_uint32 kDevice = 0;
thread_local bool tlHeld = false; // this thread is inside a GPU filter call: Premiere holds the device for it

class Device final : public gpu::HostDevice
{
public:
    Device(const PrSDKGPUDeviceSuite* s, void* ctx) : s_(s), ctx_(ctx) {}
    void* Context() override { return ctx_; }
    bool Acquire() override { return tlHeld || s_->AcquireExclusiveDeviceAccess(kDevice) == suiteError_NoError; }
    void Release() override
    {
        if (!tlHeld)
            s_->ReleaseExclusiveDeviceAccess(kDevice);
    }
    void* Allocate(size_t bytes) override
    {
        void* p = nullptr;
        return s_->AllocateDeviceMemory(kDevice, bytes, &p) == suiteError_NoError ? p : nullptr;
    }
    void Free(void* p) override { s_->FreeDeviceMemory(kDevice, p); }

private:
    const PrSDKGPUDeviceSuite* s_;
    void* ctx_;
};
} // namespace

const char* GpuDeviceSuiteName() { return kPrSDKGPUDeviceSuite; }
int GpuDeviceSuiteVersion() { return kPrSDKGPUDeviceSuiteVersion; }

GpuDeviceInfo DeviceInfo(const void* suite)
{
    GpuDeviceInfo r;
    PrGPUDeviceInfo info = {};
    r.err = (int)static_cast<const PrSDKGPUDeviceSuite*>(suite)->GetDeviceInfo(kPrSDKGPUDeviceSuiteVersion, kDevice,
                                                                                &info);
    if (r.err != suiteError_NoError)
        return r;
    r.framework = (int)info.outDeviceFramework;
    r.cuda = info.outDeviceFramework == PrGPUDeviceFramework_CUDA;
    r.meetsMinimum = info.outMeetsMinimumRequirementsForAcceleration != 0;
    r.context = info.outContextHandle;
    return r;
}

std::unique_ptr<gpu::HostDevice> MakeHostDevice(const void* suite, void* context)
{
    return std::make_unique<Device>(static_cast<const PrSDKGPUDeviceSuite*>(suite), context);
}

HeldScope::HeldScope() : prev_(tlHeld) { tlHeld = true; }
HeldScope::~HeldScope() { tlHeld = prev_; }

namespace
{
std::mutex gMutex;
bool gEngineTried = false;
void* gEngineContext = nullptr;
gpu::Engine* gEngine = nullptr; // never destroyed (no CUDA from static destructors)
std::atomic<int> gGpuInstances{0};
} // namespace

gpu::Engine* EngineIn(const void* suite, void* context, std::string* note)
{
    {
        std::lock_guard<std::mutex> lock(gMutex);
        if (gEngineTried && context == gEngineContext)
            return gEngine;
    }
    // First time, or Premiere replaced its context (an old engine's memory
    // went with the old one). The device first, then the lock, as in the
    // engine's calls: the GPU filter arrives holding the device.
    const PrSDKGPUDeviceSuite* s = static_cast<const PrSDKGPUDeviceSuite*>(suite);
    const bool mine = !tlHeld;
    if (mine && s->AcquireExclusiveDeviceAccess(kDevice) != suiteError_NoError)
        return nullptr;
    gpu::Engine* engine = nullptr;
    {
        HeldScope held;
        std::lock_guard<std::mutex> lock(gMutex);
        if (!gEngineTried || context != gEngineContext)
        {
            gEngineTried = true;
            gEngineContext = context;
            std::string err;
            gEngine = gpu::Engine::CreateOnHostDevice(MakeHostDevice(suite, context).release(), &err).release();
            if (note)
            {
                char ctx[40];
                snprintf(ctx, sizeof(ctx), ", context %p", context);
                *note = gEngine ? "ready in Premiere's context (" + gEngine->Describe() + ctx + ")"
                                : "unavailable in Premiere's context (" + err + ") -> frames pass through";
            }
        }
        engine = gEngine;
    }
    if (mine)
        s->ReleaseExclusiveDeviceAccess(kDevice);
    return engine;
}

gpu::Engine* EngineIfAny()
{
    std::lock_guard<std::mutex> lock(gMutex);
    return gEngine;
}

int CountGpuInstance() { return gGpuInstances.fetch_add(1) + 1; }
int GpuInstances() { return gGpuInstances.load(); }

std::string VramNote()
{
    // The NVIDIA adapter through DXGI: no CUDA call, any thread. Kept for the session.
    static std::once_flag once;
    static IDXGIAdapter3* adapter = nullptr;
    std::call_once(once, [] {
        IDXGIFactory1* f = nullptr;
        if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&f))) || !f)
            return;
        IDXGIAdapter1* a = nullptr;
        for (UINT i = 0; !adapter && f->EnumAdapters1(i, &a) != DXGI_ERROR_NOT_FOUND; ++i)
        {
            DXGI_ADAPTER_DESC1 d = {};
            if (SUCCEEDED(a->GetDesc1(&d)) && d.VendorId == 0x10DE)
                a->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&adapter));
            a->Release();
        }
        f->Release();
    });
    DXGI_QUERY_VIDEO_MEMORY_INFO m = {};
    if (!adapter || FAILED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &m)))
        return "vram ?";
    char buf[96];
    snprintf(buf, sizeof(buf), "vram %llu of %llu MB", (unsigned long long)(m.CurrentUsage >> 20),
             (unsigned long long)(m.Budget >> 20));
    return buf;
}

} // namespace pn::premiere
