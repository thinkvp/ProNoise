#pragma once
// Premiere's GPU through its MediaCore GPU Device Suite (Windows). From
// OneEighty. Kept apart from ProNoise.cpp: the Premiere SDK's headers clash
// with the After Effects SDK's (PrSDKString), so only PremiereGpu.cpp includes them.

#include "gpu/GpuDenoise.h"

#include <memory>
#include <string>

namespace pn::premiere
{

// For pica_basicP->AcquireSuite(GpuDeviceSuiteName(), GpuDeviceSuiteVersion(), &suite).
const char* GpuDeviceSuiteName();
int GpuDeviceSuiteVersion();

struct GpuDeviceInfo
{
    int err = 0;          // suite error (0 = none)
    int framework = -1;   // PrGPUDeviceFramework (0 = CUDA)
    bool cuda = false;    // framework is CUDA
    bool meetsMinimum = false;
    void* context = nullptr; // CUcontext (null until Premiere has set up the device)
};

// Premiere's device 0 (the one it renders on).
GpuDeviceInfo DeviceInfo(const void* suite);

// The device as an engine's host device (pn::gpu::HostDevice): Premiere's
// context, exclusive access, device memory from Premiere.
std::unique_ptr<gpu::HostDevice> MakeHostDevice(const void* suite, void* context);

// The one engine in Premiere's context, for both ways into the plugin (the
// effect and the GPU filter): made on first use, made anew if Premiere
// replaces its context. `note` gets a line for the log when that happens.
gpu::Engine* EngineIn(const void* suite, void* context, std::string* note);
// That engine if it exists yet (never makes one).
gpu::Engine* EngineIfAny();

// GPU filter instances Premiere has made this session (CountGpuInstance: one more, returns the count).
int CountGpuInstance();
int GpuInstances();

// For the log: this process's GPU memory on the NVIDIA adapter and what
// Windows budgets it, "vram 6123 of 15200 MB".
std::string VramNote();

// While alive on a thread: the engine does not ask for exclusive access to
// the device there. For the GPU filter's calls, which Premiere makes with
// the access already held.
class HeldScope
{
public:
    HeldScope();
    ~HeldScope();

private:
    bool prev_;
};

// No start-up guard: the engine may start with Premiere's first frame. (One
// was here on 2 Dec 2026, 10 s from first sight of the context, on the belief
// that starting early made Premiere 26 render every third-party GPU effect in
// software. It did not: see the note on that drop in GpuFilter.cpp.)

} // namespace pn::premiere
