/*
    ProNoise: the effect (After Effects API, which Premiere hosts).

    Each frame is denoised from itself and its neighbours in time. The
    neighbours are checked out through the After Effects API (as OneEighty
    does) and everything is handed to the GPU engine (gpu/GpuDenoise.h), which
    in Premiere works inside Premiere's own CUDA context. There is no CPU
    version: without an NVIDIA GPU the effect passes its input through.

    Debug log: %TEMP%\ProNoise.log
*/

#include "ProNoise.h"
#include "PremiereGpu.h"
#include "gpu/GpuDenoise.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace
{

using pn::Log;
using Clock = std::chrono::steady_clock;

inline double MsSince(Clock::time_point t)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

bool Valid(const PF_LayerDef* w) { return w && w->data && w->width > 0 && w->height > 0; }
bool SameSize(const PF_LayerDef* a, const PF_LayerDef* b) { return a->width == b->width && a->height == b->height; }

// ----------------------------------------------------------- frame formats
// Premiere hands this effect 32-bit float or 8-bit B,G,R,A (declared in
// GlobalSetup), now and then 8-bit A,R,G,B (seen on checked-out frames by
// OneEighty); After Effects 8-bit A,R,G,B.
struct Format
{
    bool ok = true;
    bool isFloat = false, argb = false;
    unsigned fourcc = 0;
};

Format FormatOf(PF_InData* in_data, PF_LayerDef* world)
{
    Format f;
    if (in_data->appl_id != kAppID_Premiere || !in_data->pica_basicP)
    {
        f.argb = true;
        return f;
    }
    const void* p = nullptr;
    if (in_data->pica_basicP->AcquireSuite(kPFPixelFormatSuite, kPFPixelFormatSuiteVersion1, &p) == kSPNoError && p)
    {
        const PF_PixelFormatSuite1* pf = static_cast<const PF_PixelFormatSuite1*>(p);
        PrPixelFormat fmt = PrPixelFormat_BGRA_4444_8u;
        if (pf->GetPixelFormat && pf->GetPixelFormat(world, &fmt) == PF_Err_NONE)
        {
            f.fourcc = (unsigned)fmt;
            if (fmt == PrPixelFormat_BGRA_4444_32f)
                f.isFloat = true;
            else if (fmt == PrPixelFormat_ARGB_4444_8u)
                f.argb = true;
            else if (fmt != PrPixelFormat_BGRA_4444_8u)
                f.ok = false;
        }
        in_data->pica_basicP->ReleaseSuite(kPFPixelFormatSuite, kPFPixelFormatSuiteVersion1);
    }
    return f;
}

// Premiere's number for this instance of the effect (-1: unknown, e.g. in After Effects).
A_long InstanceId(PF_InData* in_data)
{
    A_long id = -1;
    if (in_data->appl_id != kAppID_Premiere || !in_data->pica_basicP)
        return id;
    const void* p = nullptr;
    if (in_data->pica_basicP->AcquireSuite(kPFUtilitySuite, kPFUtilitySuiteVersion, &p) == kSPNoError && p)
    {
        const PF_UtilitySuite* u = static_cast<const PF_UtilitySuite*>(p);
        A_long v = 0;
        if (u->GetFilterInstanceID && u->GetFilterInstanceID(in_data->effect_ref, &v) == PF_Err_NONE)
            id = v;
        in_data->pica_basicP->ReleaseSuite(kPFUtilitySuite, kPFUtilitySuiteVersion);
    }
    return id;
}

unsigned long long Mix(unsigned long long h, unsigned long long v)
{
    h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
    h *= 0xFF51AFD7ED558CCDull;
    h ^= h >> 33;
    return h;
}

// Names a frame of an effect instance for the engine (HostImage::id): the
// same frame gets the same number in every render, so a frame the engine
// still holds from a neighbouring render isn't uploaded again. 0 = no id.
unsigned long long FrameId(A_long instance, long long time, unsigned long long scale, int w, int h)
{
    if (instance < 0)
        return 0;
    unsigned long long x = 0x9E3779B97F4A7C15ull * ((unsigned long long)(unsigned)instance + 1);
    for (const unsigned long long v :
         {(unsigned long long)time, scale, (unsigned long long)(unsigned)w, (unsigned long long)(unsigned)h})
        x = Mix(x, v);
    return x | 1;
}

// ------------------------------------------------------------- PF commands
PF_Err About(PF_InData* in_data, PF_OutData* out_data, PF_ParamDef*[], PF_LayerDef*)
{
    PF_SPRINTF(out_data->return_msg, "%s v%d.%d.%d\r%s", PN_NAME, MAJOR_VERSION, MINOR_VERSION, BUG_VERSION,
               PN_DESCRIPTION);
    return PF_Err_NONE;
}

PF_Err GlobalSetup(PF_InData* in_data, PF_OutData* out_data, PF_ParamDef*[], PF_LayerDef*)
{
    out_data->my_version = PF_VERSION(MAJOR_VERSION, MINOR_VERSION, BUG_VERSION, STAGE_VERSION, BUILD_VERSION);
    out_data->out_flags = PF_OutFlag_WIDE_TIME_INPUT;
    out_data->out_flags2 = PF_OutFlag2_SUPPORTS_THREADED_RENDERING;
    // Premiere: formats in order of preference. 32-bit float keeps the clip in
    // Premiere's 32-bit pipeline (no 8-bit banding on log footage, values
    // above 1.0 kept); 8-bit B,G,R,A is Premiere's native 8-bit layout.
    if (in_data->appl_id == kAppID_Premiere && in_data->pica_basicP)
    {
        const void* p = nullptr;
        if (in_data->pica_basicP->AcquireSuite(kPFPixelFormatSuite, kPFPixelFormatSuiteVersion1, &p) == kSPNoError && p)
        {
            const PF_PixelFormatSuite1* pf = static_cast<const PF_PixelFormatSuite1*>(p);
            if (pf->AddSupportedPixelFormat)
            {
                pf->AddSupportedPixelFormat(in_data->effect_ref, PrPixelFormat_BGRA_4444_32f);
                pf->AddSupportedPixelFormat(in_data->effect_ref, PrPixelFormat_BGRA_4444_8u);
            }
            in_data->pica_basicP->ReleaseSuite(kPFPixelFormatSuite, kPFPixelFormatSuiteVersion1);
        }
        // Checked-out frames otherwise arrive as A,R,G,B while input and
        // output are B,G,R,A (the engine takes either, per frame).
        p = nullptr;
        if (in_data->pica_basicP->AcquireSuite(kPFUtilitySuite, kPFUtilitySuiteVersion, &p) == kSPNoError && p)
        {
            const PF_UtilitySuite* u = static_cast<const PF_UtilitySuite*>(p);
            if (u->EffectWantsCheckedOutFramesToMatchRenderPixelFormat)
                u->EffectWantsCheckedOutFramesToMatchRenderPixelFormat(in_data->effect_ref);
            in_data->pica_basicP->ReleaseSuite(kPFUtilitySuite, kPFUtilitySuiteVersion);
        }
    }
    Log("GlobalSetup appl_id=%c%c%c%c version=%d.%d.%d", (char)(in_data->appl_id >> 24), (char)(in_data->appl_id >> 16),
        (char)(in_data->appl_id >> 8), (char)in_data->appl_id, MAJOR_VERSION, MINOR_VERSION, BUG_VERSION);
    return PF_Err_NONE;
}

PF_Err ParamsSetup(PF_InData* in_data, PF_OutData* out_data, PF_ParamDef*[], PF_LayerDef*)
{
    PF_Err err = PF_Err_NONE;
    PF_ParamDef def;

    // (order must match the PN_* indices)
    // how much of the measured noise to take out, from neighbouring frames and within the frame;
    // 0 = the footage as it is; more removes more and softens fine texture
    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX("Strength", 0, 300, 0, 200, 100, PF_Precision_INTEGER, 0, 0, PN_STRENGTH_DISK_ID);

    // crisps up edges and texture the denoiser found (not the noise)
    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX("Sharpen", 0, 100, 0, 100, 0, PF_Precision_INTEGER, 0, 0, PN_SHARPEN_DISK_ID);

    AEFX_CLR_STRUCT(def);
    PF_ADD_TOPICX("Advanced", PF_ParamFlag_START_COLLAPSED, PN_ADV_START_DISK_ID);

    // the colour channels relative to Strength, both steps: higher averages colour from frames that
    // match less well and cleans more colour within the frame (kept where the brightness has detail)
    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX("Colour noise", 0, 400, 0, 300, PN_CHROMA_DEFAULT, PF_Precision_INTEGER, 0, 0, PN_CHROMA_DISK_ID);

    // the clean-up of the brightness within the frame by grain size, relative to Strength: fine grain /
    // mid / blotches (colour: Colour noise)
    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX("Fine grain", 0, 300, 0, 200, 100, PF_Precision_INTEGER, 0, 0, PN_FINE_DISK_ID);
    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX("Medium grain", 0, 300, 0, 200, 100, PF_Precision_INTEGER, 0, 0, PN_MEDIUM_DISK_ID);
    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX("Coarse grain", 0, 300, 0, 200, 100, PF_Precision_INTEGER, 0, 0, PN_COARSE_DISK_ID);

    // neighbouring frames used each side: more = cleaner and slower; 0 = this frame only
    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX("Frames each side", 0, PN_RADIUS_MAX, 0, PN_RADIUS_MAX, PN_RADIUS_DEFAULT,
                         PF_Precision_INTEGER, 0, 0, PN_RADIUS_DISK_ID);

    // how readily a neighbouring frame is used: higher = cleaner, more risk of trails on motion
    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX("Motion tolerance", 10, 300, 10, 300, 100, PF_Precision_INTEGER, 0, 0, PN_TEMPORAL_DISK_ID);

    // clean-up where neighbouring frames can't be used (a talking face, hair): higher = steadier, softer
    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX("Moving areas", 0, 200, 0, 200, 100, PF_Precision_INTEGER, 0, 0, PN_MOVING_DISK_ID);

    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX("Mix", 0, 100, 0, 100, 100, PF_Precision_INTEGER, 0, 0, PN_MIX_DISK_ID);

    AEFX_CLR_STRUCT(def);
    PF_ADD_POPUP("View", PN_VIEW_COUNT, PN_VIEW_RESULT, PN_VIEW_CHOICES, PN_VIEW_DISK_ID);

    AEFX_CLR_STRUCT(def);
    PF_ADD_CHECKBOXX("Write debug log", FALSE, 0, PN_LOG_DISK_ID);

    AEFX_CLR_STRUCT(def);
    PF_END_TOPIC(PN_ADV_END_DISK_ID);

    // opens the releases page in the browser; the row's name shows the installed version
    char versionName[32];
    PF_SPRINTF(versionName, "%s v%d.%d.%d", PN_NAME, MAJOR_VERSION, MINOR_VERSION, BUG_VERSION);
    PF_ADD_BUTTON(versionName, "Check for updates", 0, PF_ParamFlag_SUPERVISE, PN_UPDATES_DISK_ID);

    out_data->num_params = PN_NUM_PARAMS;
    return err;
}

PF_Err UserChangedParam(PF_InData*, PF_OutData*, PF_ParamDef*[], const PF_UserChangedParamExtra* extra)
{
    if (extra && extra->param_index == PN_UPDATES)
    {
        const HINSTANCE r = ShellExecuteA(nullptr, "open", PN_RELEASES_URL, nullptr, nullptr, SW_SHOWNORMAL);
        Log("Check for updates: opening %s (%s)", PN_RELEASES_URL, (INT_PTR)r > 32 ? "ok" : "failed");
    }
    return PF_Err_NONE;
}

// -------------------------------------------------------------- GPU engine
// In Premiere the engine works in Premiere's own CUDA context, through its
// MediaCore GPU Device Suite (see pn::gpu::HostDevice, and OneEighty, where
// this was learned: Premiere 26 renders third-party GPU effects on the CPU
// for the whole session if another CUDA context appears in the process before
// it has set them up). Only when Premiere turns out not to render on CUDA
// (software renderer, another GPU framework) does the effect make a context
// of its own, as it does in After Effects. Engines are never destroyed: they
// live until the process exits (no CUDA from static destructors).
std::mutex gEngineMutex;
const void* gPrGpuSuite = nullptr; // PrSDKGPUDeviceSuite, acquired once, kept for the session
bool gPrGpuSuiteTried = false;
bool gPrWaitLogged = false;
bool gPrSoftwareLogged = false;
bool gPrWaiting = false;
Clock::time_point gPrWaitSince;
pn::gpu::Engine* gOwnEngine = nullptr;
bool gOwnTried = false;
// How long Premiere gets to bring its CUDA context up before the effect
// concludes it isn't going to and makes its own.
constexpr auto kHostGpuPatience = std::chrono::seconds(8);

// nullptr with *wait set: Premiere's GPU isn't up yet, ask again shortly.
// nullptr without: no engine (no NVIDIA GPU, or it failed).
pn::gpu::Engine* GetEngine(PF_InData* in_data, bool* wait)
{
    *wait = false;
    std::lock_guard<std::mutex> lock(gEngineMutex);
    if (in_data->appl_id == kAppID_Premiere)
    {
        if (!gPrGpuSuiteTried)
        {
            gPrGpuSuiteTried = true;
            const void* p = nullptr;
            if (in_data->pica_basicP &&
                in_data->pica_basicP->AcquireSuite(pn::premiere::GpuDeviceSuiteName(),
                                                   pn::premiere::GpuDeviceSuiteVersion(), &p) == kSPNoError &&
                p)
                gPrGpuSuite = p;
            else
                Log("[gpu] Premiere's GPU Device Suite unavailable -> own CUDA context");
        }
        if (gPrGpuSuite && !gOwnTried)
        {
            const pn::premiere::GpuDeviceInfo info = pn::premiere::DeviceInfo(gPrGpuSuite);
            if (!info.err && info.cuda && info.context && info.meetsMinimum)
            {
                gPrWaiting = false;
                gPrWaitLogged = false;
                if (!gPrSoftwareLogged)
                {
                    // Premiere renders on CUDA and still came here: worth a line (the GPU filter should have had this)
                    gPrSoftwareLogged = true;
                    Log("[gpu] software render although Premiere's GPU is up (context %p, %d GPU filter instances so "
                        "far); %s",
                        info.context, pn::premiere::GpuInstances(), pn::premiere::VramNote().c_str());
                }
                // the one engine in Premiere's context, shared with the GPU filter
                // (failed on this context: none, without a context of our own beside Premiere's)
                std::string note;
                pn::gpu::Engine* engine = pn::premiere::EngineIn(gPrGpuSuite, info.context, &note);
                if (!note.empty())
                    Log("[gpu] engine %s; made by the software route; %s", note.c_str(),
                        pn::premiere::VramNote().c_str());
                return engine;
            }
            if (!gPrWaiting)
            {
                gPrWaiting = true;
                gPrWaitSince = Clock::now();
            }
            if (!gPrWaitLogged)
            {
                gPrWaitLogged = true;
                Log("[gpu] Premiere's GPU not ready (err=%d framework=%d context=%p min=%d): waiting for it", info.err,
                    info.framework, info.context, info.meetsMinimum ? 1 : 0);
            }
            if (Clock::now() - gPrWaitSince < kHostGpuPatience)
            {
                *wait = true;
                return nullptr;
            }
            Log("[gpu] Premiere has no CUDA context after %d s (software renderer?) -> own CUDA context",
                (int)kHostGpuPatience.count());
        }
    }
    if (!gOwnTried)
    {
        gOwnTried = true;
        std::string err;
        gOwnEngine = pn::gpu::Engine::Create(&err).release();
        if (gOwnEngine)
            Log("[gpu] engine ready (%s)", gOwnEngine->Describe().c_str());
        else
            Log("[gpu] engine unavailable (%s) -> frames pass through", err.c_str());
    }
    return gOwnEngine;
}

std::atomic<int> gErrorLines{0};

// ------------------------------------------------------------ frame pool
// Asking Premiere for a neighbouring frame (PF_CHECKOUT_PARAM) is what makes
// this route slow: 4-18 s per UHD frame for the four neighbours in the first
// run (2 Dec 2026), against 20-40 ms for the engine. But when it plays,
// Premiere renders a dozen consecutive frames at once on as many threads, and
// each of those calls is handed its own frame for nothing. So every call puts
// its frame here, waits a moment for the calls beside it to do the same, and
// only asks Premiere for neighbours when the pool has too few. A frame that
// has to be fetched is fetched once, however many calls want it.
// A pooled neighbour may be a few seconds old (an effect ahead of this one
// changed meanwhile): the temporal step only uses a neighbour where it
// matches the frame, so a stale one costs denoising, not correctness.
struct PoolKey
{
    A_long instance;
    long long t;
    unsigned long long scale;
    int w, h;
    bool isFloat, argb;
    auto Tie() const { return std::tie(instance, t, scale, w, h, isFloat, argb); }
    bool operator<(const PoolKey& o) const { return Tie() < o.Tie(); }
    bool operator==(const PoolKey& o) const { return Tie() == o.Tie(); }
};
struct PoolFrame
{
    PoolKey key;
    std::vector<unsigned char> px; // rows top-down, no padding
    size_t rowLen = 0;
    Clock::time_point at;
};
std::mutex gPoolMutex;
std::condition_variable gPoolCv;
std::deque<std::shared_ptr<PoolFrame>> gPool; // oldest first
size_t gPoolBytes = 0;
std::set<PoolKey> gInFlight; // being fetched from Premiere by some call
constexpr size_t kPoolBudget = (size_t)1536 << 20;
constexpr auto kPoolKeep = std::chrono::seconds(3);
constexpr auto kPoolWait = std::chrono::milliseconds(120); // for the calls beside this one to bring their frames

std::shared_ptr<PoolFrame> PoolFindLocked(const PoolKey& key)
{
    const auto now = Clock::now();
    for (auto it = gPool.rbegin(); it != gPool.rend(); ++it)
        if ((*it)->key == key && now - (*it)->at < kPoolKeep)
            return *it;
    return nullptr;
}

std::shared_ptr<PoolFrame> PoolPut(const PoolKey& key, const PF_LayerDef* w)
{
    auto f = std::make_shared<PoolFrame>();
    f->key = key;
    f->rowLen = (size_t)key.w * (key.isFloat ? 16 : 4);
    f->px.resize(f->rowLen * key.h);
    const unsigned char* src = reinterpret_cast<const unsigned char*>(w->data);
    for (int y = 0; y < key.h; ++y) // rowbytes < 0: the rows run bottom-up in memory
        std::memcpy(f->px.data() + (size_t)y * f->rowLen, src + (ptrdiff_t)y * w->rowbytes, f->rowLen);
    f->at = Clock::now();
    {
        std::lock_guard<std::mutex> lock(gPoolMutex);
        for (auto it = gPool.begin(); it != gPool.end();)
            if ((*it)->key == key || f->at - (*it)->at >= kPoolKeep)
            {
                gPoolBytes -= (*it)->px.size();
                it = gPool.erase(it);
            }
            else
                ++it;
        gPool.push_back(f);
        gPoolBytes += f->px.size();
        while (gPoolBytes > kPoolBudget && gPool.size() > 1)
        {
            gPoolBytes -= gPool.front()->px.size();
            gPool.pop_front();
        }
    }
    gPoolCv.notify_all();
    return f;
}

PF_Err Render(PF_InData* in_data, PF_OutData* out_data, PF_ParamDef* params[], PF_LayerDef* output)
{
    const auto tStart = Clock::now();
    PF_Err err = PF_Err_NONE, err2 = PF_Err_NONE;
    PF_LayerDef* curW = &params[PN_INPUT]->u.ld;
    if (!Valid(curW) || !SameSize(curW, output))
        return PF_COPY(curW, output, NULL, NULL);

    const bool log = params[PN_LOG]->u.bd.value != 0;
    const int radius = std::min(std::max((int)std::lround(params[PN_RADIUS]->u.fs_d.value), 0), PN_RADIUS_MAX);
    const double strength = params[PN_STRENGTH]->u.fs_d.value / 100.0;
    const int view = params[PN_VIEW]->u.pd.value;

    const Format fOut = FormatOf(in_data, output), fIn = FormatOf(in_data, curW);
    if (!fOut.ok || !fIn.ok)
    {
        if (gErrorLines.fetch_add(1) < 20)
            Log("unsupported pixel format (in %08x, out %08x) -> frame passes through", fIn.fourcc, fOut.fourcc);
        return PF_COPY(curW, output, NULL, NULL);
    }

    // The engine; at start-up Premiere's GPU may take a moment (a project
    // opening on a ProNoise clip): wait for it here rather than hand back a
    // frame with its noise.
    pn::gpu::Engine* engine = nullptr;
    for (int tries = 0;; ++tries)
    {
        bool wait = false;
        engine = GetEngine(in_data, &wait);
        if (engine || !wait || tries >= 250)
            break;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    if (!engine)
    {
        if (gErrorLines.fetch_add(1) < 20)
            Log("no GPU engine -> frame passes through");
        return PF_COPY(curW, output, NULL, NULL);
    }

    const A_long instance = InstanceId(in_data);
    const long long T = in_data->current_time, step = std::max<A_long>(1, in_data->time_step);
    const unsigned long long scale = in_data->time_scale;
    const int W = output->width, H = output->height;
    auto hostOf = [&](PF_LayerDef* w, const Format& f, long long t) {
        pn::gpu::HostImage h;
        h.data = w->data;
        h.rowBytes = (size_t)(ptrdiff_t)w->rowbytes; // negative for bottom-up frames
        h.width = w->width;
        h.height = w->height;
        h.isFloat = f.isFloat;
        h.argb = f.argb;
        h.id = FrameId(instance, t, scale, W, H);
        return h;
    };

    // The frame and its neighbours one timeline frame apart, in time order.
    // (Every checkout is checked in below, whatever happens in between.)
    PF_ParamDef fetched[2 * PN_RADIUS_MAX];
    int nFetched = 0, missing = 0, pooled = 0;
    struct Neighbour
    {
        long long t;
        pn::gpu::HostImage img;
    };
    Neighbour nbs[2 * PN_RADIUS_MAX];
    int nNb = 0;
    std::shared_ptr<PoolFrame> held[2 * PN_RADIUS_MAX]; // pooled frames in use by this call
    int nHeld = 0;
    auto keyOf = [&](long long t) { return PoolKey{instance, t, scale, W, H, fIn.isFloat, fIn.argb}; };
    auto usePooled = [&](const std::shared_ptr<PoolFrame>& f) {
        pn::gpu::HostImage h;
        h.data = f->px.data();
        h.rowBytes = f->rowLen;
        h.width = W;
        h.height = H;
        h.isFloat = fIn.isFloat;
        h.argb = fIn.argb;
        h.id = FrameId(instance, f->key.t, scale, W, H);
        held[nHeld++] = f;
        nbs[nNb++] = {f->key.t, h};
    };
    auto have = [&](long long t) {
        for (int i = 0; i < nNb; ++i)
            if (nbs[i].t == t)
                return true;
        return false;
    };
    const auto tFetch = Clock::now();
    if (radius > 0)
    {
        PoolPut(keyOf(T), curW); // for the calls beside this one
        {
            // wait a moment for theirs, then take what is there: nearest first, a little beyond the radius too
            std::unique_lock<std::mutex> lock(gPoolMutex);
            // (enough = as many as the call can use, from the same range it takes them from below:
            // when frames come one after another those are the frames before this one, already
            // here, and waiting for the ones after it cost 120 ms a frame)
            gPoolCv.wait_for(lock, kPoolWait, [&] {
                int have = 0;
                for (int d = 1; d <= radius + 2; ++d)
                    for (int sgn = -1; sgn <= 1; sgn += 2)
                        if (PoolFindLocked(keyOf(T + sgn * d * step)))
                            ++have;
                return have >= 2 * radius;
            });
            for (int d = 1; d <= radius + 2; ++d)
                for (int sgn = -1; sgn <= 1; sgn += 2)
                    if (nNb < 2 * radius)
                        if (auto f = PoolFindLocked(keyOf(T + sgn * d * step)))
                            usePooled(f);
        }
        pooled = nNb;
        // too few (a single frame, the start of playback): the neighbours from Premiere, each fetched by one call only
        const bool fetch = nNb < 2;
        for (int k = -radius; fetch && nNb < 2 * radius && k <= radius; ++k)
        {
            const long long t = T + k * step;
            if (k == 0 || have(t))
                continue;
            const PoolKey key = keyOf(t);
            std::shared_ptr<PoolFrame> f;
            {
                std::unique_lock<std::mutex> lock(gPoolMutex);
                const auto giveUp = Clock::now() + std::chrono::seconds(30);
                while (!(f = PoolFindLocked(key)) && gInFlight.count(key))
                    if (gPoolCv.wait_until(lock, giveUp) == std::cv_status::timeout)
                        break;
                if (!f)
                    gInFlight.insert(key);
            }
            if (f)
            {
                usePooled(f);
                ++pooled;
                continue;
            }
            PF_ParamDef* def = &fetched[nFetched++];
            AEFX_CLR_STRUCT(*def);
            const PF_Err e = PF_CHECKOUT_PARAM(in_data, PN_INPUT, (A_long)t, (A_long)step, (A_u_long)scale, def);
            PF_LayerDef* w = &def->u.ld;
            const Format fmt = !e && Valid(w) ? FormatOf(in_data, w) : Format();
            const bool good = !e && Valid(w) && SameSize(w, curW) && fmt.ok;
            if (good && fmt.isFloat == fIn.isFloat && fmt.argb == fIn.argb)
                usePooled(PoolPut(key, w)); // (wakes the calls waiting for this frame)
            else if (good)
                nbs[nNb++] = {t, hostOf(w, fmt, t)};
            else
                ++missing;
            {
                std::lock_guard<std::mutex> lock(gPoolMutex);
                gInFlight.erase(key);
            }
            gPoolCv.notify_all();
        }
    }
    // in time order around the frame
    std::sort(nbs, nbs + nNb, [](const Neighbour& a, const Neighbour& b) { return a.t < b.t; });
    // (each with its distance in frames: the engine's codec correction needs it)
    pn::gpu::HostImage imgs[2 * PN_RADIUS_MAX + 1];
    int n = 0, center = 0;
    auto put = [&](const Neighbour& nb) {
        imgs[n] = nb.img;
        imgs[n++].offset = (int)((nb.t - T) / step);
    };
    for (int i = 0; i < nNb; ++i)
        if (nbs[i].t < T)
            put(nbs[i]);
    center = n;
    imgs[n] = hostOf(curW, fIn, T);
    imgs[n++].offset = 0;
    for (int i = 0; i < nNb; ++i)
        if (nbs[i].t > T)
            put(nbs[i]);
    const double fetchMs = MsSince(tFetch);

    pn::gpu::Settings s;
    s.luma = (float)(strength * PN_STRENGTH_SCALE);
    s.chroma = (float)(s.luma * params[PN_CHROMA]->u.fs_d.value / 100.0);
    s.band[0] = PnBand(PN_FINE_BASE, params[PN_FINE]->u.fs_d.value);
    s.band[1] = PnBand(PN_MEDIUM_BASE, params[PN_MEDIUM]->u.fs_d.value);
    std::fill(s.band + 2, s.band + pn::gpu::kLevels, PnBand(PN_COARSE_BASE, params[PN_COARSE]->u.fs_d.value));
    s.sharpen = (float)(params[PN_SHARPEN]->u.fs_d.value / 100.0);
    s.useSpatial = strength > 0 || s.sharpen > 0;
    s.movingSpatial = PnMovingSpatial(params[PN_MOVING]->u.fs_d.value);
    s.movingCap = PnMovingCap(params[PN_MOVING]->u.fs_d.value);
    s.temporal = PnTemporal(params[PN_TEMPORAL]->u.fs_d.value);
    s.amount = (float)(params[PN_MIX]->u.fs_d.value / 100.0);
    s.view = view == PN_VIEW_SUPPORT ? 1 : view == PN_VIEW_REMOVED ? 2 : 0;
    s.profileKey = Mix(Mix((unsigned long long)(unsigned)(instance + 1), (unsigned long long)(unsigned)W),
                       (unsigned long long)(unsigned)H);
    pn::gpu::HostOutput ho;
    ho.data = output->data;
    ho.rowBytes = (size_t)(ptrdiff_t)output->rowbytes;
    ho.isFloat = fOut.isFloat;
    ho.argb = fOut.argb;

    pn::gpu::Stats st;
    std::string gerr;
    const bool ok = engine->Process(imgs, n, center, s, ho, &st, &gerr);
    if (!ok)
    {
        if (gErrorLines.fetch_add(1) < 20)
            Log("render failed (%s) -> frame passes through", gerr.c_str());
        ERR(PF_COPY(curW, output, NULL, NULL));
    }

    for (int i = 0; i < nFetched; ++i)
        ERR2(PF_CHECKIN_PARAM(in_data, &fetched[i]));

    if (log)
        Log("render t=%d/%u %dx%d %s ds=%d/%d quality=%d instance=%d | %d frames (%d pooled, %d fetched, %d missing) "
            "fetch=%.1fms | engine "
            "%.1fms (wait %.1f, upload %.1f x%d, motion %.1f, profile %.1f, temporal %.1f, spatial %.1f, download %.1f) "
            "support %.2f carry %.2f | total=%.1fms%s%s",
            in_data->current_time, in_data->time_scale, W, H, fOut.isFloat ? "32f" : fOut.argb ? "8u-argb" : "8u",
            (int)in_data->downsample_x.num, (int)in_data->downsample_x.den, (int)in_data->quality, (int)instance, n,
            pooled, nFetched, missing, fetchMs, st.totalMs, st.waitMs, st.uploadMs, st.framesUploaded, st.flowMs, st.profileMs,
            st.temporalMs, st.spatialMs, st.downloadMs, st.support, st.carry, MsSince(tStart), ok ? "" : " FAILED: ",
            gerr.c_str());
    return err ? err : err2;
}

} // namespace

extern "C" DllExport PF_Err PluginDataEntryFunction2(PF_PluginDataPtr inPtr, PF_PluginDataCB2 inPluginDataCallBackPtr,
                                                     SPBasicSuite* inSPBasicSuitePtr, const char* inHostName,
                                                     const char* inHostVersion)
{
    PF_Err result = PF_Err_INVALID_CALLBACK; // the macro below assigns to `result`
    result = PF_REGISTER_EFFECT_EXT2(inPtr, inPluginDataCallBackPtr, PN_NAME, PN_MATCH_NAME, PN_CATEGORY,
                                     AE_RESERVED_INFO, "EffectMain", "https://github.com/thinkvp");
    return result;
}

PF_Err EffectMain(PF_Cmd cmd, PF_InData* in_data, PF_OutData* out_data, PF_ParamDef* params[], PF_LayerDef* output,
                  void* extra)
{
    PF_Err err = PF_Err_NONE;
    try
    {
        switch (cmd)
        {
        case PF_Cmd_ABOUT: err = About(in_data, out_data, params, output); break;
        case PF_Cmd_GLOBAL_SETUP: err = GlobalSetup(in_data, out_data, params, output); break;
        case PF_Cmd_PARAMS_SETUP: err = ParamsSetup(in_data, out_data, params, output); break;
        case PF_Cmd_RENDER: err = Render(in_data, out_data, params, output); break;
        case PF_Cmd_USER_CHANGED_PARAM:
            err = UserChangedParam(in_data, out_data, params, static_cast<const PF_UserChangedParamExtra*>(extra));
            break;
        default: break;
        }
    }
    catch (PF_Err& thrown)
    {
        err = thrown; // never throw into the host
    }
    catch (...)
    {
        err = PF_Err_INTERNAL_STRUCT_DAMAGED;
    }
    return err;
}
