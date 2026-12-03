// ProNoise in Premiere's GPU pipeline (PrGPUFilter, entry point xGPUFilterEntry).
//
// Why this exists (2 Dec 2026, first run in Premiere): as a plain After Effects
// API effect, ProNoise.cpp has to ask for every neighbouring frame with
// PF_CHECKOUT_PARAM, and Premiere took 4-18 s per UHD frame to hand them over
// (the engine itself: 20 ms). Here the frames arrive as GPU frames, in the
// CUDA context the engine works in: nothing is fetched through the software
// path, uploaded or downloaded.
//
// Neighbours. The engine keeps the frames it is handed
// (pn::gpu::HostImage::id), and a frame's neighbours are the ones it already
// has: when frames come one after another, the frames before it. Premiere is
// asked for neighbours (frame dependencies) only when the frames before a
// frame are neither held nor on their way (the first frame after a jump, a
// parked frame): once per run of frames, not per frame. Asking with every
// frame works too but costs: on opening a project Premiere asked for the
// dependencies of 31 frames at once (124 UHD 32f frames), and a frame with
// four neighbours from Premiere took 70 ms in the engine against 27 ms with
// its neighbours by id (2 Dec 2026). The result is written into the frame
// Premiere provides (in place), as the SDK's own effects and ProMatch do.
//
// The drop to software of 2 Dec 2026 (ProNoise and ProMatch red for the whole
// session, this filter's instance disposed 1-3 s after the project opened) was
// neither those dependency requests nor the engine starting early, as notes
// here once said. It was OneEighty in the project: when Premiere 26 loads an
// effect module that has no xGPUFilterEntry after start-up (a project using it
// opens, or it is applied), it renders every third-party GPU filter in
// software for the rest of the session. Two things to keep from that:
//  - This module must keep its xGPUFilterEntry, even if the GPU route were
//    ever switched off (then with a CreateInstance that fails).
//  - The first launch after an .aex changed hides the effect (Premiere rescans
//    the plugin at start-up): judge a build on the second launch.
//
// Premiere uses this entry when it renders on CUDA; otherwise (software
// renderer, After Effects) the effect in ProNoise.cpp renders.
//
// Premiere SDK headers only (they clash with the After Effects SDK's).

#include "PremiereGpu.h"
#include "ProNoiseParams.h"
#include "gpu/GpuDenoise.h"

#ifdef NOMINMAX
    #undef NOMINMAX // the build defines it; PrSDKTypes.h defines it again
#endif
#include "PrSDKGPUDeviceSuite.h"
#include "PrSDKGPUFilter.h"
#include "PrSDKPPix2Suite.h"
#include "PrSDKPPixSuite.h"
#include "PrSDKVideoSegmentSuite.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <mutex>
#include <string>
#include <unordered_map>

namespace
{
using pn::Log;
using Clock = std::chrono::steady_clock;

double Ms(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

std::mutex gSuiteMutex;
PrSDKGPUDeviceSuite* gEngineSuite = nullptr; // held for the session: the engine's device memory comes through it
std::atomic<int> gErrorLines{0};

struct Instance
{
    SPBasicSuite* basic = nullptr;
    PrSDKGPUDeviceSuite* gpu = nullptr;
    PrSDKPPixSuite* ppix = nullptr;
    PrSDKPPix2Suite* ppix2 = nullptr;
    PrSDKVideoSegmentSuite* seg = nullptr;
    csSDK_uint32 device = 0;
    csSDK_int32 node = 0;
    csSDK_int32 paramCount = 0;
    void* context = nullptr; // Premiere's CUDA context when last looked at
    int id = 0;              // counts up through the session: in the log, and part of every frame's id
    Clock::time_point made;
    int depQueries = 0, plansAsked = 0, plansHeld = 0, renders = 0, denoised = 0;
};

// ------------------------------------------------------------ frame notes
// What the filter knows about the frames of its clips, by frame id: a frame
// Premiere was told to bring or has asked about ("on its way", for a moment),
// and a frame the engine was handed. A frame's id holds the instance (Premiere
// makes a new one whenever something about the clip changes: old frames are
// then not used), its time in the sequence and the render size.
struct Note
{
    Clock::time_point at;  // when it was announced, or handed to the engine
    bool loaded = false;   // handed to the engine (else: on its way)
    bool planned = false;  // GetFrameDependencies was answered for this frame itself ...
    bool withDeps = false; // ... with its neighbours as dependencies
    int w = 0, h = 0;      // loaded: its size
};
std::mutex gNotesMutex;
std::unordered_map<unsigned long long, Note> gNotes;
constexpr auto kPending = std::chrono::milliseconds(1000); // how long an announced frame counts as on its way
constexpr auto kKeep = std::chrono::seconds(10);           // how long a frame the engine was handed is used

bool Usable(const Note& n, Clock::time_point now) { return now - n.at < (n.loaded ? Clock::duration(kKeep) : Clock::duration(kPending)); }

unsigned long long Mix(unsigned long long x)
{
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

unsigned long long FrameKey(const Instance& in, PrTime sequenceTime, const PrGPUFilterRenderParams* rp)
{
    unsigned long long k = Mix((unsigned long long)in.id);
    k = Mix(k ^ (unsigned long long)sequenceTime);
    k = Mix(k ^ (((unsigned long long)rp->inRenderWidth << 32) | rp->inRenderHeight));
    return k ? k : 1;
}

long long FrameNo(const PrGPUFilterRenderParams* rp)
{
    return rp->inRenderTicksPerFrame ? rp->inSequenceTime / rp->inRenderTicksPerFrame : 0;
}

// Node parameter index of an effect parameter. Premiere's node parameters
// leave out the input layer; whether the "Advanced" group markers are among
// them is decided from the count.
int NodeIndex(const Instance& in, int aeIndex)
{
    if (aeIndex <= PN_INPUT || aeIndex >= PN_NUM_PARAMS)
        return -1;
    if (in.paramCount >= PN_NUM_PARAMS - 1) // the markers are there
        return aeIndex - 1;
    if (aeIndex == PN_ADV_START || aeIndex == PN_ADV_END)
        return -1;
    return aeIndex - 1 - (aeIndex > PN_ADV_START ? 1 : 0); // (the end marker comes after the last one)
}

bool AsNumber(const PrParam& p, double* v)
{
    switch (p.mType)
    {
    case kPrParamType_Int8: *v = p.mInt8; return true;
    case kPrParamType_Int16: *v = p.mInt16; return true;
    case kPrParamType_Int32: *v = p.mInt32; return true;
    case kPrParamType_Int64: *v = (double)p.mInt64; return true;
    case kPrParamType_Float32: *v = p.mFloat32; return true;
    case kPrParamType_Float64: *v = p.mFloat64; return true;
    case kPrParamType_Bool: *v = p.mBool ? 1.0 : 0.0; return true;
    default: return false;
    }
}

double Num(const Instance& in, int aeIndex, PrTime t, double def)
{
    const int idx = NodeIndex(in, aeIndex);
    PrParam p = {};
    double v = def;
    if (idx < 0 || in.seg->GetParam(in.node, idx, t, &p) != suiteError_NoError || !AsNumber(p, &v))
        return def;
    return v;
}

int Radius(const Instance& in, PrTime t)
{
    return std::min(std::max((int)std::lround(Num(in, PN_RADIUS, t, PN_RADIUS_DEFAULT)), 0), PN_RADIUS_MAX);
}

void Destroy(Instance* in)
{
    if (in->gpu)
        in->basic->ReleaseSuite(kPrSDKGPUDeviceSuite, kPrSDKGPUDeviceSuiteVersion);
    if (in->ppix)
        in->basic->ReleaseSuite(kPrSDKPPixSuite, kPrSDKPPixSuiteVersion);
    if (in->ppix2)
        in->basic->ReleaseSuite(kPrSDKPPix2Suite, kPrSDKPPix2SuiteVersion);
    if (in->seg)
        in->basic->ReleaseSuite(kPrSDKVideoSegmentSuite, kPrSDKVideoSegmentSuiteVersion);
    delete in;
}

// --------------------------------------------------------------- callbacks
prSuiteError CreateInstance(PrGPUFilterInstance* io)
{
    Instance* in = new Instance;
    in->basic = io->piSuites->utilFuncs->getSPBasicSuite();
    in->device = io->inDeviceIndex;
    in->node = io->inNodeID;
    in->made = Clock::now();
    in->basic->AcquireSuite(kPrSDKGPUDeviceSuite, kPrSDKGPUDeviceSuiteVersion, (const void**)&in->gpu);
    in->basic->AcquireSuite(kPrSDKPPixSuite, kPrSDKPPixSuiteVersion, (const void**)&in->ppix);
    in->basic->AcquireSuite(kPrSDKPPix2Suite, kPrSDKPPix2SuiteVersion, (const void**)&in->ppix2);
    in->basic->AcquireSuite(kPrSDKVideoSegmentSuite, kPrSDKVideoSegmentSuiteVersion, (const void**)&in->seg);
    PrGPUDeviceInfo info = {};
    // (device 0 only: the one engine of the session works on it)
    const bool ok = in->gpu && in->ppix && in->ppix2 && in->seg && in->device == 0 &&
                    in->gpu->GetDeviceInfo(kPrSDKGPUDeviceSuiteVersion, in->device, &info) == suiteError_NoError &&
                    info.outDeviceFramework == PrGPUDeviceFramework_CUDA &&
                    info.outMeetsMinimumRequirementsForAcceleration;
    if (ok)
    {
        in->seg->GetParamCount(in->node, &in->paramCount);
        in->context = info.outContextHandle;
        std::lock_guard<std::mutex> lock(gSuiteMutex);
        if (!gEngineSuite)
            in->basic->AcquireSuite(kPrSDKGPUDeviceSuite, kPrSDKGPUDeviceSuiteVersion, (const void**)&gEngineSuite);
    }
    in->id = pn::premiere::CountGpuInstance();
    if (in->id <= 300)
    {
        std::string types;
        for (int i = 0; ok && i < in->paramCount && i < 16; ++i)
        {
            PrParam p = {};
            const prSuiteError e = in->seg->GetParam(in->node, i, 0, &p);
            double v = 0;
            char buf[64];
            if (e != suiteError_NoError)
                snprintf(buf, sizeof(buf), " %d:err", i);
            else if (AsNumber(p, &v))
                snprintf(buf, sizeof(buf), " %d:t%d=%g", i, (int)p.mType, v);
            else
                snprintf(buf, sizeof(buf), " %d:t%d", i, (int)p.mType);
            types += buf;
        }
        Log("[gpu filter] instance #%d: device %u framework %d min %d context %p node %d timeline %d suites %d%d%d%d -> "
            "%s; %s; %d params:%s",
            in->id, in->device, (int)info.outDeviceFramework, info.outMeetsMinimumRequirementsForAcceleration ? 1 : 0,
            info.outContextHandle, in->node, (int)io->inTimelineID, in->gpu ? 1 : 0, in->ppix ? 1 : 0, in->ppix2 ? 1 : 0,
            in->seg ? 1 : 0, ok ? "GPU render" : "REFUSED, software render", pn::premiere::VramNote().c_str(),
            in->paramCount, types.c_str());
    }
    if (!ok)
    {
        // not Premiere on CUDA: an error here makes Premiere render this effect in software (ProNoise.cpp)
        Destroy(in);
        return suiteError_Fail;
    }
    io->ioPrivatePluginData = in;
    io->outIsRealtime = kPrTrue;
    return suiteError_NoError;
}

prSuiteError DisposeInstance(PrGPUFilterInstance* io)
{
    if (Instance* in = static_cast<Instance*>(io->ioPrivatePluginData))
    {
        if (in->id <= 300)
            Log("[gpu filter] instance #%d gone after %.1f s: %d dependency queries (%d frames answered with "
                "neighbours, %d without), %d renders (%d denoised); %s",
                in->id, Ms(in->made, Clock::now()) / 1000.0, in->depQueries, in->plansAsked, in->plansHeld, in->renders,
                in->denoised, pn::premiere::VramNote().c_str());
        Destroy(in);
    }
    io->ioPrivatePluginData = nullptr;
    return suiteError_NoError;
}

// Whether this frame's neighbours have to come from Premiere: not while the
// frames before it are held by the engine or on their way to it.
bool AskForNeighbours(Instance* in, const PrGPUFilterRenderParams* rp, int r)
{
    const PrTime step = rp->inRenderTicksPerFrame;
    if (step <= 0)
        return false;
    const auto now = Clock::now();
    const unsigned long long self = FrameKey(*in, rp->inSequenceTime, rp);
    struct Held
    {
        unsigned long long id;
        int w, h;
    } held[PN_RADIUS_MAX];
    int nHeld = 0;
    bool before = true; // the r frames before this one are there or coming
    {
        std::lock_guard<std::mutex> lock(gNotesMutex);
        const auto it = gNotes.find(self);
        if (it != gNotes.end() && it->second.planned && !it->second.loaded && now - it->second.at < kPending)
            return it->second.withDeps; // asked again before it was rendered: the same answer
        for (int k = 1; k <= r && before; ++k)
        {
            const auto n = gNotes.find(FrameKey(*in, rp->inSequenceTime - (PrTime)k * step, rp));
            if (n == gNotes.end() || !Usable(n->second, now))
                before = false;
            else if (n->second.loaded)
                held[nHeld++] = {n->first, n->second.w, n->second.h};
        }
    }
    if (before && nHeld)
    {
        pn::gpu::Engine* engine = pn::premiere::EngineIfAny();
        for (int i = 0; i < nHeld && before; ++i)
            before = engine && engine->Holds(held[i].id, held[i].w, held[i].h);
    }
    const bool ask = !before;
    {
        std::lock_guard<std::mutex> lock(gNotesMutex);
        if (gNotes.size() > 2048)
            for (auto it = gNotes.begin(); it != gNotes.end();)
                it = now - it->second.at > kKeep ? gNotes.erase(it) : std::next(it);
        Note& n = gNotes[self];
        n.at = now;
        n.loaded = false;
        n.planned = true;
        n.withDeps = ask;
        for (int k = -r; ask && k <= r; ++k)
        {
            if (k == 0)
                continue;
            Note& d = gNotes[FrameKey(*in, rp->inSequenceTime + (PrTime)k * step, rp)];
            if (!d.loaded || now - d.at >= kKeep)
            {
                d = Note();
                d.at = now; // on its way, as a dependency of this frame
            }
        }
    }
    return ask;
}

// The neighbouring frames, as dependencies on the track's input at other
// times: query 0 .. 2r-1 = offsets -r .. -1, +1 .. +r (Render gets them in
// this order after the frame itself). The index is incremented while more
// follow, which is how the host learns to ask again.
prSuiteError GetFrameDependencies(PrGPUFilterInstance* io, const PrGPUFilterRenderParams* rp, csSDK_int32* ioQueryIndex,
                                  PrGPUFilterFrameDependency* out)
{
    Instance* in = static_cast<Instance*>(io->ioPrivatePluginData);
    const int r = Radius(*in, rp->inClipTime);
    const int q = *ioQueryIndex;
    ++in->depQueries;
    if (q < 0 || q >= 2 * r)
        return suiteError_NotImplemented;
    if (q == 0)
    {
        const bool ask = AskForNeighbours(in, rp, r);
        const int nth = ask ? ++in->plansAsked : ++in->plansHeld;
        if (in->id <= 300 && in->plansAsked + in->plansHeld <= 12)
            Log("[gpu filter] instance #%d frame %lld (quality %d, %ux%u): %s", in->id, FrameNo(rp), (int)rp->inQuality,
                rp->inRenderWidth, rp->inRenderHeight,
                ask ? "asks Premiere for its neighbours" : "neighbours from the frames the engine holds");
        (void)nth;
        if (!ask)
            return suiteError_NotImplemented;
    }
    const int offset = q < r ? q - r : q - r + 1;
    out->outDependencyType = PrGPUDependency_InputFrame;
    out->outTrackID = 0;
    out->outSequenceTime = rp->inSequenceTime + (PrTime)offset * rp->inRenderTicksPerFrame;
    if (q + 1 < 2 * r)
        *ioQueryIndex = q + 1;
    return suiteError_NoError;
}

prSuiteError Precompute(PrGPUFilterInstance*, const PrGPUFilterRenderParams*, csSDK_int32, PPixHand)
{
    return suiteError_NotImplemented;
}

struct FrameInfo
{
    void* data = nullptr;
    csSDK_int32 rowBytes = 0;
    PrPixelFormat format = PrPixelFormat_Invalid;
    int w = 0, h = 0;
};

bool Describe(const Instance& in, PPixHand f, FrameInfo* fi)
{
    if (!f)
        return false;
    prRect b = {};
    if (in.gpu->GetGPUPPixData(f, &fi->data) != suiteError_NoError || !fi->data ||
        in.ppix->GetRowBytes(f, &fi->rowBytes) != suiteError_NoError ||
        in.ppix->GetPixelFormat(f, &fi->format) != suiteError_NoError ||
        in.ppix->GetBounds(f, &b) != suiteError_NoError)
        return false;
    fi->w = b.right - b.left;
    fi->h = b.bottom - b.top;
    return fi->rowBytes > 0 &&
           (fi->format == PrPixelFormat_GPU_BGRA_4444_16f || fi->format == PrPixelFormat_GPU_BGRA_4444_32f);
}

// On entry *outFrame holds the frame itself (an effect may work in place):
// left alone, the frame passes through unchanged. That is what every failure does.
prSuiteError Render(PrGPUFilterInstance* io, const PrGPUFilterRenderParams* rp, const PPixHand* inFrames,
                    csSDK_size_t inFrameCount, PPixHand* outFrame)
{
    const auto tStart = Clock::now();
    Instance* in = static_cast<Instance*>(io->ioPrivatePluginData);
    const PrTime t = rp->inClipTime;
    const bool logOn = Num(*in, PN_LOG, t, 0) != 0;
    const long long frameNo = FrameNo(rp);
    auto fail = [&](const char* what) {
        if (logOn || gErrorLines.fetch_add(1) < 20)
            Log("[gpu filter] instance #%d frame %lld passes through: %s", in->id, frameNo, what);
        return suiteError_NoError;
    };
    ++in->renders;
    if (inFrameCount < 1 || !inFrames[0])
    {
        if (gErrorLines.fetch_add(1) < 50)
            Log("[gpu filter] instance #%d frame %lld: Premiere gave no frame (%d frames)", in->id, frameNo,
                (int)inFrameCount);
        return suiteError_Fail;
    }

    FrameInfo cur;
    if (!Describe(*in, inFrames[0], &cur))
        return fail("frame not readable as a 16f / 32f GPU frame");
    if (cur.w < 16 || cur.h < 16)
        return fail("frame too small");
    const bool half = cur.format == PrPixelFormat_GPU_BGRA_4444_16f;

    PrGPUDeviceInfo info = {};
    if (in->gpu->GetDeviceInfo(kPrSDKGPUDeviceSuiteVersion, in->device, &info) != suiteError_NoError ||
        info.outDeviceFramework != PrGPUDeviceFramework_CUDA || !info.outContextHandle)
        return fail("Premiere's device is not CUDA");
    in->context = info.outContextHandle;

    // Where the result goes: the frame Premiere provides (the frame itself:
    // in place), else a frame of our own.
    FrameInfo dst;
    PPixHand own = nullptr;
    const bool given = *outFrame && Describe(*in, *outFrame, &dst) && dst.w == cur.w && dst.h == cur.h &&
                       dst.format == cur.format;
    if (!given)
    {
        csSDK_uint32 parNum = 1, parDen = 1;
        in->ppix->GetPixelAspectRatio(inFrames[0], &parNum, &parDen);
        prFieldType field = prFieldsNone;
        in->ppix2->GetFieldOrder(inFrames[0], &field);
        if (in->gpu->CreateGPUPPix(in->device, cur.format, cur.w, cur.h, (int)parNum, (int)parDen, field, &own) !=
                suiteError_NoError ||
            !own)
            return fail("no GPU frame for the result");
        if (!Describe(*in, own, &dst) || dst.w != cur.w || dst.h != cur.h)
        {
            in->ppix->Dispose(own);
            return fail("result frame not usable");
        }
    }
    auto failOwn = [&](const char* what) {
        if (own)
            in->ppix->Dispose(own);
        return fail(what);
    };

    // Premiere holds the device for this call: the engine must not ask for it.
    pn::premiere::HeldScope deviceHeld;
    std::string note;
    pn::gpu::Engine* engine = pn::premiere::EngineIn(gEngineSuite, info.outContextHandle, &note);
    if (!note.empty())
        Log("[gpu] engine %s; made by the GPU filter; %s", note.c_str(), pn::premiere::VramNote().c_str());
    if (!engine)
        return failOwn("no engine");

    // The frame and its neighbours, each under its id: handed over by Premiere
    // as dependencies (the engine keeps them for the frames that follow), or
    // named by id from what the engine was handed before - nearest first, up to
    // 2r of them: before the frame up to 2r frames away, after it up to r.
    const int r = Radius(*in, t);
    const int deps = (int)inFrameCount - 1;
    const PrTime step = rp->inRenderTicksPerFrame;
    struct Item
    {
        int offset;
        pn::gpu::HostImage img;
    };
    Item items[pn::gpu::kMaxNeighbours + 1];
    int n = 0, handed = 0, missing = 0, named = 0;
    auto add = [&](const FrameInfo* fi, int offset) {
        pn::gpu::HostImage h;
        h.width = cur.w;
        h.height = cur.h;
        h.isFloat = !half;
        h.isHalf = half;
        h.onDevice = true;
        h.id = FrameKey(*in, rp->inSequenceTime + (PrTime)offset * step, rp);
        h.offset = offset;
        if (fi)
        {
            h.data = fi->data;
            h.rowBytes = (size_t)fi->rowBytes;
        }
        items[n].offset = offset;
        items[n++].img = h;
    };
    add(&cur, 0);
    if (r > 0 && deps == 2 * r)
    {
        for (int j = 0; j < 2 * r; ++j)
        {
            FrameInfo fi;
            if (Describe(*in, inFrames[1 + j], &fi) && fi.w == cur.w && fi.h == cur.h && fi.format == cur.format &&
                fi.data != cur.data && fi.data != dst.data)
            {
                add(&fi, j < r ? j - r : j - r + 1);
                ++handed;
            }
            else
                ++missing;
        }
    }
    else if (r > 0 && step > 0)
    {
        const auto now = Clock::now();
        std::lock_guard<std::mutex> lock(gNotesMutex);
        for (int d = 1; d <= 2 * r; ++d)
            for (int sgn = -1; sgn <= 1; sgn += 2)
            {
                if (named >= 2 * r || named >= pn::gpu::kMaxNeighbours || (sgn > 0 && d > r))
                    continue;
                const auto it = gNotes.find(FrameKey(*in, rp->inSequenceTime + (PrTime)(sgn * d) * step, rp));
                if (it != gNotes.end() && it->second.loaded && now - it->second.at < kKeep && it->second.w == cur.w &&
                    it->second.h == cur.h)
                {
                    add(nullptr, sgn * d);
                    ++named;
                }
            }
    }
    std::sort(items, items + n, [](const Item& a, const Item& b) { return a.offset < b.offset; });
    pn::gpu::HostImage imgs[pn::gpu::kMaxNeighbours + 1];
    int center = 0;
    for (int i = 0; i < n; ++i)
    {
        imgs[i] = items[i].img;
        if (items[i].offset == 0)
            center = i;
    }

    const double strength = std::max(Num(*in, PN_STRENGTH, t, 100.0), 0.0) / 100.0;
    // popups are 0-based among Premiere's node parameters (1-based in the effect API)
    const int view = (int)std::lround(Num(*in, PN_VIEW, t, 0)) + 1;
    pn::gpu::Settings s;
    s.luma = (float)(strength * PN_STRENGTH_SCALE);
    s.chroma = (float)(s.luma * std::max(Num(*in, PN_CHROMA, t, (double)PN_CHROMA_DEFAULT), 0.0) / 100.0);
    s.band[0] = PnBand(PN_FINE_BASE, Num(*in, PN_FINE, t, 100.0));
    s.band[1] = PnBand(PN_MEDIUM_BASE, Num(*in, PN_MEDIUM, t, 100.0));
    std::fill(s.band + 2, s.band + pn::gpu::kLevels, PnBand(PN_COARSE_BASE, Num(*in, PN_COARSE, t, 100.0)));
    s.sharpen = (float)(std::max(Num(*in, PN_SHARPEN, t, 0.0), 0.0) / 100.0);
    s.temporal = PnTemporal(Num(*in, PN_TEMPORAL, t, 100.0));
    s.amount = (float)(Num(*in, PN_MIX, t, 100.0) / 100.0);
    s.view = view == PN_VIEW_SUPPORT ? 1 : view == PN_VIEW_REMOVED ? 2 : 0;
    s.useTemporal = r > 0;
    s.useSpatial = strength > 0 || s.sharpen > 0;
    s.movingSpatial = PnMovingSpatial(std::max(Num(*in, PN_MOVING, t, 100.0), 0.0));
    s.movingCap = PnMovingCap(std::max(Num(*in, PN_MOVING, t, 100.0), 0.0));
    s.profileKey = 0x8000000000000000ull ^ ((unsigned long long)(unsigned)in->node << 32) ^
                   ((unsigned long long)cur.w << 16) ^ (unsigned long long)cur.h;

    pn::gpu::HostOutput ho;
    ho.data = dst.data;
    ho.rowBytes = (size_t)dst.rowBytes;
    ho.isFloat = !half;
    ho.isHalf = half;
    ho.onDevice = true;
    pn::gpu::Stats st;
    std::string err;
    if (!engine->Process(imgs, n, center, s, ho, &st, &err))
        return failOwn(err.c_str());
    if (own)
        *outFrame = own;
    ++in->denoised;
    {
        // what the engine now holds
        const auto now = Clock::now();
        std::lock_guard<std::mutex> lock(gNotesMutex);
        for (int i = 0; i < n; ++i)
            if (imgs[i].data)
            {
                Note& nt = gNotes[imgs[i].id];
                nt.at = now;
                nt.loaded = true;
                nt.w = cur.w;
                nt.h = cur.h;
            }
    }
    if (logOn)
    {
        // measured luma noise, in 8-bit levels
        const pn::gpu::Profile prof = engine->GetProfile(s.profileKey);
        float noise = 0;
        for (int bin = 0; bin < pn::gpu::kBins; ++bin)
            noise += prof.total[0][bin] * (255.0f / pn::gpu::kBins);
        Log("gpu render #%d frame %lld %dx%d %s ds=%.2f quality=%d %s | %d frames used: %d from Premiere (%d missing), "
            "%d of %d by id | engine %.1fms (wait %.1f, motion %.1f, profile %.1f, temporal %.1f, spatial %.1f) support "
            "%.2f noise %.2f carry %.2f diff %.2f..%.2f | %s | total=%.1fms",
            in->id, frameNo, cur.w, cur.h, half ? "16f" : "32f", rp->inDownsampleFactorX, (int)rp->inQuality,
            own ? "own frame" : dst.data == cur.data ? "in place" : "Premiere's frame", st.framesUsed, handed, missing,
            st.framesHeld, named, st.totalMs, st.uploadMs, st.flowMs, st.profileMs, st.temporalMs, st.spatialMs,
            st.support, noise, st.carry, st.diffMin, st.diffMax, pn::premiere::VramNote().c_str(), Ms(tStart, Clock::now()));
    }
    return suiteError_NoError;
}
} // namespace

extern "C" __declspec(dllexport) prSuiteError xGPUFilterEntry(csSDK_uint32 /*inHostInterfaceVersion*/,
                                                              csSDK_int32* /*ioIndex*/, prBool inStartup,
                                                              piSuitesPtr /*piSuites*/, PrGPUFilter* outFilter,
                                                              PrGPUFilterInfo* outFilterInfo)
{
    if (inStartup)
    {
        outFilter->CreateInstance = CreateInstance;
        outFilter->DisposeInstance = DisposeInstance;
        outFilter->GetFrameDependencies = GetFrameDependencies;
        outFilter->Precompute = Precompute;
        outFilter->Render = Render;
        // no match name: the effect of this module's PiPL (ProNoise.cpp)
        outFilterInfo->outMatchName = PrSDKString();
        outFilterInfo->outInterfaceVersion = PrSDKGPUFilterInterfaceVersion;
        Log("[gpu filter] registered with Premiere");
    }
    return suiteError_NoError;
}
