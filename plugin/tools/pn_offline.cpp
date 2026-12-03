// Offline test tool: raw B,G,R,A frames in, denoised frames out, through the
// same engine the plugin will use.
//
//   pn_offline in.bgra W H out.bgra [options]
//     -r N          neighbours each side (default 2, 0..3)
//     -luma X       strength, luma: temporal and spatial (default 1; the effect's Strength 100 = PN_STRENGTH_SCALE)
//     -chroma X     strength, chroma (default 1)
//     -fine X / -medium X / -coarse X   spatial step per pyramid level (levels 0 / 1 / 2 and up; default 1)
//     -bandchroma   -fine / -medium / -coarse on the chroma too (before 3 Dec 2026; now luma only)
//     -guide X      chroma kept at least X x how clearly the luma is signal (default 1; 0 = off, before 3 Dec 2026)
//     -sharpen X   extra gain on clear luma detail (default 0; the effect's 100 = 1)
//     -temporal X   temporal tolerance (default 1)
//     -beta X       Wiener over-subtraction (default 1)
//     -amount X     blend over the original (default 1)
//     -notemporal / -nospatial
//     -flow N       motion analysis width (default 960)
//     -preset N     DIS preset 0..2 (default 2)
//     -refine       motion-boundary clean-up
//     -view N       0 result, 1 temporal support, 2 removed noise x4
//     -rate X       profile follow rate (default 0.25; 1 = each frame on its own)
//     -median       noise from the median of the frame differences (the estimate before 3 Dec 2026)
//     -nocarry      no correction for noise the codec carries from frame to frame
//     -indepshare   the temporal step's noise left as if the frames' noise were independent (before 3 Dec 2026)
//     -moving X     spatial strength where no neighbour was used, x luma / chroma (default 1; the effect's Moving areas 100 = 3)
//     -movingcap X  ... never above X x luma / chroma of the measured noise (default 0 = no cap; the effect's 100 = 2)
//     -shareradius N   smooth the temporal share over (2N+1)^2 before the spatial step (default by width; 0 = off)
//     -levels N     pyramid levels (default by frame size: 5 at 1080p, 6 at UHD; 4 before 3 Dec 2026)
//     -float        frames are 4 x float32 instead of 4 x 8-bit
//     -16           frames are 4 x 16-bit (ffmpeg bgra64le; for 10-bit footage), processed in float
//     -first N -count N   part of the file
//     -quiet        no per-frame lines
//     -flip         hand the input frames to the engine with their rows bottom-up, as Premiere
//                   can (a test of that path: the output must not change)
//     -device       hand the frames over as float frames already on the GPU, and take the result
//                   there, as Premiere's GPU pipeline does (a test of that path)
//     -half         with -device: half float frames (Premiere's usual GPU format)
//     -history      with -device: as the Premiere GPU filter works. Only the first frame comes with
//                   its neighbours; every later one comes alone, names its neighbours by id (those
//                   the engine has seen: mostly the frames before it) and is denoised in place
//
// Make the input with e.g.
//   ffmpeg -i clip.mp4 -f rawvideo -pix_fmt bgra in.bgra

#include "../gpu/GpuDenoise.h"

#include <cuda.h>
#include <immintrin.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

using namespace pn::gpu;

namespace
{
// -device: a CUDA context of the tool's, standing in for Premiere's
struct ToolDevice final : HostDevice
{
    CUcontext ctx = nullptr;
    void* Context() override { return ctx; }
    bool Acquire() override { return true; }
    void Release() override {}
    void* Allocate(size_t bytes) override
    {
        CUdeviceptr p = 0;
        return cuMemAlloc(&p, bytes) == CUDA_SUCCESS ? reinterpret_cast<void*>(p) : nullptr;
    }
    void Free(void* p) override { cuMemFree(reinterpret_cast<CUdeviceptr>(p)); }
};
} // namespace

int main(int argc, char** argv)
{
    if (argc < 5)
    {
        std::fprintf(stderr, "usage: pn_offline in.bgra W H out.bgra [options] (see the top of pn_offline.cpp)\n");
        return 2;
    }
    const char* inPath = argv[1];
    const int W = std::atoi(argv[2]), H = std::atoi(argv[3]);
    const char* outPath = argv[4];
    Settings s;
    int radius = 2, first = 0, count = -1;
    bool isFloat = false, is16 = false, quiet = false, flip = false, device = false, half = false, history = false;
    for (int i = 5; i < argc; ++i)
    {
        const std::string a = argv[i];
        auto next = [&]() -> double { return i + 1 < argc ? std::atof(argv[++i]) : 0.0; };
        if (a == "-r")
            radius = (int)next();
        else if (a == "-luma")
            s.luma = (float)next();
        else if (a == "-chroma")
            s.chroma = (float)next();
        else if (a == "-temporal")
            s.temporal = (float)next();
        else if (a == "-beta")
            s.beta = (float)next();
        else if (a == "-amount")
            s.amount = (float)next();
        else if (a == "-notemporal")
            s.useTemporal = false;
        else if (a == "-nospatial")
            s.useSpatial = false;
        else if (a == "-flow")
            s.flowWidth = (int)next();
        else if (a == "-preset")
            s.flowPreset = (int)next();
        else if (a == "-refine")
            s.refineEdges = true;
        else if (a == "-view")
            s.view = (int)next();
        else if (a == "-rate")
            s.profileRate = (float)next();
        else if (a == "-fine")
            s.band[0] = (float)next();
        else if (a == "-medium")
            s.band[1] = (float)next();
        else if (a == "-coarse")
            std::fill(s.band + 2, s.band + kLevels, (float)next());
        else if (a == "-sharpen")
            s.sharpen = (float)next();
        else if (a == "-moving")
            s.movingSpatial = (float)next();
        else if (a == "-movingcap")
            s.movingCap = (float)next();
        else if (a == "-shareradius")
            s.shareRadius = (int)next();
        else if (a == "-levels")
            s.levels = (int)next();
        else if (a == "-bandchroma")
            s.bandChroma = true;
        else if (a == "-guide")
            s.chromaGuide = (float)next();
        else if (a == "-indepshare")
            s.carryShare = false;
        else if (a == "-median")
            s.rmsEstimate = false;
        else if (a == "-nocarry")
            s.carryCorrection = false;
        else if (a == "-float")
            isFloat = true;
        else if (a == "-16")
            is16 = isFloat = true; // 16-bit in the file, float in the engine
        else if (a == "-first")
            first = (int)next();
        else if (a == "-count")
            count = (int)next();
        else if (a == "-quiet")
            quiet = true;
        else if (a == "-flip")
            flip = true;
        else if (a == "-device")
            device = true;
        else if (a == "-half")
            half = true;
        else if (a == "-history")
            history = true;
        else
        {
            std::fprintf(stderr, "unknown option %s\n", a.c_str());
            return 2;
        }
    }
    radius = std::min(std::max(radius, 0), kMaxNeighbours / 2);
    if (W < 16 || H < 16)
    {
        std::fprintf(stderr, "bad size\n");
        return 2;
    }

    // rowBytes / hostBytes: a frame as the engine gets it; frameBytes: as it lies in the file
    const size_t rowBytes = (size_t)W * (isFloat ? 16 : 4), hostBytes = rowBytes * H;
    const size_t frameBytes = is16 ? (size_t)W * H * 8 : hostBytes;
    const size_t values = (size_t)W * H * 4;
    std::vector<unsigned short> raw16(is16 ? values : 0);
    FILE* in = std::fopen(inPath, "rb");
    if (!in)
    {
        std::fprintf(stderr, "cannot open %s\n", inPath);
        return 1;
    }
    _fseeki64(in, 0, SEEK_END);
    const long long total = _ftelli64(in) / (long long)frameBytes;
    if (count < 0 || first + count > total)
        count = (int)(total - first);
    if (count <= 0)
    {
        std::fprintf(stderr, "no frames (file holds %lld of %d x %d)\n", total, W, H);
        return 1;
    }
    FILE* out = std::fopen(outPath, "wb");
    if (!out)
    {
        std::fprintf(stderr, "cannot write %s\n", outPath);
        return 1;
    }

    std::string err;
    static ToolDevice toolDev;
    // frames on the device: rows padded, as a host's may be
    const size_t devBpp = half ? 8 : 16, devPitch = (size_t)W * devBpp + 64, devBytes = devPitch * H;
    std::vector<unsigned char> devStage(device ? devBytes : 0);
    CUdeviceptr devIn[kMaxNeighbours + 1] = {}, devOut = 0;
    if (device)
    {
        CUdevice d = 0;
        if (flip || cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&d, 0) != CUDA_SUCCESS ||
            cuCtxCreate(&toolDev.ctx, nullptr, 0, d) != CUDA_SUCCESS)
        {
            std::fprintf(stderr, "-device: no CUDA context (or combined with -flip)\n");
            return 1;
        }
        bool ok = cuMemAlloc(&devOut, devBytes) == CUDA_SUCCESS;
        for (CUdeviceptr& p : devIn)
            ok = ok && cuMemAlloc(&p, devBytes) == CUDA_SUCCESS;
        if (!ok)
        {
            std::fprintf(stderr, "-device: out of GPU memory\n");
            return 1;
        }
    }
    auto engine = device ? Engine::CreateOnHostDevice(&toolDev, &err) : Engine::Create(&err);
    if (!engine)
    {
        std::fprintf(stderr, "no GPU engine: %s\n", err.c_str());
        return 1;
    }
    // a host frame (8-bit or float) -> the device layout, and back
    auto toDevice = [&](const unsigned char* src, CUdeviceptr dst) {
        for (int y = 0; y < H; ++y)
        {
            unsigned char* row = devStage.data() + (size_t)y * devPitch;
            for (int x = 0; x < W; ++x)
            {
                float v[4];
                if (isFloat)
                    std::memcpy(v, src + ((size_t)y * W + x) * 16, 16);
                else
                    for (int c = 0; c < 4; ++c)
                        v[c] = src[((size_t)y * W + x) * 4 + c] * (1.0f / 255.0f);
                if (half)
                    _mm_storel_epi64(reinterpret_cast<__m128i*>(row + (size_t)x * 8),
                                     _mm_cvtps_ph(_mm_loadu_ps(v), _MM_FROUND_TO_NEAREST_INT));
                else
                    std::memcpy(row + (size_t)x * 16, v, 16);
            }
        }
        return cuMemcpyHtoD(dst, devStage.data(), devBytes) == CUDA_SUCCESS;
    };
    auto fromDevice = [&](CUdeviceptr src, unsigned char* dst) {
        if (cuMemcpyDtoH(devStage.data(), src, devBytes) != CUDA_SUCCESS)
            return false;
        for (int y = 0; y < H; ++y)
        {
            const unsigned char* row = devStage.data() + (size_t)y * devPitch;
            for (int x = 0; x < W; ++x)
            {
                float v[4];
                if (half)
                    _mm_storeu_ps(v, _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(row + (size_t)x * 8))));
                else
                    std::memcpy(v, row + (size_t)x * 16, 16);
                if (isFloat)
                    std::memcpy(dst + ((size_t)y * W + x) * 16, v, 16);
                else
                    for (int c = 0; c < 4; ++c)
                        dst[((size_t)y * W + x) * 4 + c] =
                            (unsigned char)(std::min(std::max(v[c], 0.0f), 1.0f) * 255.0f + 0.5f);
            }
        }
        return true;
    };
    std::printf("%s, %d x %d, %d frames, radius %d\n", engine->Describe().c_str(), W, H, count, radius);

    // host frames of the window, by frame number
    const int kKeep = 2 * (kMaxNeighbours / 2) + 1;
    std::vector<std::vector<unsigned char>> buf(kKeep, std::vector<unsigned char>(hostBytes));
    std::vector<long long> held(kKeep, -1);
    // -flip: the same picture laid out as Premiere hands it over, last row first in memory and a
    // negative row step. The result must come out bit-identical to the run without it.
    std::vector<unsigned char> rowTmp(rowBytes);
    auto reverseRows = [&](unsigned char* p) {
        for (int y = 0; y < H / 2; ++y)
        {
            unsigned char* a = p + (size_t)y * rowBytes;
            unsigned char* b = p + (size_t)(H - 1 - y) * rowBytes;
            std::memcpy(rowTmp.data(), a, rowBytes);
            std::memcpy(a, b, rowBytes);
            std::memcpy(b, rowTmp.data(), rowBytes);
        }
    };
    auto frame = [&](long long f) -> const unsigned char* {
        const int slot = (int)(f % kKeep);
        if (held[slot] != f)
        {
            _fseeki64(in, f * (long long)frameBytes, SEEK_SET);
            if (is16)
            {
                if (std::fread(raw16.data(), 1, frameBytes, in) != frameBytes)
                    return nullptr;
                float* d = reinterpret_cast<float*>(buf[slot].data());
                for (size_t i = 0; i < values; ++i)
                    d[i] = raw16[i] * (1.0f / 65535.0f);
            }
            else if (std::fread(buf[slot].data(), 1, frameBytes, in) != frameBytes)
                return nullptr;
            if (flip)
                reverseRows(buf[slot].data());
            held[slot] = f;
        }
        return buf[slot].data();
    };

    std::vector<unsigned char> result(hostBytes);
    Stats sum;
    int timed = 0, carryN = 0;
    double carrySum = 0;
    std::set<long long> seen; // -history: the frames handed to the engine so far
    history = history && device;
    for (int k = 0; k < count; ++k)
    {
        const long long f = first + k;
        HostImage imgs[kMaxNeighbours + 1];
        int n = 0, center = 0;
        for (long long j = f - radius; j <= f + radius; ++j)
        {
            if (j < first || j >= first + count)
                continue;
            const unsigned char* p = frame(j);
            if (!p)
            {
                std::fprintf(stderr, "read failed at frame %lld\n", j);
                return 1;
            }
            if (j == f)
                center = n;
            imgs[n].data = p;
            imgs[n].rowBytes = rowBytes;
            imgs[n].width = W;
            imgs[n].height = H;
            imgs[n].isFloat = isFloat;
            imgs[n].id = (unsigned long long)j + 1;
            imgs[n].offset = (int)(j - f);
            ++n;
        }
        bool byId[kMaxNeighbours + 1] = {};
        if (history && k > 0)
        {
            // the frame alone; neighbours by id, nearest first: before it up to 2 x radius away, after it up to radius
            long long pick[kMaxNeighbours];
            int np = 0;
            for (int d = 1; d <= 2 * radius; ++d)
                for (int sgn = -1; sgn <= 1; sgn += 2)
                    if (np < 2 * radius && !(sgn > 0 && d > radius) && seen.count(f + sgn * d))
                        pick[np++] = f + sgn * d;
            std::sort(pick, pick + np);
            const HostImage cur = imgs[center];
            n = 0;
            auto named = [&](long long j) {
                imgs[n] = HostImage();
                imgs[n].width = W;
                imgs[n].height = H;
                imgs[n].id = (unsigned long long)j + 1;
                imgs[n].offset = (int)(j - f);
                byId[n++] = true;
            };
            for (int i = 0; i < np; ++i)
                if (pick[i] < f)
                    named(pick[i]);
            center = n;
            imgs[n++] = cur;
            for (int i = 0; i < np; ++i)
                if (pick[i] > f)
                    named(pick[i]);
        }
        Stats st;
        HostOutput ho;
        ho.data = result.data();
        ho.rowBytes = rowBytes;
        ho.isFloat = isFloat;
        if (flip)
        {
            for (HostImage* im = imgs; im < imgs + n; ++im)
            {
                im->data = static_cast<const unsigned char*>(im->data) + (size_t)(H - 1) * rowBytes;
                im->rowBytes = (size_t)(-(ptrdiff_t)rowBytes);
            }
            ho.data = result.data() + (size_t)(H - 1) * rowBytes;
            ho.rowBytes = (size_t)(-(ptrdiff_t)rowBytes);
        }
        if (device)
        {
            for (int i = 0; i < n; ++i)
            {
                imgs[i].isFloat = !half;
                imgs[i].isHalf = half;
                imgs[i].onDevice = true;
                if (byId[i])
                    continue;
                if (!toDevice(static_cast<const unsigned char*>(imgs[i].data), devIn[i]))
                {
                    std::fprintf(stderr, "-device: upload failed\n");
                    return 1;
                }
                imgs[i].data = reinterpret_cast<const void*>(devIn[i]);
                imgs[i].rowBytes = devPitch;
                if (history)
                    seen.insert((long long)imgs[i].id - 1);
                else
                    imgs[i].id = 0;
            }
            ho.data = reinterpret_cast<void*>(history ? devIn[center] : devOut); // -history: in place
            ho.rowBytes = devPitch;
            ho.isFloat = !half;
            ho.isHalf = half;
            ho.onDevice = true;
        }
        if (!engine->Process(imgs, n, center, s, ho, &st, &err))
        {
            std::fprintf(stderr, "frame %lld: %s\n", f, err.c_str());
            return 1;
        }
        if (device && !fromDevice(history ? devIn[center] : devOut, result.data()))
        {
            std::fprintf(stderr, "-device: download failed\n");
            return 1;
        }
        if (flip)
            reverseRows(result.data());
        const void* outData = result.data();
        if (is16)
        {
            const float* r = reinterpret_cast<const float*>(result.data());
            for (size_t i = 0; i < values; ++i)
                raw16[i] = (unsigned short)(std::min(std::max(r[i], 0.0f), 1.0f) * 65535.0f + 0.5f);
            outData = raw16.data();
        }
        if (std::fwrite(outData, 1, frameBytes, out) != frameBytes)
        {
            std::fprintf(stderr, "write failed\n");
            return 1;
        }
        if (!quiet)
            std::printf("frame %4lld: total %6.1f ms (upload %5.1f x%d, motion %5.1f, profile %4.1f, temporal %5.1f, "
                        "spatial %5.1f, download %4.1f)  support %.2f  frames %d (%d by id)  diff %.2f..%.2f  carry %.2f\n",
                        f, st.totalMs, st.uploadMs, st.framesUploaded, st.flowMs, st.profileMs, st.temporalMs,
                        st.spatialMs, st.downloadMs, st.support, st.framesUsed, st.framesHeld, st.diffMin,
                        st.diffMax, st.carry);
        if (st.carry >= 0)
        {
            carrySum += st.carry;
            ++carryN;
        }
        if (k >= 2) // the first frames carry allocations and the start of the window
        {
            sum.totalMs += st.totalMs;
            sum.uploadMs += st.uploadMs;
            sum.flowMs += st.flowMs;
            sum.profileMs += st.profileMs;
            sum.temporalMs += st.temporalMs;
            sum.spatialMs += st.spatialMs;
            sum.downloadMs += st.downloadMs;
            sum.support += st.support;
            ++timed;
        }
    }
    std::fclose(out);
    if (device)
    {
        // Working in a host's context, the engine should not bring the device's primary context to
        // life beside it (memory, context switches). That a second context makes Premiere drop
        // third-party GPU effects, as this note once said, is unproven: the drops seen were
        // OneEighty's missing GPU filter entry (GpuFilter.cpp).
        CUdevice d = 0;
        unsigned flags = 0;
        int active = -1;
        cuDeviceGet(&d, 0);
        cuDevicePrimaryCtxGetState(d, &flags, &active);
        std::printf("primary CUDA context beside the host's: %s\n", active == 1 ? "ACTIVE (a second context)" : "not created");
    }
    std::fclose(in);

    if (timed)
        std::printf("mean of %d frames: total %.1f ms (upload %.1f, motion %.1f, profile %.1f, temporal %.1f, spatial "
                    "%.1f, download %.1f), support %.2f  ->  %.1f frames/s\n",
                    timed, sum.totalMs / timed, sum.uploadMs / timed, sum.flowMs / timed, sum.profileMs / timed,
                    sum.temporalMs / timed, sum.spatialMs / timed, sum.downloadMs / timed, sum.support / timed,
                    1000.0 * timed / sum.totalMs);
    if (carryN)
        std::printf("codec carry (frame-to-frame noise correlation, luma): mean %.2f over %d frames\n",
                    carrySum / carryN, carryN);

    const Profile p = engine->GetProfile(0);
    if (p.valid)
    {
        const char* ch[3] = {"Y ", "Cb", "Cr"};
        std::printf("noise profile (sigma in 8-bit levels; columns: dark -> bright)\n");
        for (int c = 0; c < 3; ++c)
        {
            std::printf("  %s total :", ch[c]);
            for (int b = 0; b < kBins; ++b)
                std::printf(" %5.2f", p.total[c][b] * 255.0f);
            std::printf("\n");
        }
        for (int l = 0; l < PyramidLevels(W, H); ++l)
            for (int c = 0; c < 3; ++c)
            {
                std::printf("  %s band %d:", ch[c], l);
                for (int b = 0; b < kBins; ++b)
                    std::printf(" %5.2f", p.band[l][c][b] * 255.0f);
                std::printf("\n");
            }
    }
    else
        std::printf("no noise profile (needs at least two frames)\n");
    return 0;
}
