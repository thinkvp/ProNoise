// ProNoise GPU denoiser, CUDA engine. See GpuDenoise.h for the pipeline.
//
// Working space: BT.709 Y, Cb, Cr computed from the frame's (gamma or log
// encoded) B, G, R as they are; nothing is clamped, so values above 1.0 pass
// through. All working images are float4, rows contiguous (pitch = width * 16).

#ifndef NOMINMAX
    #define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include "GpuDenoise.h"

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

// Device memory for the engine in use on this thread (and for
// DisFlowCuda.cuh, hence the namespace): through the host while an engine on
// a host device has it bound, else cudaMalloc. As in OneEighty.
namespace oe::gpu
{
thread_local pn::gpu::HostDevice* tlHost = nullptr;

inline void* DevAlloc(size_t bytes)
{
    if (tlHost)
        return tlHost->Allocate(bytes);
    void* p = nullptr;
    return cudaMalloc(&p, bytes) == cudaSuccess ? p : nullptr;
}
inline void DevFree(void* p)
{
    if (!p)
        return;
    if (tlHost)
        tlHost->Free(p);
    else
        cudaFree(p);
}
} // namespace oe::gpu

#include "DisFlowCuda.cuh"

namespace pn::gpu
{
namespace
{

constexpr int kHist = 1024;         // histogram cells for the noise measurement
constexpr float kHistMax = 0.125f;  // largest |difference| counted (0..1 scale)
constexpr int kLutSize = (kLevels + 1) * 3 * kBins; // [0] total, [1 + level] bands; each [channel][bin]

// ------------------------------------------------------------------ helpers
struct V3
{
    float x, y, z;
};
__device__ __forceinline__ V3 Mk(float x, float y, float z)
{
    V3 v;
    v.x = x;
    v.y = y;
    v.z = z;
    return v;
}
__device__ __forceinline__ V3 operator+(V3 a, V3 b) { return Mk(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ V3 operator*(V3 a, float s) { return Mk(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ V3 Xyz(float4 p) { return Mk(p.x, p.y, p.z); }

__device__ __forceinline__ int ClampI(int v, int lo, int hi) { return min(max(v, lo), hi); }

// B, G, R -> Y, Cb, Cr (BT.709)
__device__ __forceinline__ V3 ToYcc(float b, float g, float r)
{
    const float y = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    return Mk(y, (b - y) * (1.0f / 1.8556f), (r - y) * (1.0f / 1.5748f));
}
// Y, Cb, Cr -> B, G, R (in x, y, z)
__device__ __forceinline__ V3 FromYcc(V3 c)
{
    const float r = c.x + 1.5748f * c.z, b = c.x + 1.8556f * c.y;
    const float g = (c.x - 0.2126f * r - 0.0722f * b) * (1.0f / 0.7152f);
    return Mk(b, g, r);
}

// Noise level of the three channels at brightness Y from one block of the
// profile ([channel][bin], bin centres at (b + 0.5) / kBins).
__device__ __forceinline__ V3 SigmaAt(const float* lut, float Y)
{
    float t = fminf(fmaxf(Y, 0.0f), 1.0f) * kBins - 0.5f;
    t = fminf(fmaxf(t, 0.0f), (float)(kBins - 1));
    const int b0 = (int)t, b1 = min(b0 + 1, kBins - 1);
    const float f = t - b0;
    return Mk(lut[b0] + f * (lut[b1] - lut[b0]), lut[kBins + b0] + f * (lut[kBins + b1] - lut[kBins + b0]),
              lut[2 * kBins + b0] + f * (lut[2 * kBins + b1] - lut[2 * kBins + b0]));
}

// Catmull-Rom weights
__device__ __forceinline__ void Cubic(float t, float* w)
{
    w[0] = ((-0.5f * t + 1.0f) * t - 0.5f) * t;
    w[1] = (1.5f * t - 2.5f) * t * t + 1.0f;
    w[2] = ((-1.5f * t + 2.0f) * t + 0.5f) * t;
    w[3] = (0.5f * t - 0.5f) * t * t;
}

// Bicubic sample of a float4 image (x, y, z only), borders replicated.
__device__ V3 Bicubic(const float4* img, int w, int h, float x, float y)
{
    const float fx0 = floorf(x), fy0 = floorf(y);
    const int x0 = (int)fx0, y0 = (int)fy0;
    float wx[4], wy[4];
    Cubic(x - fx0, wx);
    Cubic(y - fy0, wy);
    V3 acc = Mk(0, 0, 0);
    for (int j = 0; j < 4; ++j)
    {
        const float4* row = img + (size_t)ClampI(y0 - 1 + j, 0, h - 1) * w;
        V3 r = Mk(0, 0, 0);
        for (int i = 0; i < 4; ++i)
            r = r + Xyz(row[ClampI(x0 - 1 + i, 0, w - 1)]) * wx[i];
        acc = acc + r * wy[j];
    }
    return acc;
}

// A pyramid level sampled at the next finer level's pixel (x, y): bilinear,
// coarse pixel centres at fine 2X + 0.5.
__device__ __forceinline__ float4 UpSample(const float4* img, int w, int h, int x, int y)
{
    const float cx = 0.5f * x - 0.25f, cy = 0.5f * y - 0.25f;
    const float fx0 = floorf(cx), fy0 = floorf(cy);
    const float fx = cx - fx0, fy = cy - fy0;
    const int x0 = ClampI((int)fx0, 0, w - 1), x1 = ClampI((int)fx0 + 1, 0, w - 1);
    const int y0 = ClampI((int)fy0, 0, h - 1), y1 = ClampI((int)fy0 + 1, 0, h - 1);
    const float4 a = img[(size_t)y0 * w + x0], b = img[(size_t)y0 * w + x1], c = img[(size_t)y1 * w + x0],
                 d = img[(size_t)y1 * w + x1];
    const float w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
    return make_float4(w00 * a.x + w10 * b.x + w01 * c.x + w11 * d.x, w00 * a.y + w10 * b.y + w01 * c.y + w11 * d.y,
                       w00 * a.z + w10 * b.z + w01 * c.z + w11 * d.z, w00 * a.w + w10 * b.w + w01 * c.w + w11 * d.w);
}

#define PN_XY                                                                                                          \
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;                    \
    if (x >= w || y >= h)                                                                                              \
        return;                                                                                                        \
    const size_t i = (size_t)y * w + x;

// ------------------------------------------------------------------ in / out
// Host pixels as uploaded (rows at src + (size_t)y * pitch: a negated pitch
// wraps to the row above, which reads a bottom-up frame top-down from its last
// row) -> float4 B,G,R,A.
// 8-bit, bytes B,G,R,A or (argb) A,R,G,B -> 0..1
__global__ void KLoad8(const unsigned char* src, size_t pitch, int w, int h, int argb, float4* dst)
{
    PN_XY
    const unsigned char* p = src + (size_t)y * pitch + (size_t)x * 4;
    const float k = 1.0f / 255.0f;
    dst[i] = argb ? make_float4(p[3] * k, p[2] * k, p[1] * k, p[0] * k)
                  : make_float4(p[0] * k, p[1] * k, p[2] * k, p[3] * k);
}

// float B,G,R,A: copied as is
__global__ void KLoadF(const char* src, size_t pitch, int w, int h, float4* dst)
{
    PN_XY
    dst[i] = *reinterpret_cast<const float4*>(src + (size_t)y * pitch + (size_t)x * 16);
}

// half float B,G,R,A (Premiere's GPU frames)
__global__ void KLoadH(const char* src, size_t pitch, int w, int h, float4* dst)
{
    PN_XY
    const __half* p = reinterpret_cast<const __half*>(src + (size_t)y * pitch) + (size_t)x * 4;
    dst[i] = make_float4(__half2float(p[0]), __half2float(p[1]), __half2float(p[2]), __half2float(p[3]));
}

// frame (B,G,R,A) -> Y,Cb,Cr,A
__global__ void KToYcc(const float4* src, int w, int h, float4* dst)
{
    PN_XY
    const float4 p = src[i];
    const V3 c = ToYcc(p.x, p.y, p.z);
    dst[i] = make_float4(c.x, c.y, c.z, p.w);
}

// A neighbour warped onto the frame: dst(x) = Ycc(src(x + flow(x))). The
// motion is at the analysis size, in full-res pixels. dst.w = 1, or -1 where
// the motion points outside the neighbour (nothing to use there).
__global__ void KWarp(const float4* src, int w, int h, const float2* flow, int fw, int fh, float4* dst)
{
    PN_XY
    float ax = (x + 0.5f) * fw / w - 0.5f, ay = (y + 0.5f) * fh / h - 0.5f;
    ax = fminf(fmaxf(ax, 0.0f), (float)(fw - 1));
    ay = fminf(fmaxf(ay, 0.0f), (float)(fh - 1));
    const int x0 = (int)ax, y0 = (int)ay, x1 = min(x0 + 1, fw - 1), y1 = min(y0 + 1, fh - 1);
    const float fx = ax - x0, fy = ay - y0;
    const float2 a = flow[y0 * fw + x0], b = flow[y0 * fw + x1], c = flow[y1 * fw + x0], d = flow[y1 * fw + x1];
    const float u = (1 - fy) * ((1 - fx) * a.x + fx * b.x) + fy * ((1 - fx) * c.x + fx * d.x);
    const float v = (1 - fy) * ((1 - fx) * a.y + fx * b.y) + fy * ((1 - fx) * c.y + fx * d.y);
    const float sx = x + u, sy = y + v;
    const bool inside = sx >= -0.5f && sy >= -0.5f && sx <= w - 0.5f && sy <= h - 0.5f;
    V3 p;
    if (fabsf(u) < 1e-3f && fabsf(v) < 1e-3f)
        p = Xyz(src[i]);
    else
        p = Bicubic(src, w, h, sx, sy);
    const V3 cc = ToYcc(p.x, p.y, p.z);
    dst[i] = make_float4(cc.x, cc.y, cc.z, inside ? 1.0f : -1.0f);
}

// ------------------------------------------------------------------ pyramid
// Half size ((w + 1) / 2), [1 3 3 1] / 8 each way.
__global__ void KDown(const float4* src, int sw, int sh, float4* dst, int w, int h)
{
    PN_XY
    const float k[4] = {0.125f, 0.375f, 0.375f, 0.125f};
    float4 acc = make_float4(0, 0, 0, 0);
    for (int j = 0; j < 4; ++j)
    {
        const float4* row = src + (size_t)ClampI(2 * y - 1 + j, 0, sh - 1) * sw;
        for (int ii = 0; ii < 4; ++ii)
        {
            const float4 p = row[ClampI(2 * x - 1 + ii, 0, sw - 1)];
            const float wt = k[ii] * k[j];
            acc.x += wt * p.x;
            acc.y += wt * p.y;
            acc.z += wt * p.z;
            acc.w += wt * p.w;
        }
    }
    dst[i] = acc;
}

// Band of a level: G - up(coarser G). w keeps G's w.
__global__ void KBand(const float4* G, int w, int h, const float4* Gc, int cw, int ch, float4* L)
{
    PN_XY
    const float4 g = G[i], u = UpSample(Gc, cw, ch, x, y);
    L[i] = make_float4(g.x - u.x, g.y - u.y, g.z - u.z, g.w);
}

// ------------------------------------------------------------------ noise profile
// Frame minus warped neighbour in x, y, z; the frame's Y in w (the brightness
// the difference is filed under, carried down the pyramid).
__global__ void KDiff(const float4* cur, const float4* wrp, int w, int h, float4* dst)
{
    PN_XY
    const float4 a = cur[i], b = wrp[i];
    dst[i] = make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.x);
}

// Histogram of |value| per channel and brightness bin, of every `stride`-th
// pixel each way. With Gc: of the band G - up(Gc), else of G itself.
// hist: [channel][bin][kHist].
__global__ void KHist(const float4* G, int w, int h, const float4* Gc, int cw, int ch, int stride, unsigned* hist)
{
    const int x = (blockIdx.x * blockDim.x + threadIdx.x) * stride, y = (blockIdx.y * blockDim.y + threadIdx.y) * stride;
    if (x >= w || y >= h)
        return;
    const float4 p = G[(size_t)y * w + x];
    float v[3] = {p.x, p.y, p.z};
    if (Gc)
    {
        const float4 u = UpSample(Gc, cw, ch, x, y);
        v[0] -= u.x;
        v[1] -= u.y;
        v[2] -= u.z;
    }
    const int b = ClampI((int)(p.w * kBins), 0, kBins - 1);
    for (int c = 0; c < 3; ++c)
    {
        const int q = min((int)(fabsf(v[c]) * (kHist / kHistMax)), kHist - 1);
        atomicAdd(&hist[(size_t)(c * kBins + b) * kHist + q], 1u);
    }
}

// ------------------------------------------------------------------ temporal
// How far a neighbour is from the frame at a pixel, in units of what noise
// alone gives: mean over the channels of d^2 / (2 sigma^2), 1 on average when
// the two differ by noise only.
__device__ __forceinline__ float MatchErr(float4 a, float4 b, const float* lut)
{
    const V3 s = SigmaAt(lut, a.x);
    const float dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
    return (dx * dx / (s.x * s.x) + dy * dy / (s.y * s.y) + dz * dz / (s.z * s.z)) * (1.0f / 6.0f);
}

// ... averaged over 5 pixels across (KFuse finishes the 5 x 5 patch).
__global__ void KErrH(const float4* cur, const float4* wrp, int w, int h, const float* lut, float* out)
{
    PN_XY
    float s = 0;
    for (int d = -2; d <= 2; ++d)
    {
        const size_t j = (size_t)y * w + ClampI(x + d, 0, w - 1);
        s += MatchErr(cur[j], wrp[j], lut);
    }
    out[i] = s * 0.2f;
}

struct FuseIn
{
    const float4* wrp[kMaxNeighbours];
    const float* err[kMaxNeighbours];
    int n;
    // correlation of the noise between the frame and neighbour k (cc[k]) and
    // between neighbours k and j (cn[k][j]): r^|frames apart|, r the codec
    // carry (0: independent noise)
    float cc[kMaxNeighbours];
    float cn[kMaxNeighbours][kMaxNeighbours];
};

// Frame and neighbours averaged, each neighbour weighted by how well its
// 5 x 5 patch and its pixel match the frame. The match is measured against
// the profile scaled by the strength: invY = 1 / luma strength^2 for the
// weight of the luma, invC = 1 / chroma strength^2 for the chroma (higher
// strength = looser match = more averaged in; 0 = nothing). out: Y, Cb, Cr
// and, in w, the share of the frame's luma noise variance left (1 = no
// neighbour used, 1 / (n + 1) = all of them if the noise of the frames is
// independent; more where the codec carried it from frame to frame:
// sum_kj w_k w_j corr_kj / (sum w)^2).
__global__ void KFuse(const float4* cur, FuseIn in, int w, int h, const float* lut, float patchT, float patchH,
                      float pixT, float pixH, float invY, float invC, float4* out)
{
    PN_XY
    const float4 c = cur[i];
    float ax = c.x, ay = c.y, az = c.z, ws = 1.0f, ws2 = 1.0f, wc = 1.0f;
    float wk[kMaxNeighbours] = {};
    for (int k = 0; k < in.n; ++k)
    {
        const float4 p = in.wrp[k][i];
        if (p.w < 0)
            continue;
        float D = 0;
        for (int d = -2; d <= 2; ++d)
            D += in.err[k][(size_t)ClampI(y + d, 0, h - 1) * w + x];
        D *= 0.2f;
        const float e = MatchErr(c, p, lut);
        const float wt = __expf(-fmaxf(D * invY - patchT, 0.0f) / patchH - fmaxf(e * invY - pixT, 0.0f) / pixH);
        const float wtc = __expf(-fmaxf(D * invC - patchT, 0.0f) / patchH - fmaxf(e * invC - pixT, 0.0f) / pixH);
        ax += wt * p.x;
        ay += wtc * p.y;
        az += wtc * p.z;
        ws += wt;
        wc += wtc;
        wk[k] = wt;
    }
    for (int k = 0; k < in.n; ++k)
    {
        if (wk[k] == 0.0f)
            continue;
        float acc = 2.0f * in.cc[k]; // with the frame (both orders)
        for (int j = 0; j < in.n; ++j)
            acc += wk[j] * in.cn[k][j];
        ws2 += wk[k] * acc;
    }
    const float inv = 1.0f / ws, invc = 1.0f / wc;
    out[i] = make_float4(ax * inv, ay * invc, az * invc, ws2 * inv * inv);
}

// ------------------------------------------------------------------ spatial
// One pyramid level rebuilt: up(coarser result) + gain * band, the gain a
// local Wiener estimate, signal / (signal + noise), from the band's energy
// over 5 x 5 and the profile's noise level for this band, scaled by the
// variance share the temporal step left (G.w). kY, kC: noise variance
// multipliers for this level (luma: strength^2 x the level's slider^2; chroma:
// chroma strength^2, or x the slider^2 too with Settings::bandChroma). sharp:
// extra gain on the luma where the band is clearly signal (energy over 4x
// the measured noise, whatever the strength): edges and texture, not noise.
// moveK: where the temporal step could use no neighbour (share r at 1;
// minShare = r with all of them) the noise multipliers grow by 1 + moveK,
// in between in proportion (Settings::movingSpatial); capK: r x that growth
// never above it (Settings::movingCap). guide: the chroma kept at least as
// much as the luma is clearly signal (Settings::chromaGuide): colour that
// changes where the brightness does (an iris, a lip line) is the picture's.
__global__ void KShrink(const float4* L, const float4* G, int w, int h, const float4* recC, int cw, int ch,
                        const float* lut, float kY, float kC, float sharp, float minShare, float moveK, float capK,
                        float guide, float4* rec)
{
    PN_XY
    float ex = 0, ey = 0, ez = 0;
    for (int dy = -2; dy <= 2; ++dy)
    {
        const float4* row = L + (size_t)ClampI(y + dy, 0, h - 1) * w;
        for (int dx = -2; dx <= 2; ++dx)
        {
            const float4 p = row[ClampI(x + dx, 0, w - 1)];
            ex += p.x * p.x;
            ey += p.y * p.y;
            ez += p.z * p.z;
        }
    }
    ex *= 0.04f;
    ey *= 0.04f;
    ez *= 0.04f;
    const float4 g = G[i], l = L[i];
    const V3 s = SigmaAt(lut, g.x);
    const float r = fminf(fmaxf(g.w, 0.0f), 1.0f);
    const float moving = minShare < 1.0f ? fminf(fmaxf((r - minShare) / (1.0f - minShare), 0.0f), 1.0f) : 1.0f;
    const float boost = fminf(r * (1.0f + moveK * moving), capK);
    const float nx = s.x * s.x * kY * boost, ny = s.y * s.y * kC * boost, nz = s.z * s.z * kC * boost;
    float gx = fmaxf(ex - nx, 0.0f) / (ex + 1e-20f);
    float gy = fmaxf(ey - ny, 0.0f) / (ey + 1e-20f), gz = fmaxf(ez - nz, 0.0f) / (ez + 1e-20f);
    // how clearly the luma here is signal (energy over 4x its noise left, whatever the strength)
    const float m = fmaxf(ex - 4.0f * s.x * s.x * r, 0.0f) / (ex + 1e-20f);
    if (sharp > 0)
        gx += sharp * m * m;
    if (guide > 0)
    {
        gy = fmaxf(gy, guide * m);
        gz = fmaxf(gz, guide * m);
    }
    const float4 u = UpSample(recC, cw, ch, x, y);
    rec[i] = make_float4(u.x + gx * l.x, u.y + gy * l.y, u.z + gz * l.z, g.w);
}

// The variance share (w) of the fused frame averaged over (2R+1)^2, in two
// passes through tmp. Per pixel the temporal step's choice of neighbours is
// noisy (a speckle of used / not used on a talking face), and the spatial
// step following it pixel by pixel made the noise left differ from pixel to
// pixel and frame to frame: shimmer.
__global__ void KShareH(const float4* src, int w, int h, int R, float* tmp)
{
    PN_XY
    float s = 0;
    for (int d = -R; d <= R; ++d)
        s += src[(size_t)y * w + ClampI(x + d, 0, w - 1)].w;
    tmp[i] = s / (2 * R + 1);
}
__global__ void KShareV(const float* tmp, int w, int h, int R, float4* dst)
{
    PN_XY
    float s = 0;
    for (int d = -R; d <= R; ++d)
        s += tmp[(size_t)ClampI(y + d, 0, h - 1) * w + x];
    dst[i].w = s / (2 * R + 1);
}

// ------------------------------------------------------------------ finish
// Result (Y,Cb,Cr; w = variance share) -> B,G,R,A, blended over the original;
// into a pitched image: 8-bit (fmt 0), float (1) or half float (2).
__global__ void KFinish(const float4* res, const float4* src, int w, int h, float amount, int view, float minShare,
                        char* dst, size_t pitch, int fmt, int argb)
{
    PN_XY
    const float4 s = src[i], d = res[i];
    V3 o = FromYcc(Xyz(d));
    o = Mk(s.x + amount * (o.x - s.x), s.y + amount * (o.y - s.y), s.z + amount * (o.z - s.z));
    if (view == 1)
    {
        const float g = (1.0f - d.w) / fmaxf(1.0f - minShare, 1e-6f);
        o = Mk(g, g, g);
    }
    else if (view == 2)
        o = Mk(0.5f + 4.0f * (s.x - o.x), 0.5f + 4.0f * (s.y - o.y), 0.5f + 4.0f * (s.z - o.z));
    if (fmt == 1)
        *reinterpret_cast<float4*>(dst + (size_t)y * pitch + (size_t)x * 16) = make_float4(o.x, o.y, o.z, s.w);
    else if (fmt == 2)
    {
        __half* p = reinterpret_cast<__half*>(dst + (size_t)y * pitch) + (size_t)x * 4;
        p[0] = __float2half(o.x);
        p[1] = __float2half(o.y);
        p[2] = __float2half(o.z);
        p[3] = __float2half(s.w);
    }
    else
    {
        unsigned char* p = reinterpret_cast<unsigned char*>(dst) + (size_t)y * pitch + (size_t)x * 4;
        const unsigned char B = (unsigned char)(fminf(fmaxf(o.x, 0.0f), 1.0f) * 255.0f + 0.5f);
        const unsigned char G = (unsigned char)(fminf(fmaxf(o.y, 0.0f), 1.0f) * 255.0f + 0.5f);
        const unsigned char R = (unsigned char)(fminf(fmaxf(o.z, 0.0f), 1.0f) * 255.0f + 0.5f);
        const unsigned char A = (unsigned char)(fminf(fmaxf(s.w, 0.0f), 1.0f) * 255.0f + 0.5f);
        if (argb)
        {
            p[0] = A;
            p[1] = R;
            p[2] = G;
            p[3] = B;
        }
        else
        {
            p[0] = B;
            p[1] = G;
            p[2] = R;
            p[3] = A;
        }
    }
}

// Sum of (1 - w) over the image, for Stats::support (one value per block row
// would do; a plain reduction keeps it simple).
__global__ void KSumShare(const float4* res, size_t n, float* out)
{
    float acc = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        acc += res[i].w;
    atomicAdd(out, acc);
}

inline dim3 Grid(int w, int h, dim3 b) { return dim3((w + b.x - 1) / b.x, (h + b.y - 1) / b.y); }

template <typename T> struct DBuf
{
    T* p = nullptr;
    size_t n = 0;
    bool Ensure(size_t count)
    {
        if (p && n >= count)
            return true;
        Release();
        p = (T*)oe::gpu::DevAlloc(std::max<size_t>(count, 1) * sizeof(T));
        if (!p)
            return false;
        n = count;
        return true;
    }
    void Release()
    {
        oe::gpu::DevFree(p);
        p = nullptr;
        n = 0;
    }
};

using Clock = std::chrono::steady_clock;
inline double Ms(Clock::time_point a, Clock::time_point b)
{
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// Host frames whose rows run bottom-up (see HostImage): cudaMemcpy2D takes
// only positive pitches, so such a block is copied from its lowest row as it
// lies in memory and read or written upside down on the GPU.
inline bool BottomUp(size_t rowBytes) { return (ptrdiff_t)rowBytes < 0; }
inline size_t AbsPitch(size_t rowBytes) { return BottomUp(rowBytes) ? (size_t)(-(ptrdiff_t)rowBytes) : rowBytes; }
inline const void* BlockStart(const void* data, size_t rowBytes, int h)
{
    return BottomUp(rowBytes) ? (const char*)data + (ptrdiff_t)(h - 1) * (ptrdiff_t)rowBytes : data;
}

// Fingerprint of a host frame: a 64 x 64 grid of its pixels. Tells a kept
// frame from the same clip frame with new content (an effect ahead of this
// one changed). As OneEighty's.
inline unsigned long long SampleHash(const HostImage& img)
{
    constexpr int kGrid = 64;
    const size_t bpp = img.isFloat ? 16 : 4;
    unsigned long long h = 0x9E3779B97F4A7C15ull ^ ((unsigned long long)img.width << 32) ^
                           (unsigned long long)img.height ^ (img.isFloat ? 1ull << 63 : 0) ^ (img.argb ? 1ull << 62 : 0);
    for (int j = 0; j < kGrid; ++j)
    {
        const int y = (int)((j + 0.5) * img.height / kGrid);
        // (bottom-up frames: the negative row bytes wrap to the row above)
        const unsigned char* row = (const unsigned char*)img.data + (size_t)y * img.rowBytes;
        for (int i = 0; i < kGrid; ++i)
        {
            const int x = (int)((i + 0.5) * img.width / kGrid);
            unsigned long long v[2] = {0, 0};
            std::memcpy(v, row + (size_t)x * bpp, bpp);
            h = (h ^ v[0]) * 0xFF51AFD7ED558CCDull;
            h = (h ^ (h >> 29) ^ v[1]) * 0xC4CEB9FE1A85EC53ull;
            h ^= h >> 32;
        }
    }
    return h | 1;
}

// ------------------------------------------------------------------ engine
class CudaEngine final : public Engine
{
public:
    // host: work in the host's CUDA context (see HostDevice), else in one of
    // our own on device 0.
    bool Init(HostDevice* host, std::string* err)
    {
        // CUDA 13's cuda.lib loads the driver at runtime: check it exists
        // before the first cu* call.
        if (!GetModuleHandleA("nvcuda.dll") && !LoadLibraryA("nvcuda.dll"))
            return Fail(err, "nvcuda.dll not found (no NVIDIA driver)");
        if (cuInit(0) != CUDA_SUCCESS)
            return Fail(err, "cuInit failed (no NVIDIA driver?)");
        if (host)
        {
            ctx_ = (CUcontext)host->Context();
            host_ = host;
            if (!ctx_)
                return Fail(err, "the host has no CUDA context");
        }
        else
        {
            CUdevice dev = 0;
            if (cuDeviceGet(&dev, 0) != CUDA_SUCCESS)
                return Fail(err, "no CUDA device (no supported NVIDIA GPU?)");
            CUcontext ctx = nullptr;
            if (cuCtxCreate(&ctx, nullptr, 0, dev) != CUDA_SUCCESS || !ctx)
                return Fail(err, "could not create a CUDA context");
            ctx_ = ctx;
            CUcontext dummy;
            cuCtxPopCurrent(&dummy); // created current: used pushed like every call
        }
        Bind bind(*this);
        if (!bind.ok)
            return Fail(err, bind.Error());
        CUdevice dev = 0;
        cuCtxGetDevice(&dev);
        char name[256] = {};
        cuDeviceGetName(name, (int)sizeof(name) - 1, dev);
        size_t memFree = 0, memTotal = 0;
        cuMemGetInfo(&memFree, &memTotal);
        char buf[512];
        snprintf(buf, sizeof(buf), "CUDA: %s, %s context, VRAM free %zu / %zu MB", name, host ? "host's" : "own",
                 memFree >> 20, memTotal >> 20);
        desc_ = buf;
        return true;
    }

    ~CudaEngine() override
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!ctx_)
            return;
        {
            Bind bind(*this);
            if (bind.ok)
            {
                dis_.Release();
                for (auto& f : cache_)
                    f.px.Release();
                for (auto* b : {&cur_, &fused_, &band_, &diff_})
                    b->Release();
                for (auto& b : wrp_)
                    b.Release();
                for (auto& b : err_)
                    b.Release();
                for (auto& b : flow_)
                    b.Release();
                for (auto& b : pyr_)
                    b.Release();
                for (auto& b : rec_)
                    b.Release();
                stageIn_.Release();
                stageOut_.Release();
                hist_.Release();
                lut_.Release();
                sum_.Release();
                shareTmp_.Release();
            }
        }
        if (!host_)
            cuCtxDestroy(ctx_); // pairs with the cuCtxCreate in Init (a host's context stays the host's)
    }

    std::string Describe() const override { return desc_; }

    Profile GetProfile(unsigned long long key) const override
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = profiles_.find(key);
        return it == profiles_.end() ? Profile() : it->second;
    }

    bool Holds(unsigned long long id, int width, int height) const override
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (id)
            for (const auto& f : cache_)
                if (f.id == id && f.w == width && f.h == height)
                    return true;
        return false;
    }

    bool Process(const HostImage* framesIn, int nIn, int centerIn, const Settings& s, const HostOutput& out,
                 Stats* stats, std::string* err) override
    {
        if (nIn < 1 || nIn > kMaxNeighbours + 1 || centerIn < 0 || centerIn >= nIn || !out.data ||
            !framesIn[centerIn].data)
            return Fail(err, "bad set of frames");
        const int W = framesIn[centerIn].width, H = framesIn[centerIn].height;
        for (int j = 0; j < nIn; ++j)
            if (framesIn[j].width != W || framesIn[j].height != H || (!framesIn[j].data && !framesIn[j].id))
                return Fail(err, "frames differ in size");
        if (W < 16 || H < 16)
            return Fail(err, "frame too small");
        const auto tCall = Clock::now();
        // The host's device first, then the engine: a caller that already
        // holds the device (Premiere's GPU filter) must never find the engine
        // taken by one that is still waiting for the device.
        Bind bind(*this);
        if (!bind.ok)
            return Fail(err, bind.Error());
        std::lock_guard<std::mutex> lock(mutex_);
        const size_t N = (size_t)W * H;
        const dim3 b(16, 16);
        const dim3 g = Grid(W, H, b);
        Stats st;
        const auto t0 = Clock::now();
        st.waitMs = Ms(tCall, t0);

        // ---- frames on the device
        // A host's GPU frames may still be in the making on the host's own
        // stream (our kernels run on this thread's): wait for them.
        bool anyOnDevice = out.onDevice;
        for (int j = 0; j < nIn; ++j)
            anyOnDevice = anyOnDevice || (framesIn[j].onDevice && framesIn[j].data);
        if (anyOnDevice)
            cuCtxSynchronize();
        for (auto& f : cache_)
            f.inCall = false;
        // Neighbours named by id alone: those still held, claimed before
        // anything is loaded (a load takes the entry unused longest). The
        // others drop out of the call.
        HostImage frames[kMaxNeighbours + 1];
        DevFrame* held[kMaxNeighbours + 1] = {};
        int n = 0, center = 0;
        for (int j = 0; j < nIn; ++j)
        {
            DevFrame* h = nullptr;
            if (!framesIn[j].data)
            {
                for (auto& f : cache_)
                    if (!f.inCall && f.id == framesIn[j].id && f.w == W && f.h == H)
                    {
                        h = &f;
                        break;
                    }
                if (!h)
                    continue;
                h->inCall = true;
                h->used = ++use_;
                ++st.framesHeld;
            }
            if (j == centerIn)
                center = n;
            held[n] = h;
            frames[n++] = framesIn[j];
        }
        st.framesUsed = n;
        const float4* dev[kMaxNeighbours + 1] = {};
        unsigned long long hash[kMaxNeighbours + 1] = {};
        for (int j = 0; j < n; ++j)
        {
            if (held[j])
            {
                dev[j] = held[j]->px.p;
                hash[j] = held[j]->hash;
                continue;
            }
            dev[j] = Acquire(frames[j], &hash[j], &st, err);
            if (!dev[j])
                return Abort();
        }
        cudaStreamSynchronize(nullptr);
        if (n > 1)
        {
            // how much the neighbours differ from the frame (Stats::diffMin)
            const int cnt = std::min(W, 256);
            const size_t off = (size_t)(H / 2) * W + (size_t)(W - cnt) / 2;
            float4 c[256], o[256];
            if (cudaMemcpy(c, dev[center] + off, cnt * sizeof(float4), cudaMemcpyDeviceToHost) == cudaSuccess)
                for (int j = 0; j < n; ++j)
                {
                    if (j == center ||
                        cudaMemcpy(o, dev[j] + off, cnt * sizeof(float4), cudaMemcpyDeviceToHost) != cudaSuccess)
                        continue;
                    double sum = 0;
                    for (int i = 0; i < cnt; ++i)
                        sum += std::fabs(o[i].x - c[i].x) + std::fabs(o[i].y - c[i].y) + std::fabs(o[i].z - c[i].z);
                    const float d = (float)(sum / (3.0 * cnt) * 255.0);
                    st.diffMin = st.diffMin < 0 ? d : std::min(st.diffMin, d);
                    st.diffMax = std::max(st.diffMax, d);
                }
        }
        const auto t1 = Clock::now();
        st.uploadMs = Ms(t0, t1);

        // ---- motion from the frame to each neighbour
        // (also with the temporal step off: the noise profile is measured against a neighbour)
        int nb = 0, nbIdx[kMaxNeighbours];
        for (int j = 0; j < n; ++j)
            if (j != center)
                nbIdx[nb++] = j;
        // nearest first, by HostImage::offset where given (frames named by id
        // that the engine no longer held have dropped out of the array)
        const bool offsets = std::all_of(frames, frames + n, [](const HostImage& f) { return f.offset != kNoOffset; });
        auto dist = [&](int j) {
            return offsets ? std::abs(frames[j].offset - frames[center].offset) : std::abs(j - center);
        };
        auto before = [&](int j) { return offsets ? frames[j].offset < frames[center].offset : j < center; };
        std::stable_sort(nbIdx, nbIdx + nb, [&](int a, int c) { return dist(a) < dist(c); });
        int fw = 1, fh = 1;
        if (nb > 0)
        {
            const bool flowOk = dis_.Setup(W, H, std::min(s.flowWidth, W), s.flowPreset);
            if (flowOk)
            {
                fw = dis_.Fw();
                fh = dis_.Fh();
                dis_.BeginCall();
                for (int j = 0; j < n; ++j)
                {
                    const unsigned long long id = frames[j].id;
                    if (!dis_.Bind(j, id, hash[j], W, H) &&
                        !dis_.Prepare(j, reinterpret_cast<const char*>(dev[j]), (size_t)W * 16, W, H, id, hash[j], err))
                        return Abort();
                }
                for (int k = 0; k < nb; ++k)
                    dis_.Want(center, nbIdx[k]);
            }
            for (int k = 0; k < nb; ++k)
            {
                if (!flow_[k].Ensure((size_t)fw * fh))
                    return Abort(err, "out of GPU memory");
                if (flowOk)
                {
                    if (!dis_.Compute(center, nbIdx[k], s.refineEdges, 1.0f, false, reinterpret_cast<char*>(flow_[k].p),
                                      (size_t)fw * sizeof(float2), err))
                        return Abort();
                }
                else
                    cudaMemsetAsync(flow_[k].p, 0, (size_t)fw * fh * sizeof(float2));
            }
        }
        cudaStreamSynchronize(nullptr);
        const auto t2 = Clock::now();
        st.flowMs = Ms(t1, t2);

        // ---- frame and warped neighbours in Y, Cb, Cr
        if (!cur_.Ensure(N) || !fused_.Ensure(N) || !band_.Ensure(N) || !diff_.Ensure(N) || !lut_.Ensure(kLutSize))
            return Abort(err, "out of GPU memory");
        KToYcc<<<g, b>>>(dev[center], W, H, cur_.p);
        for (int k = 0; k < nb; ++k)
        {
            if (!wrp_[k].Ensure(N) || !err_[k].Ensure(N))
                return Abort(err, "out of GPU memory");
            KWarp<<<g, b>>>(dev[nbIdx[k]], W, H, flow_[k].p, fw, fh, wrp_[k].p);
        }

        // pyramid sizes (all kLevels kept; nLev of them used)
        const int nLev = s.levels > 0 ? std::min(s.levels, kLevels) : PyramidLevels(W, H);
        int lw[kLevels + 1], lh[kLevels + 1];
        lw[0] = W;
        lh[0] = H;
        for (int l = 1; l <= kLevels; ++l)
        {
            lw[l] = (lw[l - 1] + 1) / 2;
            lh[l] = (lh[l - 1] + 1) / 2;
            if (!pyr_[l].Ensure((size_t)lw[l] * lh[l]))
                return Abort(err, "out of GPU memory");
        }
        for (int l = 0; l < kLevels; ++l)
            if (!rec_[l].Ensure((size_t)lw[l] * lh[l]))
                return Abort(err, "out of GPU memory");

        // ---- noise profile: against the nearest neighbour before the frame
        // and the nearest after it (a neighbour from another shot, or from
        // past the end of the clip, reads far too high: then the lower one),
        // corrected for noise the codec carries from frame to frame
        if (profiles_.size() > 64 && !profiles_.count(s.profileKey))
            profiles_.clear();
        Profile& profile = profiles_[s.profileKey];
        bool carryKnown = false; // the clip's codec carry (luma, whole signal), for the temporal step
        float carryR = 0;
        if (nb > 0)
        {
            // index into nbIdx: nearest and second nearest, before and after
            int side[2] = {-1, -1}, side2[2] = {-1, -1};
            for (int k = 0; k < nb; ++k)
            {
                const int sd = before(nbIdx[k]) ? 0 : 1;
                if (side[sd] < 0)
                    side[sd] = k;
                else if (side2[sd] < 0)
                    side2[sd] = k;
            }
            Profile m[2];
            for (int sd = 0; sd < 2; ++sd)
                if (side[sd] >= 0 && !MeasureProfile(wrp_[side[sd]].p, W, H, lw, lh, nLev, s.rmsEstimate, &m[sd], err))
                    return Abort();
            // Noise the codec carries from frame to frame (long GOP: blocks
            // copied from the frame before) is missing from the difference of
            // neighbouring frames: on a camera test clip a third of it reappears in the next
            // frame and the difference read 20% low, all channels; 2 frames
            // apart 6% low, 4 apart right. With correlation r^d at d frames
            // apart, the readings at 1 and 2 frames give r = (s2 / s1)^2 - 1
            // and the noise s1 / sqrt(1 - r). Per pyramid level from luma (the
            // codec treats the levels differently; chroma is too coarse to
            // tell), applied to all three channels. A property of the clip:
            // measured on every 4th call (two more profiles cost about 2 ms
            // at 1080p) and kept per profile key in between.
            if (carries_.size() > 64 && !carries_.count(s.profileKey))
                carries_.clear();
            Carry& carry = carries_[s.profileKey];
            const bool measureCarry = s.carryCorrection && offsets && (!carry.valid || carry.calls % 4 == 0);
            ++carry.calls;
            bool carryFrom[2] = {false, false}; // sides measured 1 and 2 frames away
            Profile m2[2];
            if (measureCarry)
                for (int sd = 0; sd < 2; ++sd)
                    if (m[sd].valid && side2[sd] >= 0 && dist(nbIdx[side[sd]]) == 1 && dist(nbIdx[side2[sd]]) == 2)
                    {
                        if (!MeasureProfile(wrp_[side2[sd]].p, W, H, lw, lh, nLev, s.rmsEstimate, &m2[sd], err))
                            return Abort();
                        carryFrom[sd] = m2[sd].valid;
                    }
            // Both sides agree (within 1.5x): their mean. Always taking the
            // lower one read about 10% low on long-GOP footage, whose frames
            // differ in how much noise the codec left them, and the temporal
            // step then found a quarter fewer matches (camera test clip, 2 Dec 2026).
            // Far apart: one side is another shot (or past the clip's end).
            Profile best;
            bool used[2] = {m[0].valid, m[1].valid};
            if (m[0].valid && m[1].valid)
            {
                const float l0 = Level(m[0]), l1 = Level(m[1]);
                if (std::max(l0, l1) > 1.5f * std::min(l0, l1))
                {
                    best = l0 < l1 ? m[0] : m[1];
                    used[l0 < l1 ? 1 : 0] = false;
                }
                else
                {
                    best = m[0];
                    for (int c = 0; c < 3; ++c)
                        for (int bin = 0; bin < kBins; ++bin)
                        {
                            best.total[c][bin] = 0.5f * (m[0].total[c][bin] + m[1].total[c][bin]);
                            for (int l = 0; l < kLevels; ++l)
                                best.band[l][c][bin] = 0.5f * (m[0].band[l][c][bin] + m[1].band[l][c][bin]);
                        }
                }
            }
            else
                best = m[0].valid ? m[0] : m[1];
            // the carry, from the sides the profile came from; a side whose
            // second neighbour reads far higher (another shot 2 frames away,
            // motion the flow missed) is left out
            {
                double ratio[kLevels + 1] = {};
                int sides = 0;
                for (int sd = 0; sd < 2; ++sd)
                {
                    if (!used[sd] || !carryFrom[sd])
                        continue;
                    const double r0 = Sq(LevelAt(m2[sd], 0) / std::max(LevelAt(m[sd], 0), 1e-9f));
                    if (r0 > 1.8)
                        continue;
                    for (int lev = 0; lev <= nLev; ++lev)
                        ratio[lev] += Sq(LevelAt(m2[sd], lev) / std::max(LevelAt(m[sd], lev), 1e-9f));
                    ++sides;
                }
                if (sides)
                {
                    // each new reading half way in: one frame's reading is noisy
                    for (int lev = 0; lev <= nLev; ++lev)
                    {
                        const float r = (float)std::min(std::max(ratio[lev] / sides - 1.0, 0.0), 0.6);
                        carry.r[lev] = carry.valid ? 0.5f * (carry.r[lev] + r) : r;
                    }
                    carry.valid = true;
                }
            }
            if (s.carryCorrection && carry.valid)
            {
                st.carry = carry.r[0];
                carryKnown = true;
                carryR = carry.r[0];
                float corr[kLevels + 1];
                for (int lev = 0; lev <= kLevels; ++lev)
                    corr[lev] = 1.0f / std::sqrt(1.0f - carry.r[lev]);
                for (int c = 0; c < 3; ++c)
                    for (int bin = 0; bin < kBins; ++bin)
                    {
                        best.total[c][bin] *= corr[0];
                        for (int l = 0; l < kLevels; ++l)
                            best.band[l][c][bin] *= corr[1 + l];
                    }
            }
            if (best.valid)
            {
                if (!profile.valid || s.profileRate >= 1.0f)
                    profile = best;
                else
                {
                    const float a = std::max(s.profileRate, 0.0f);
                    for (int c = 0; c < 3; ++c)
                        for (int bin = 0; bin < kBins; ++bin)
                        {
                            profile.total[c][bin] += a * (best.total[c][bin] - profile.total[c][bin]);
                            for (int l = 0; l < kLevels; ++l)
                                profile.band[l][c][bin] += a * (best.band[l][c][bin] - profile.band[l][c][bin]);
                        }
                }
            }
        }
        cudaStreamSynchronize(nullptr);
        const auto t3 = Clock::now();
        st.profileMs = Ms(t2, t3);

        const bool haveProfile = profile.valid;
        if (haveProfile)
        {
            float lut[kLutSize];
            std::memcpy(lut, profile.total, sizeof(profile.total));
            std::memcpy(lut + 3 * kBins, profile.band, sizeof(profile.band));
            if (cudaMemcpy(lut_.p, lut, sizeof(lut), cudaMemcpyHostToDevice) != cudaSuccess)
                return Abort(err, "profile upload failed");
        }

        // ---- temporal fusion (without a profile: the frame as it is, nothing removed)
        float minShare = 1.0f;
        {
            FuseIn in = {};
            const int nFuse = haveProfile && s.useTemporal ? nb : 0;
            in.n = nFuse;
            // Noise the codec carried from frame to frame does not average
            // out: with carry r between neighbouring frames (r^d at d apart),
            // all 5 frames used leave 38% of the variance at r = 0.4, not 20%.
            // The spatial step cleans for what the share says is left (on
            // a camera test clip the fine noise left after both steps was the largest part
            // of what still moved; 3 Dec 2026).
            const float rho = s.carryCorrection && s.carryShare && carryKnown ? carryR : 0.0f;
            int rel[kMaxNeighbours]; // frames from the frame
            for (int k = 0; k < nFuse; ++k)
            {
                KErrH<<<g, b>>>(cur_.p, wrp_[k].p, W, H, lut_.p, err_[k].p);
                in.wrp[k] = wrp_[k].p;
                in.err[k] = err_[k].p;
                const int j = nbIdx[k];
                rel[k] = offsets ? frames[j].offset - frames[center].offset : j - center;
                in.cc[k] = std::pow(rho, (float)std::abs(rel[k]));
            }
            float all = 1.0f; // the share with every neighbour fully used
            for (int k = 0; k < nFuse; ++k)
            {
                all += 2.0f * in.cc[k];
                for (int j = 0; j < nFuse; ++j)
                {
                    in.cn[k][j] = j == k ? 1.0f : std::pow(rho, (float)std::abs(rel[k] - rel[j]));
                    all += in.cn[k][j];
                }
            }
            const float t = std::max(s.temporal, 0.01f);
            const float invY = 1.0f / std::max(s.luma * s.luma, 1e-12f), invC = 1.0f / std::max(s.chroma * s.chroma, 1e-12f);
            KFuse<<<g, b>>>(cur_.p, in, W, H, lut_.p, 1.0f + 0.5f * t, 0.5f * t, 1.0f + 3.5f * t, 2.0f * t, invY, invC,
                            fused_.p);
            if (nFuse > 0)
            {
                minShare = all / ((nFuse + 1.0f) * (nFuse + 1.0f));
                // the share smoothed for the spatial step (KShareH): 7 x 7 at
                // 1080p, 13 x 13 at UHD
                const int R = s.shareRadius >= 0 ? s.shareRadius : std::min(std::max(W / 640, 2), 6);
                if (R > 0)
                {
                    if (!shareTmp_.Ensure(N))
                        return Abort(err, "out of GPU memory");
                    KShareH<<<g, b>>>(fused_.p, W, H, R, shareTmp_.p);
                    KShareV<<<g, b>>>(shareTmp_.p, W, H, R, fused_.p);
                }
            }
        }
        const float4* result = fused_.p; // Y,Cb,Cr; w = variance share
        cudaStreamSynchronize(nullptr);
        const auto t4 = Clock::now();
        st.temporalMs = Ms(t3, t4);

        // ---- spatial clean-up on the pyramid of the fused frame
        if (haveProfile && s.useSpatial)
        {
            const float4* G[kLevels + 1];
            G[0] = fused_.p;
            for (int l = 1; l <= nLev; ++l)
            {
                KDown<<<Grid(lw[l], lh[l], b), b>>>(G[l - 1], lw[l - 1], lh[l - 1], pyr_[l].p, lw[l], lh[l]);
                G[l] = pyr_[l].p;
            }
            const float kY = s.beta * s.luma * s.luma, kC = s.beta * s.chroma * s.chroma;
            const float moveK = std::max(s.movingSpatial, 0.0f) * std::max(s.movingSpatial, 0.0f) - 1.0f;
            const float capK = s.movingCap > 0 ? s.movingCap * s.movingCap : 1e30f;
            const float4* recC = G[nLev];
            for (int l = nLev - 1; l >= 0; --l)
            {
                const dim3 gl = Grid(lw[l], lh[l], b);
                const float band = std::max(s.band[l], 0.0f), kb = band * band;
                const float sharp = l == 0 ? s.sharpen : l == 1 ? 0.5f * s.sharpen : 0.0f;
                KBand<<<gl, b>>>(G[l], lw[l], lh[l], G[l + 1], lw[l + 1], lh[l + 1], band_.p);
                KShrink<<<gl, b>>>(band_.p, G[l], lw[l], lh[l], recC, lw[l + 1], lh[l + 1],
                                   lut_.p + (size_t)(1 + l) * 3 * kBins, kY * kb, s.bandChroma ? kC * kb : kC,
                                   std::max(sharp, 0.0f), minShare, moveK, capK, std::max(s.chromaGuide, 0.0f),
                                   rec_[l].p);
                recC = rec_[l].p;
            }
            result = rec_[0].p;
        }
        cudaStreamSynchronize(nullptr);
        const auto t5 = Clock::now();
        st.spatialMs = Ms(t4, t5);

        // ---- out (a bottom-up host image: written upside down into the staging block;
        //      a frame on the device: written straight into it)
        const size_t outLen = (size_t)W * (out.isFloat ? 16 : 4);
        if ((!out.onDevice && !stageOut_.Ensure(outLen * H)) || !sum_.Ensure(1))
            return Abort(err, "out of GPU memory");
        if (out.onDevice)
            KFinish<<<g, b>>>(result, dev[center], W, H, s.amount, s.view, minShare, static_cast<char*>(out.data),
                              out.rowBytes, out.isHalf ? 2 : 1, 0);
        else
        {
            const bool flip = BottomUp(out.rowBytes);
            KFinish<<<g, b>>>(result, dev[center], W, H, s.amount, s.view, minShare,
                              flip ? stageOut_.p + (size_t)(H - 1) * outLen : stageOut_.p,
                              flip ? (size_t)(-(ptrdiff_t)outLen) : outLen, out.isFloat ? 1 : 0, out.argb ? 1 : 0);
        }
        cudaMemsetAsync(sum_.p, 0, sizeof(float));
        KSumShare<<<256, 256>>>(result, N, sum_.p);
        float sum = 0;
        cudaMemcpy(&sum, sum_.p, sizeof(float), cudaMemcpyDeviceToHost);
        if (minShare < 1.0f)
            st.support = (float)((1.0 - sum / (double)N) / (1.0 - minShare));
        const cudaError_t ce =
            out.onDevice ? cudaStreamSynchronize(nullptr)
                         : cudaMemcpy2D(const_cast<void*>(BlockStart(out.data, out.rowBytes, H)),
                                        AbsPitch(out.rowBytes), stageOut_.p, outLen, outLen, H,
                                        cudaMemcpyDeviceToHost);
        const cudaError_t le = cudaGetLastError();
        if (ce != cudaSuccess || le != cudaSuccess)
            return Abort(err, cudaGetErrorString(ce != cudaSuccess ? ce : le));
        const auto t6 = Clock::now();
        st.downloadMs = Ms(t5, t6);
        st.totalMs = Ms(tCall, t6);
        if (stats)
            *stats = st;
        return true;
    }

private:
    struct DevFrame
    {
        DBuf<float4> px;
        unsigned long long id = 0, hash = 0;
        int w = 0, h = 0;
        unsigned used = 0;
        bool inCall = false;
    };

    // For the length of a call: the host's exclusive access to the device (on
    // a host device), our context pushed on this thread, device memory from
    // the host. Every call is synchronous, so nothing of ours is still running
    // on the GPU when the host gets the device back. As in OneEighty.
    struct Bind
    {
        CudaEngine& e;
        bool ok = false;
        bool acquired = false;
        explicit Bind(CudaEngine& eng) : e(eng)
        {
            if (e.host_ && !(acquired = e.host_->Acquire()))
                return;
            if (cuCtxPushCurrent(e.ctx_) != CUDA_SUCCESS)
                return;
            oe::gpu::tlHost = e.host_;
            ok = true;
        }
        ~Bind()
        {
            if (ok)
            {
                cudaStreamSynchronize(nullptr);
                oe::gpu::tlHost = nullptr;
                CUcontext dummy;
                cuCtxPopCurrent(&dummy);
            }
            if (acquired)
                e.host_->Release();
        }
        const char* Error() const
        {
            return e.host_ && !acquired ? "no exclusive access to the host's GPU" : "cuCtxPushCurrent failed";
        }
    };

    static bool Fail(std::string* err, const char* msg)
    {
        if (err)
            *err = msg;
        return false;
    }

    // After a failure part-way: the kept frames may hold anything.
    bool Abort(std::string* err = nullptr, const char* msg = nullptr)
    {
        if (err && msg)
            *err = msg;
        cudaStreamSynchronize(nullptr);
        cudaGetLastError();
        dis_.Forget();
        for (auto& f : cache_)
            f.id = 0;
        return false;
    }

    // One number for "how noisy" a measurement reads: the mean luma level.
    static float Level(const Profile& p) { return LevelAt(p, 0); }
    // luma noise summed over the brightness bands; lev 0 the whole signal, 1 + l pyramid level l
    static float LevelAt(const Profile& p, int lev)
    {
        const float* v = lev == 0 ? p.total[0] : p.band[lev - 1][0];
        float s = 0;
        for (int bin = 0; bin < kBins; ++bin)
            s += v[bin];
        return s;
    }
    static double Sq(double v) { return v * v; }

    // The frame as float4 B,G,R,A on the device: kept from an earlier call
    // (same id and fingerprint) or uploaded.
    const float4* Acquire(const HostImage& img, unsigned long long* hashOut, Stats* st, std::string* err)
    {
        const size_t N = (size_t)img.width * img.height;
        if (img.onDevice)
        {
            // read anew whenever it is handed in; with an id the copy is kept under it
            DevFrame* slot = nullptr;
            if (img.id)
                for (auto& f : cache_)
                    if (!f.inCall && f.id == img.id)
                    {
                        slot = &f;
                        break;
                    }
            if (!slot)
                for (auto& f : cache_)
                    if (!f.inCall && (!slot || f.used < slot->used))
                        slot = &f;
            slot->id = 0;
            if (!slot->px.Ensure(N))
                return Fail(err, "out of GPU memory"), nullptr;
            const dim3 bd(16, 16);
            const dim3 gd = Grid(img.width, img.height, bd);
            if (img.isHalf)
                KLoadH<<<gd, bd>>>(static_cast<const char*>(img.data), img.rowBytes, img.width, img.height, slot->px.p);
            else
                KLoadF<<<gd, bd>>>(static_cast<const char*>(img.data), img.rowBytes, img.width, img.height, slot->px.p);
            // (a number of its own per read: the motion step keeps its work per id and this)
            slot->id = img.id;
            slot->hash = img.id ? 0x8000000000000000ull | ++reads_ : 0;
            *hashOut = slot->hash;
            slot->w = img.width;
            slot->h = img.height;
            slot->inCall = true;
            slot->used = ++use_;
            return slot->px.p;
        }
        const unsigned long long hash = SampleHash(img);
        *hashOut = hash;
        if (img.id)
            for (auto& f : cache_)
                if (!f.inCall && f.id == img.id && f.hash == hash && f.w == img.width && f.h == img.height)
                {
                    f.inCall = true;
                    f.used = ++use_;
                    return f.px.p;
                }
        DevFrame* pick = nullptr;
        for (auto& f : cache_)
            if (!f.inCall && (!pick || f.used < pick->used))
                pick = &f;
        DevFrame& f = *pick; // more entries than frames in a call: one is always free
        f.id = 0;
        const size_t rowLen = (size_t)img.width * (img.isFloat ? 16 : 4);
        if (!f.px.Ensure(N) || !stageIn_.Ensure(rowLen * img.height))
            return Fail(err, "out of GPU memory"), nullptr;
        const cudaError_t e =
            cudaMemcpy2D(stageIn_.p, rowLen, BlockStart(img.data, img.rowBytes, img.height), AbsPitch(img.rowBytes),
                         rowLen, img.height, cudaMemcpyHostToDevice);
        if (e != cudaSuccess)
        {
            if (err)
                *err = std::string("upload failed (") + cudaGetErrorString(e) + ")";
            return nullptr;
        }
        const bool flip = BottomUp(img.rowBytes);
        const unsigned char* base = flip ? stageIn_.p + (size_t)(img.height - 1) * rowLen : stageIn_.p;
        const size_t pitch = flip ? (size_t)(-(ptrdiff_t)rowLen) : rowLen;
        const dim3 b(16, 16);
        if (img.isFloat)
            KLoadF<<<Grid(img.width, img.height, b), b>>>(reinterpret_cast<const char*>(base), pitch, img.width,
                                                          img.height, f.px.p);
        else
            KLoad8<<<Grid(img.width, img.height, b), b>>>(base, pitch, img.width, img.height, img.argb ? 1 : 0, f.px.p);
        // stageIn_ is reused by the next upload: the conversion must be done first
        cudaStreamSynchronize(nullptr);
        f.id = img.id;
        f.hash = hash;
        f.w = img.width;
        f.h = img.height;
        f.inCall = true;
        f.used = ++use_;
        ++st->framesUploaded;
        return f.px.p;
    }

    // Standard deviation of a difference from the histogram of its |value|
    // (kHist cells up to kHistMax; the last cell also holds everything above).

    // The median: median |d| = 0.6745 sigma_d. Robust against what is left of
    // the picture, but it snaps to the source's code steps: 10-bit footage
    // with chroma noise of about one step (an S-Log3 camera clip) read Cb at exactly
    // one step in every brightness band, and Cr a third low.
    static double SigmaMedian(const unsigned* h, unsigned long long count)
    {
        const double half = count * 0.5;
        double acc = 0, med = kHistMax;
        for (int q = 0; q < kHist; ++q)
        {
            if (acc + h[q] >= half)
            {
                med = (q + (h[q] ? (half - acc) / h[q] : 0.5)) * (kHistMax / kHist);
                break;
            }
            acc += h[q];
        }
        return med * 1.4826;
    }

    // The RMS of the values below 3 sigma, sigma from the estimate before
    // (a few rounds), corrected for the part of a normal distribution the cut
    // leaves out. Code steps do not bias it, and the cut keeps what is left of
    // the picture (motion the flow missed) out. On a camera clip's plain wall it agrees
    // with the noise measured against a 40-frame mean.
    static double SigmaRms(const unsigned* h)
    {
        const double cell = (double)kHistMax / kHist;
        // variance of a normal cut at +-a sigma, as a share of the whole
        auto kept = [](double a) {
            if (a > 8)
                return 1.0;
            const double e = std::erf(a * 0.70710678);
            return e > 1e-9 ? std::max(1.0 - 2.0 * a * 0.39894228 * std::exp(-0.5 * a * a) / e, 1e-3) : 1e-3;
        };
        int qCut = kHist - 1; // the overflow cell never counts
        double sd = 0;
        for (int round = 0; round < 8; ++round)
        {
            double n = 0, s2 = 0;
            for (int q = 0; q < qCut; ++q)
            {
                const double v = (q + 0.5) * cell;
                n += h[q];
                s2 += h[q] * v * v;
            }
            if (n <= 0)
                return sd > 0 ? sd : kHistMax;
            const double r2 = s2 / n, cut = qCut * cell;
            double s = std::sqrt(r2);
            for (int k = 0; k < 30; ++k)
                s = std::sqrt(r2 / kept(cut / std::max(s, 1e-12)));
            sd = s;
            const int next = std::min(kHist - 1, std::max(1, (int)std::ceil(3.0 * sd / cell)));
            if (next == qCut)
                break;
            qCut = next;
        }
        return sd;
    }

    // Noise level per band / channel / brightness from cur_ - a warped
    // neighbour: the difference of two frames that show the same thing carries
    // twice the noise variance and (where the motion is right) nothing else.
    // Robust against what is left of the picture: the median of |difference|.
    // m->valid stays false when the frame gives too little to measure.
    bool MeasureProfile(const float4* wrp, int W, int H, const int* lw, const int* lh, int nLev, bool rms, Profile* m,
                        std::string* err)
    {
        const dim3 b(16, 16);
        const size_t cells = (size_t)3 * kBins * kHist, all = cells * (kLevels + 1);
        if (!hist_.Ensure(all))
            return Fail(err, "out of GPU memory");
        cudaMemsetAsync(hist_.p, 0, all * sizeof(unsigned));
        KDiff<<<Grid(W, H, b), b>>>(cur_.p, wrp, W, H, diff_.p);
        const float4* G[kLevels + 1];
        G[0] = diff_.p;
        for (int l = 1; l <= nLev; ++l)
        {
            KDown<<<Grid(lw[l], lh[l], b), b>>>(G[l - 1], lw[l - 1], lh[l - 1], pyr_[l].p, lw[l], lh[l]);
            G[l] = pyr_[l].p;
        }
        const int stride0 = (size_t)W * H > 1500000 ? 2 : 1;
        KHist<<<Grid((W + stride0 - 1) / stride0, (H + stride0 - 1) / stride0, b), b>>>(G[0], W, H, nullptr, 0, 0,
                                                                                        stride0, hist_.p);
        for (int l = 0; l < nLev; ++l)
        {
            const int stride = l == 0 ? stride0 : 1;
            KHist<<<Grid((lw[l] + stride - 1) / stride, (lh[l] + stride - 1) / stride, b), b>>>(
                G[l], lw[l], lh[l], G[l + 1], lw[l + 1], lh[l + 1], stride, hist_.p + cells * (1 + l));
        }
        histHost_.resize(all);
        if (cudaMemcpy(histHost_.data(), hist_.p, all * sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess)
            return Fail(err, "histogram download failed");

        for (int lev = 0; lev <= nLev; ++lev)
            for (int c = 0; c < 3; ++c)
            {
                float* dst = lev == 0 ? m->total[c] : m->band[lev - 1][c];
                bool have[kBins];
                int nHave = 0;
                // a level's cell count shrinks 4x per level: fewer samples needed further down
                const unsigned long long need = lev <= 1 ? 2000 : std::max(100, 2000 >> (2 * (lev - 1)));
                for (int bin = 0; bin < kBins; ++bin)
                {
                    const unsigned* h = histHost_.data() + cells * lev + (size_t)(c * kBins + bin) * kHist;
                    unsigned long long count = 0;
                    for (int q = 0; q < kHist; ++q)
                        count += h[q];
                    have[bin] = count >= need;
                    if (!have[bin])
                        continue;
                    ++nHave;
                    // sigma_d of the difference; sigma_d = sqrt(2) sigma
                    const double sd = rms ? SigmaRms(h) : SigmaMedian(h, count);
                    dst[bin] = (float)(sd * (1.0 / 1.41421356));
                }
                if (!nHave)
                    return true; // not measurable: m->valid stays false
                for (int bin = 0; bin < kBins; ++bin) // brightness bands the frame lacks: the nearest one it has
                    if (!have[bin])
                    {
                        int best = -1;
                        for (int o = 0; o < kBins; ++o)
                            if (have[o] && (best < 0 || std::abs(o - bin) < std::abs(best - bin)))
                                best = o;
                        dst[bin] = dst[best];
                    }
                for (int bin = 0; bin < kBins; ++bin)
                    dst[bin] = std::max(dst[bin], 1e-4f);
            }
        m->valid = true;
        return true;
    }

    mutable std::mutex mutex_;
    CUcontext ctx_ = nullptr;    // the host's context, or our own on device 0; used only pushed
    HostDevice* host_ = nullptr; // set: ctx_ is the host's
    std::string desc_;
    oe::gpu::dis::DisFlow dis_;
    DevFrame cache_[kMaxNeighbours + 3];
    unsigned use_ = 0;
    unsigned long long reads_ = 0;
    DBuf<float4> cur_, fused_, band_, diff_;
    DBuf<float4> wrp_[kMaxNeighbours];
    DBuf<float> err_[kMaxNeighbours];
    DBuf<float2> flow_[kMaxNeighbours];
    DBuf<float4> pyr_[kLevels + 1], rec_[kLevels];
    DBuf<unsigned char> stageIn_;
    DBuf<char> stageOut_;
    DBuf<unsigned> hist_;
    DBuf<float> lut_, sum_, shareTmp_;
    std::vector<unsigned> histHost_;
    std::map<unsigned long long, Profile> profiles_;
    // frame-to-frame noise correlation per profile key (Settings::carryCorrection)
    struct Carry
    {
        float r[kLevels + 1] = {}; // [0] whole signal, [1 + l] pyramid level l
        bool valid = false;
        unsigned calls = 0;
    };
    std::map<unsigned long long, Carry> carries_;
};

} // namespace

std::unique_ptr<Engine> Engine::Create(std::string* err)
{
    auto e = std::make_unique<CudaEngine>();
    if (!e->Init(nullptr, err))
        return nullptr;
    return e;
}

std::unique_ptr<Engine> Engine::CreateOnHostDevice(HostDevice* dev, std::string* err)
{
    if (!dev)
    {
        if (err)
            *err = "no host device";
        return nullptr;
    }
    auto e = std::make_unique<CudaEngine>();
    if (!e->Init(dev, err))
        return nullptr;
    return e;
}

} // namespace pn::gpu
