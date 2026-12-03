// Copied from OneEighty (plugin/gpu/DisFlowCuda.cuh, MIT, thinkvp; DIS ported
// from OpenCV, Apache 2.0). Only change: DisFlow::kSlots 4 -> 8. Included by
// GpuDenoise.cu, which supplies oe::gpu::DevAlloc / DevFree.
//
// GPU motion estimation for Quality Normal / High (CUDA). Included by
// GpuMotionBlur.cu (one translation unit, so build.bat is unchanged).
//
// Same pipeline as the CPU path (EstimateFlow in MotionBlur.cpp), on frames
// already on the GPU:
//   1. area downscale to the analysis size (960 px wide), 8-bit luma and a
//      3x3-smoothed 8-bit colour copy (GrayOf / ColorOf)
//   2. OpenCV DIS (Kroeger et al. 2016) as in OpenCV 4.x modules/video
//      (dis_flow.cpp, Apache 2.0): luma pyramid, per level
//        - patch inverse search (8x8 patches, mean-normalised SSD, inverse-
//          compositional Gauss-Newton) in the CPU version's order: 8 stripes
//          swept forward and back, each patch starting from the best of its
//          own and its finished neighbours' motion; run as a wavefront
//          (KPatchSearch). OpenCV's OpenCL kernels (row scans, then
//          Gauss-Newton in parallel) were tried first: 0.6-0.8 dB worse on
//          the synthetic tests, mostly at moving objects' outlines
//        - densification (patches blended by 1 / photometric error)
//        - variational refinement (variational_refinement.cpp: colour and
//          gradient constancy + smoothness, fixed-point iterations with
//          red-black SOR); OpenCV runs this part on the CPU even in its
//          OpenCL path
//   3. motion-boundary clean-up (RefineFlowEdges in MotionBlur.cpp)

#pragma once

namespace oe::gpu::dis
{

constexpr int kPsz = 8; // patch size (every OpenCV preset uses 8)
constexpr int kMaxLevels = 10;

struct Params
{
    int finest, stride, gdIter, varIter;
};

// cv::DISOpticalFlow::create(preset): 0 ULTRAFAST, 1 FAST, 2 MEDIUM
inline Params Preset(int preset)
{
    if (preset <= 0)
        return {2, 4, 12, 0};
    if (preset == 1)
        return {2, 4, 16, 5};
    return {1, 3, 25, 5};
}

// variational refinement (DIS settings: alpha 20, gamma 10, delta 5, epsilon
// 0.01; VariationalRefinement defaults: zeta 0.1, omega 1.6; 5 SOR iterations)
constexpr float kVrAlpha = 20.0f, kVrGamma = 10.0f, kVrDelta = 5.0f, kVrEps = 0.01f, kVrZeta = 0.1f,
                kVrOmega = 1.6f;
constexpr int kVrSor = 5;

// ---------------------------------------------------------------- helpers
__device__ __forceinline__ float At(const float* img, int w, int h, int x, int y)
{
    x = min(max(x, 0), w - 1);
    y = min(max(y, 0), h - 1);
    return img[y * w + x];
}

__device__ __forceinline__ int Reflect101(int i, int n)
{
    if (n == 1)
        return 0;
    if (i < 0)
        i = -i;
    if (i >= n)
        i = 2 * n - 2 - i;
    return i;
}

__device__ __forceinline__ float Round255(float v01) { return floorf(fminf(fmaxf(v01, 0.0f), 1.0f) * 255.0f + 0.5f); }

__device__ __forceinline__ float WarpSum(float v)
{
    for (int o = 16; o > 0; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Bilinear with replicated borders (remap BORDER_REPLICATE).
__device__ __forceinline__ float BilinearClamp(const float* img, int w, int h, float x, float y)
{
    x = fminf(fmaxf(x, 0.0f), (float)(w - 1));
    y = fminf(fmaxf(y, 0.0f), (float)(h - 1));
    const int x0 = (int)x, y0 = (int)y;
    const int x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
    const float fx = x - x0, fy = y - y0;
    return (1 - fy) * ((1 - fx) * img[y0 * w + x0] + fx * img[y0 * w + x1]) +
           fy * ((1 - fx) * img[y1 * w + x0] + fx * img[y1 * w + x1]);
}

// ------------------------------------------------- analysis-size images
// Area average of the float BGRA frame over each analysis pixel's footprint,
// rounded to 8 bit per channel as cv::resize(INTER_AREA) on 8-bit frames
// gives; then luma as GrayOf (77/150/29 of 256) and the colour copy.
__global__ void KAreaFrame(const char* frame, size_t pitch, int W, int H, int fw, int fh, float* gray,
                           uchar4* colour)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= fw || y >= fh)
        return;
    const float sx = (float)W / fw, sy = (float)H / fh;
    const float x0 = x * sx, x1 = fminf((x + 1) * sx, (float)W), y0 = y * sy, y1 = fminf((y + 1) * sy, (float)H);
    float b = 0, g = 0, r = 0, wsum = 0;
    for (int iy = (int)y0; iy < (int)ceilf(y1); ++iy)
    {
        const float wy = fminf(iy + 1.0f, y1) - fmaxf((float)iy, y0);
        const float4* row = reinterpret_cast<const float4*>(frame + (size_t)iy * pitch);
        for (int ix = (int)x0; ix < (int)ceilf(x1); ++ix)
        {
            const float wgt = wy * (fminf(ix + 1.0f, x1) - fmaxf((float)ix, x0));
            const float4 p = row[ix]; // x=B y=G z=R
            b += wgt * fminf(fmaxf(p.x, 0.0f), 1.0f);
            g += wgt * fminf(fmaxf(p.y, 0.0f), 1.0f);
            r += wgt * fminf(fmaxf(p.z, 0.0f), 1.0f);
            wsum += wgt;
        }
    }
    const float inv = 1.0f / fmaxf(wsum, 1e-12f);
    const int B8 = (int)Round255(b * inv), G8 = (int)Round255(g * inv), R8 = (int)Round255(r * inv);
    gray[y * fw + x] = (float)((77 * R8 + 150 * G8 + 29 * B8 + 128) >> 8);
    colour[y * fw + x] = make_uchar4((unsigned char)B8, (unsigned char)G8, (unsigned char)R8, 0);
}

// cv::blur 3x3 (BORDER_REFLECT_101), rounded to 8 bit.
__global__ void KBox3(const uchar4* src, int w, int h, uchar4* dst)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;
    int b = 0, g = 0, r = 0;
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx)
        {
            const uchar4 p = src[Reflect101(y + dy, h) * w + Reflect101(x + dx, w)];
            b += p.x;
            g += p.y;
            r += p.z;
        }
    dst[y * w + x] = make_uchar4((unsigned char)((b * 2 + 9) / 18), (unsigned char)((g * 2 + 9) / 18),
                                 (unsigned char)((r * 2 + 9) / 18), 0);
}

// Area downscale of an 8-bit luma image (values 0..255 in float), rounded.
__global__ void KAreaGray(const float* src, int sw, int sh, float* dst, int dw, int dh)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dw || y >= dh)
        return;
    const float sx = (float)sw / dw, sy = (float)sh / dh;
    const float x0 = x * sx, x1 = fminf((x + 1) * sx, (float)sw), y0 = y * sy, y1 = fminf((y + 1) * sy, (float)sh);
    float acc = 0, wsum = 0;
    for (int iy = (int)y0; iy < (int)ceilf(y1); ++iy)
    {
        const float wy = fminf(iy + 1.0f, y1) - fmaxf((float)iy, y0);
        for (int ix = (int)x0; ix < (int)ceilf(x1); ++ix)
        {
            const float wgt = wy * (fminf(ix + 1.0f, x1) - fmaxf((float)ix, x0));
            acc += wgt * src[iy * sw + ix];
            wsum += wgt;
        }
    }
    dst[y * dw + x] = floorf(acc / fmaxf(wsum, 1e-12f) + 0.5f);
}

// cv::spatialGradient: 3x3 Sobel, BORDER_REFLECT_101 (unnormalised, as DIS uses it).
__global__ void KSobel(const float* I, int w, int h, float* gx, float* gy)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;
    const int xm = Reflect101(x - 1, w), xp = Reflect101(x + 1, w), ym = Reflect101(y - 1, h), yp = Reflect101(y + 1, h);
    const float a = I[ym * w + xm], b = I[ym * w + x], c = I[ym * w + xp];
    const float d = I[y * w + xm], f = I[y * w + xp];
    const float g = I[yp * w + xm], hh = I[yp * w + x], k = I[yp * w + xp];
    gx[y * w + x] = (c - a) + 2.0f * (f - d) + (k - g);
    gy[y * w + x] = (g - a) + 2.0f * (hh - b) + (k - c);
}

// ------------------------------------------------- several flows at once
// One output frame needs four to six motion estimates between its frames
// (two-sided motion: each of A and B against both its neighbours, forward and
// back). Run one after another they took ~4.5 ms each on any recent GPU: the
// work is ~380 small kernel launches per estimate and a patch search that is
// serial by nature, not arithmetic. So the kernels of an estimate take a
// batch: the flow's index comes from the grid (blockIdx.z, or .y on the 1-D
// grids), its frames from BatchIn / BatchOut, and its scratch data sits at
// index * (elements per flow at this level) in the shared buffers. Every flow
// is computed exactly as on its own; only the number of launches changes.
// (The kernels add the flow's offset to their element index rather than to
// the buffer pointers: shifting the pointers of VarBufs made the solver
// kernels ~70% slower per launch, the struct no longer living in registers.)
constexpr int kMaxBatch = 6;

struct BatchIn
{
    const float* I0[kMaxBatch]; // luma of the frame the motion starts from
    const float* I1[kMaxBatch]; // ... and of the frame it leads to
    const float* gx[kMaxBatch]; // gradients of I0
    const float* gy[kMaxBatch];
};

struct BatchOut
{
    float2* p[kMaxBatch];
};

// ------------------------------------------------- patch inverse search
// Sums over each patch of Ix^2, Iy^2, IxIy, Ix, Iy.
__global__ void KStructure(BatchIn in, int w, int ws, int hs, int stride, float* xx, float* yy, float* xy, float* sx,
                           float* sy)
{
    const int js = blockIdx.x * blockDim.x + threadIdx.x, is = blockIdx.y * blockDim.y + threadIdx.y;
    if (js >= ws || is >= hs)
        return;
    const float* gx = in.gx[blockIdx.z];
    const float* gy = in.gy[blockIdx.z];
    const int i = is * stride, j = js * stride;
    float a = 0, b = 0, c = 0, d = 0, e = 0;
    for (int r = 0; r < kPsz; ++r)
        for (int q = 0; q < kPsz; ++q)
        {
            const float X = gx[(i + r) * w + j + q], Y = gy[(i + r) * w + j + q];
            a += X * X;
            b += Y * Y;
            c += X * Y;
            d += X;
            e += Y;
        }
    const int k = blockIdx.z * ws * hs + is * ws + js;
    xx[k] = a;
    yy[k] = b;
    xy[k] = c;
    sx[k] = d;
    sy[k] = e;
}

struct Bilin
{
    int iy, ix;
    float w00, w01, w10, w11;
};

// Where patch (i, j) of I0 lands in I1 for motion U (OpenCV clamps the patch
// to at most psz-1 pixels outside I1; samples there are replicated borders).
__device__ __forceinline__ Bilin PatchPos(int i, int j, float2 U, int w, int h)
{
    const float y = fminf(fmaxf(i + U.y, -(kPsz - 1.0f)), h - 1.0f);
    const float x = fminf(fmaxf(j + U.x, -(kPsz - 1.0f)), w - 1.0f);
    const float y0 = floorf(y), x0 = floorf(x);
    const float di = y - y0, dj = x - x0;
    return {(int)y0, (int)x0, (1 - di) * (1 - dj), (1 - di) * dj, di * (1 - dj), di * dj};
}

__device__ __forceinline__ float PatchDiff(const float* I0, const float* I1, int w, int h, int i, int j, const Bilin& p,
                                           int r, int c)
{
    const float v = p.w00 * At(I1, w, h, p.ix + c, p.iy + r) + p.w01 * At(I1, w, h, p.ix + c + 1, p.iy + r) +
                    p.w10 * At(I1, w, h, p.ix + c, p.iy + r + 1) + p.w11 * At(I1, w, h, p.ix + c + 1, p.iy + r + 1);
    return v - I0[(i + r) * w + j + c];
}

// Mean-normalised SSD of a patch, computed by a whole warp (2 pixels per lane).
__device__ float WarpPatchSSD(const float* I0, const float* I1, int w, int h, int i, int j, float2 U, int lane)
{
    const Bilin p = PatchPos(i, j, U, w, h);
    float sd = 0, sq = 0;
    for (int k = lane; k < kPsz * kPsz; k += 32)
    {
        const float v = PatchDiff(I0, I1, w, h, i, j, p, k / kPsz, k % kPsz);
        sd += v;
        sq += v * v;
    }
    sd = WarpSum(sd);
    sq = WarpSum(sq);
    return sq - sd * sd * (1.0f / (kPsz * kPsz));
}

// Patch inverse search exactly as the CPU DIS orders it: 8 fixed stripes of
// patch rows (one block each), each swept top-left to bottom-right and back;
// every patch picks the best of its current motion and its already-finished
// left/upper (right/lower on the way back) neighbours' and refines it at once
// by Gauss-Newton. A patch only waits for those two neighbours, so the
// patches on each anti-diagonal of a stripe run in parallel (one warp each).
constexpr int kStripes = 8;

__device__ void WarpPatchGN(const float* I0, const float* I1, const float* gx, const float* gy, int w, int h, int i,
                            int j, float i11, float i12, float i22, float gsx, float gsy, int iters, float2& u, int lane)
{
    const float invN = 1.0f / (kPsz * kPsz);
    float prevSSD = 1e10f;
    for (int t = 0; t < iters; ++t)
    {
        const Bilin p = PatchPos(i, j, u, w, h);
        float sd = 0, sq = 0, mx = 0, my = 0;
        for (int k = lane; k < kPsz * kPsz; k += 32)
        {
            const int r = k / kPsz, c = k % kPsz;
            const float v = PatchDiff(I0, I1, w, h, i, j, p, r, c);
            sd += v;
            sq += v * v;
            mx += v * gx[(i + r) * w + j + c];
            my += v * gy[(i + r) * w + j + c];
        }
        sd = WarpSum(sd);
        sq = WarpSum(sq);
        mx = WarpSum(mx);
        my = WarpSum(my);
        const float dUx = mx - sd * gsx * invN, dUy = my - sd * gsy * invN, ssd = sq - sd * sd * invN;
        u.x -= i11 * dUx + i12 * dUy;
        u.y -= i12 * dUx + i22 * dUy;
        if (ssd >= prevSSD)
            break;
        prevSSD = ssd;
    }
}

__global__ void KPatchSearch(const float2* U, BatchIn in, const float* xx, const float* yy, const float* xy,
                             const float* sx, const float* sy, int w, int h, int ws, int hs, int stride, int iters,
                             float2* S)
{
    // one block per stripe (x) and flow (y)
    const float* I0 = in.I0[blockIdx.y];
    const float* I1 = in.I1[blockIdx.y];
    const float* gx = in.gx[blockIdx.y];
    const float* gy = in.gy[blockIdx.y];
    const int pBase = blockIdx.y * ws * hs, uBase = blockIdx.y * w * h; // this flow's patches / pixels
    const int stripeRows = (hs + kStripes - 1) / kStripes;
    const int rs = min(blockIdx.x * stripeRows, hs), re = min(rs + stripeRows, hs);
    const int rows = re - rs;
    if (rows <= 0)
        return;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, nWarps = blockDim.x / 32;
    const int c = kPsz / 2;
    for (int pass = 0; pass < 2; ++pass)
    {
        const int dir = pass == 0 ? 1 : -1;
        for (int d = 0; d < rows + ws - 1; ++d)
        {
            for (int r = warp; r < rows; r += nWarps)
            {
                const int q = d - r; // position along the row in sweep order
                if (q < 0 || q >= ws)
                    continue;
                const int is = dir > 0 ? rs + r : re - 1 - r;
                const int js = dir > 0 ? q : ws - 1 - q;
                const int i = is * stride, j = js * stride, k = pBase + is * ws + js;
                float2 best = pass == 0 ? U[uBase + (i + c) * w + j + c] : S[k];
                float minSSD = WarpPatchSSD(I0, I1, w, h, i, j, best, lane);
                if (q > 0) // previous patch in this row
                {
                    const float2 cand = S[k - dir];
                    const float ssd = WarpPatchSSD(I0, I1, w, h, i, j, cand, lane);
                    if (ssd < minSSD)
                    {
                        minSSD = ssd;
                        best = cand;
                    }
                }
                if (r > 0) // previous row of the stripe
                {
                    const float2 cand = S[k - dir * ws];
                    const float ssd = WarpPatchSSD(I0, I1, w, h, i, j, cand, lane);
                    if (ssd < minSSD)
                        best = cand;
                }
                const float hxx = xx[k], hyy = yy[k], hxy = xy[k];
                float det = hxx * hyy - hxy * hxy;
                if (fabsf(det) < 0.001f)
                    det = 0.001f;
                float2 u = best;
                WarpPatchGN(I0, I1, gx, gy, w, h, i, j, hyy / det, -hxy / det, hxx / det, sx[k], sy[k], iters, u, lane);
                const float dx = u.x - best.x, dy = u.y - best.y;
                if (lane == 0)
                    S[k] = dx * dx + dy * dy <= (float)(kPsz * kPsz) ? u : best;
            }
            __syncthreads();
        }
    }
}

// Dense motion: the patches covering each pixel, weighted by 1 / max(1, |error|).
__global__ void KDensify(const float2* S, BatchIn in, int w, int h, int ws, int hs, int stride, float2* U)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;
    const float* I0 = in.I0[blockIdx.z];
    const float* I1 = in.I1[blockIdx.z];
    const int pBase = blockIdx.z * ws * hs;
    const int endI = min(y / stride, (h - kPsz) / stride);
    const int startI = min(max(0, y - kPsz + stride) / stride, endI);
    const int endJ = min(x / stride, (w - kPsz) / stride);
    const int startJ = min(max(0, x - kPsz + stride) / stride, endJ);
    float su = 0, sv = 0, sc = 0;
    const float i0 = I0[y * w + x];
    for (int is = startI; is <= endI; ++is)
        for (int js = startJ; js <= endJ; ++js)
        {
            const float2 s = S[pBase + is * ws + js];
            const float jm = fminf(fmaxf(x + s.x, 0.0f), w - 1.0f - 0.001f);
            const float im = fminf(fmaxf(y + s.y, 0.0f), h - 1.0f - 0.001f);
            const int jl = (int)jm, il = (int)im, ju = jl + 1, iu = il + 1;
            const float diff = (jm - jl) * (im - il) * I1[iu * w + ju] + (ju - jm) * (im - il) * I1[iu * w + jl] +
                               (jm - jl) * (iu - im) * I1[il * w + ju] + (ju - jm) * (iu - im) * I1[il * w + jl] - i0;
            const float coef = 1.0f / fmaxf(1.0f, fabsf(diff));
            su += coef * s.x;
            sv += coef * s.y;
            sc += coef;
        }
    U[blockIdx.z * w * h + y * w + x] = make_float2(su / sc, sv / sc);
}

// ------------------------------------------------- variational refinement
struct VarBufs
{
    float *Ix, *Iy, *Iz, *Ixx, *Ixy, *Iyy, *Ixz, *Iyz; // derivatives (linearised around the initial motion W)
    float *avg;                                     // (I0 + warped I1) / 2, scratch
    float *a11, *a12, *a22, *b1, *b2;               // linear system
    float *sw;                                      // smoothness weight of each pixel's right / down edges
    float2 *W, *dW, *tW;                            // initial motion, increment, current (W + dW)
};

// Warp I1 by W; average with I0 and temporal difference.
__global__ void KVarWarp(BatchIn in, const float2* W, int w, int h, float* avg, float* Iz)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;
    const float* I0 = in.I0[blockIdx.z];
    const float* I1 = in.I1[blockIdx.z];
    const int k = blockIdx.z * w * h + y * w + x;
    const float2 u = W[k];
    const float wi = BilinearClamp(I1, w, h, x + u.x, y + u.y);
    const float i0 = I0[y * w + x];
    avg[k] = 0.5f * (i0 + wi);
    Iz[k] = wi - i0;
}

// Central differences [-1 0 1] (Sobel ksize 1), replicated borders.
__global__ void KVarDeriv1(const float* avg, const float* Iz, int w, int h, float* Ix, float* Iy, float* Ixz, float* Iyz)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;
    const int xm = max(x - 1, 0), xp = min(x + 1, w - 1), ym = max(y - 1, 0), yp = min(y + 1, h - 1);
    const int o = blockIdx.z * w * h, k = o + y * w + x;
    Ix[k] = avg[o + y * w + xp] - avg[o + y * w + xm];
    Iy[k] = avg[o + yp * w + x] - avg[o + ym * w + x];
    Ixz[k] = Iz[o + y * w + xp] - Iz[o + y * w + xm];
    Iyz[k] = Iz[o + yp * w + x] - Iz[o + ym * w + x];
}

__global__ void KVarDeriv2(const float* Ix, const float* Iy, int w, int h, float* Ixx, float* Ixy, float* Iyy)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;
    const int xm = max(x - 1, 0), xp = min(x + 1, w - 1), ym = max(y - 1, 0), yp = min(y + 1, h - 1);
    const int o = blockIdx.z * w * h, k = o + y * w + x;
    Ixx[k] = Ix[o + y * w + xp] - Ix[o + y * w + xm];
    Ixy[k] = Ix[o + yp * w + x] - Ix[o + ym * w + x];
    Iyy[k] = Iy[o + yp * w + x] - Iy[o + ym * w + x];
}

// Smoothness weight from the current motion (forward differences; 0 across the far borders).
__global__ void KVarSmoothWeight(const float2* tW, int w, int h, float* sw)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;
    const int k = blockIdx.z * w * h + y * w + x;
    const float2 c = tW[k];
    const float2 r = x + 1 < w ? tW[k + 1] : c;
    const float2 d = y + 1 < h ? tW[k + w] : c;
    const float ux = r.x - c.x, vx = r.y - c.y, uy = d.x - c.x, vy = d.y - c.y;
    sw[k] = (kVrAlpha / 2) / sqrtf(ux * ux + vx * vx + uy * uy + vy * vy + kVrEps * kVrEps);
}

// Linear system of the current fixed-point iteration: data terms (colour and
// gradient constancy, robust weights at the current increment) + smoothness.
__global__ void KVarSystem(VarBufs v, int w, int h)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;
    const int k = blockIdx.z * w * h + y * w + x;
    const float zeta2 = kVrZeta * kVrZeta, eps2 = kVrEps * kVrEps;
    const float Ix = v.Ix[k], Iy = v.Iy[k], Iz = v.Iz[k];
    const float Ixx = v.Ixx[k], Ixy = v.Ixy[k], Iyy = v.Iyy[k], Ixz = v.Ixz[k], Iyz = v.Iyz[k];
    const float2 d = v.dW[k];
    // colour constancy
    float norm = Ix * Ix + Iy * Iy + zeta2;
    const float e = Iz + Ix * d.x + Iy * d.y;
    float wt = ((kVrDelta / 2) / sqrtf(e * e / norm + eps2)) / norm;
    float a11 = wt * Ix * Ix + zeta2, a12 = wt * Ix * Iy, a22 = wt * Iy * Iy + zeta2;
    float b1 = -wt * Iz * Ix, b2 = -wt * Iz * Iy;
    // gradient constancy
    norm = Ixx * Ixx + Ixy * Ixy + zeta2;
    const float norm2 = Iyy * Iyy + Ixy * Ixy + zeta2;
    const float ex = Ixz + Ixx * d.x + Ixy * d.y, ey = Iyz + Ixy * d.x + Iyy * d.y;
    wt = (kVrGamma / 2) / sqrtf(ex * ex / norm + ey * ey / norm2 + eps2);
    a11 += wt * (Ixx * Ixx / norm + Ixy * Ixy / norm2);
    a12 += wt * (Ixx * Ixy / norm + Ixy * Iyy / norm2);
    a22 += wt * (Ixy * Ixy / norm + Iyy * Iyy / norm2);
    b1 -= wt * (Ixx * Ixz / norm + Ixy * Iyz / norm2);
    b2 -= wt * (Ixy * Ixz / norm + Iyy * Iyz / norm2);
    // smoothness: each edge to a neighbour inside the frame
    const float2 W0 = v.W[k];
    float sA = 0, su = 0, sv = 0;
    if (x + 1 < w)
    {
        const float s = v.sw[k];
        const float2 n = v.W[k + 1];
        sA += s;
        su += s * (n.x - W0.x);
        sv += s * (n.y - W0.y);
    }
    if (x > 0)
    {
        const float s = v.sw[k - 1];
        const float2 n = v.W[k - 1];
        sA += s;
        su -= s * (W0.x - n.x);
        sv -= s * (W0.y - n.y);
    }
    if (y + 1 < h)
    {
        const float s = v.sw[k];
        const float2 n = v.W[k + w];
        sA += s;
        su += s * (n.x - W0.x);
        sv += s * (n.y - W0.y);
    }
    if (y > 0)
    {
        const float s = v.sw[k - w];
        const float2 n = v.W[k - w];
        sA += s;
        su -= s * (W0.x - n.x);
        sv -= s * (W0.y - n.y);
    }
    v.a11[k] = a11 + sA;
    v.a12[k] = a12;
    v.a22[k] = a22 + sA;
    v.b1[k] = b1 + su;
    v.b2[k] = b2 + sv;
}

// One colour of a red-black SOR sweep (red: x + y even).
__global__ void KVarSor(VarBufs v, int w, int h, int colour)
{
    const int xh = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    const int x = 2 * xh + ((y + colour) & 1);
    if (x >= w || y >= h)
        return;
    const int k = blockIdx.z * w * h + y * w + x;
    float su = 0, sv = 0;
    if (x > 0)
    {
        const float s = v.sw[k - 1];
        su += s * v.dW[k - 1].x;
        sv += s * v.dW[k - 1].y;
    }
    if (x + 1 < w)
    {
        const float s = v.sw[k];
        su += s * v.dW[k + 1].x;
        sv += s * v.dW[k + 1].y;
    }
    if (y > 0)
    {
        const float s = v.sw[k - w];
        su += s * v.dW[k - w].x;
        sv += s * v.dW[k - w].y;
    }
    if (y + 1 < h)
    {
        const float s = v.sw[k];
        su += s * v.dW[k + w].x;
        sv += s * v.dW[k + w].y;
    }
    float2 d = v.dW[k];
    d.x += kVrOmega * ((su + v.b1[k] - d.y * v.a12[k]) / v.a11[k] - d.x);
    d.y += kVrOmega * ((sv + v.b2[k] - d.x * v.a12[k]) / v.a22[k] - d.y);
    v.dW[k] = d;
}

__global__ void KVarUpdate(const float2* W, const float2* dW, int n, float2* tW)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const int k = blockIdx.y * n + i; // one row of blocks per flow
    tW[k] = make_float2(W[k].x + dW[k].x, W[k].y + dW[k].y);
}

// ------------------------------------------------- resizing the motion
// cv::resize INTER_LINEAR of a motion field, values times `mul`.
__global__ void KResizeFlow(const float2* src, int sw, int sh, BatchOut out, int dw, int dh, float mul)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dw || y >= dh)
        return;
    src += (size_t)blockIdx.z * sw * sh;
    float2* dst = out.p[blockIdx.z];
    float fx = (x + 0.5f) * ((float)sw / dw) - 0.5f, fy = (y + 0.5f) * ((float)sh / dh) - 0.5f;
    fx = fminf(fmaxf(fx, 0.0f), (float)(sw - 1));
    fy = fminf(fmaxf(fy, 0.0f), (float)(sh - 1));
    const int x0 = (int)fx, y0 = (int)fy, x1 = min(x0 + 1, sw - 1), y1 = min(y0 + 1, sh - 1);
    const float tx = fx - x0, ty = fy - y0;
    const float2 a = src[y0 * sw + x0], b = src[y0 * sw + x1], c = src[y1 * sw + x0], d = src[y1 * sw + x1];
    dst[y * dw + x] = make_float2(mul * ((1 - ty) * ((1 - tx) * a.x + tx * b.x) + ty * ((1 - tx) * c.x + tx * d.x)),
                                  mul * ((1 - ty) * ((1 - tx) * a.y + tx * b.y) + ty * ((1 - tx) * c.y + tx * d.y)));
}

// ------------------------------------------------- motion-boundary clean-up
// (RefineFlowEdges in MotionBlur.cpp.) Where the motion changes fast: on a
// grid of every 4th pixel, morphological gradient of each component.
__global__ void KEdgeFlagQ(const float2* f, int w, int h, int qw, int qh, unsigned char* flag)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= qw || y >= qh)
        return;
    float mnx = 1e30f, mxx = -1e30f, mny = 1e30f, mxy = -1e30f;
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx)
        {
            const int qx = x + dx, qy = y + dy;
            if (qx < 0 || qy < 0 || qx >= qw || qy >= qh)
                continue;
            // INTER_NEAREST from the full grid
            const int sx = min((int)floorf(qx * ((float)w / qw)), w - 1), sy = min((int)floorf(qy * ((float)h / qh)), h - 1);
            const float2 v = f[sy * w + sx];
            mnx = fminf(mnx, v.x);
            mxx = fmaxf(mxx, v.x);
            mny = fminf(mny, v.y);
            mxy = fmaxf(mxy, v.y);
        }
    flag[y * qw + x] = (mxx - mnx) + (mxy - mny) > 3.0f ? 1 : 0;
}

// Grown by the candidate reach (square, radius r on the quarter grid).
__global__ void KDilateQ(const unsigned char* src, int qw, int qh, int r, unsigned char* dst)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= qw || y >= qh)
        return;
    unsigned char m = 0;
    for (int dy = -r; dy <= r && !m; ++dy)
    {
        const int qy = y + dy;
        if (qy < 0 || qy >= qh)
            continue;
        for (int dx = -r; dx <= r; ++dx)
        {
            const int qx = x + dx;
            if (qx >= 0 && qx < qw && src[qy * qw + qx])
            {
                m = 1;
                break;
            }
        }
    }
    dst[y * qw + x] = m;
}

// Near a motion boundary each pixel takes the weighted median motion of 40
// candidates (5 radii x 8 directions) and itself, weighted by colour likeness.
__global__ void KEdgeRefine(const float2* src, const uchar4* col, const unsigned char* maskQ, int w, int h, int qw,
                            int qh, float2* dst)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;
    const float2 own = src[y * w + x];
    const int mx = min((int)floorf(x * ((float)qw / w)), qw - 1), my = min((int)floorf(y * ((float)qh / h)), qh - 1);
    if (!maskQ[my * qw + mx])
    {
        dst[y * w + x] = own;
        return;
    }
    constexpr int kN = 41;
    const int radii[5] = {3, 8, 16, 28, 42};
    const int dirs[8][2] = {{1, 0}, {1, 1}, {0, 1}, {-1, 1}, {-1, 0}, {-1, -1}, {0, -1}, {1, -1}};
    float vx[kN], vy[kN], wt[kN];
    const uchar4 c0 = col[y * w + x];
    int n = 0;
    float spread = 0;
    vx[0] = own.x;
    vy[0] = own.y;
    wt[0] = 1.0f;
    n = 1;
    for (int ri = 0; ri < 5; ++ri)
        for (int di = 0; di < 8; ++di)
        {
            const int cx = x + dirs[di][0] * radii[ri], cy = y + dirs[di][1] * radii[ri];
            if (cx < 0 || cy < 0 || cx >= w || cy >= h)
                continue;
            const float2 v = src[cy * w + cx];
            const uchar4 c = col[cy * w + cx];
            spread = fmaxf(spread, fabsf(v.x - own.x) + fabsf(v.y - own.y));
            const float dcol = (float)(abs((int)c.x - (int)c0.x) + abs((int)c.y - (int)c0.y) + abs((int)c.z - (int)c0.z));
            vx[n] = v.x;
            vy[n] = v.y;
            wt[n] = expf(-(dcol / 36.0f) * (dcol / 36.0f));
            ++n;
        }
    if (spread < 1.0f)
    {
        dst[y * w + x] = own;
        return;
    }
    float total = 0;
    for (int i = 0; i < n; ++i)
        total += wt[i];
    const float half = 0.5f * total;
    // weighted median: the smallest value whose cumulative weight (values <= it) reaches half
    auto median = [&](const float* v) {
        float best = 3.4e38f;
        for (int i = 0; i < n; ++i)
        {
            if (v[i] >= best)
                continue;
            float acc = 0;
            for (int j = 0; j < n; ++j)
                if (v[j] <= v[i])
                    acc += wt[j];
            if (acc >= half)
                best = v[i];
        }
        return best;
    };
    dst[y * w + x] = make_float2(median(vx), median(vy));
}

// Final motion in full-res pixels into the engine's flow buffer (pitched),
// `mul` = sign / scale; accumulate adds to what is there (single-frame path).
__global__ void KStoreFlow(const float2* f, int w, int h, float mul, int accumulate, char* dst, size_t dstPitch)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;
    float2* d = reinterpret_cast<float2*>(dst + (size_t)y * dstPitch) + x;
    const float2 v = f[y * w + x];
    if (accumulate)
        *d = make_float2(d->x + mul * v.x, d->y + mul * v.y);
    else
        *d = make_float2(mul * v.x, mul * v.y);
}

// ------------------------------------------------- two-sided motion (Normal)
// Forward/backward mismatch of f (from->to) against g (to->from):
// |f(x) + g(x + f(x))|, g bilinear (edges clamped), analysis pixels.
__global__ void KConsistency(const float2* f, const float2* g, int w, int h, float* e)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;
    const float2 v = f[y * w + x];
    float sx = fminf(fmaxf(x + v.x, 0.0f), (float)(w - 1)), sy = fminf(fmaxf(y + v.y, 0.0f), (float)(h - 1));
    const int x0 = min((int)sx, max(0, w - 2)), y0 = min((int)sy, max(0, h - 2));
    const int x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
    const float tx = sx - x0, ty = sy - y0;
    const float2 a = g[y0 * w + x0], b = g[y0 * w + x1], c = g[y1 * w + x0], d = g[y1 * w + x1];
    const float gx = (1 - ty) * ((1 - tx) * a.x + tx * b.x) + ty * ((1 - tx) * c.x + tx * d.x);
    const float gy = (1 - ty) * ((1 - tx) * a.y + tx * b.y) + ty * ((1 - tx) * c.y + tx * d.y);
    e[y * w + x] = fabsf(v.x + gx) + fabsf(v.y + gy);
}

// 5x5 box mean (edges reflected, as cv::blur).
__global__ void KBox5(const float* src, int w, int h, float* dst)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;
    auto refl = [](int i, int n) {
        if (n == 1)
            return 0;
        while (i < 0 || i >= n)
            i = i < 0 ? -i : 2 * n - 2 - i;
        return i;
    };
    float s = 0;
    for (int dy = -2; dy <= 2; ++dy)
        for (int dx = -2; dx <= 2; ++dx)
            s += src[refl(y + dy, h) * w + refl(x + dx, w)];
    dst[y * w + x] = s * (1.0f / 25.0f);
}

// A's velocity per frame from A->next (fn) and A->prev (fp): each side
// weighted by how well its forward/backward check passes (a region about to
// be covered was still visible a frame earlier).
__global__ void KMergeSides(const float2* fn, const float* en, const float2* fp, const float* ep, int n, float2* v)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const float wn = 1.0f / (0.25f + en[i] * en[i]), wp = 1.0f / (0.25f + ep[i] * ep[i]);
    const float k = 1.0f / (wn + wp);
    v[i] = make_float2((wn * fn[i].x - wp * fp[i].x) * k, (wn * fn[i].y - wp * fp[i].y) * k);
}

__global__ void KScaleFlow(const float2* src, int n, float mul, float2* dst)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        dst[i] = make_float2(mul * src[i].x, mul * src[i].y);
}

// ---------------------------------------------------------------- host side
template <typename T> struct Buf
{
    T* p = nullptr;
    size_t n = 0;
    bool Ensure(size_t count)
    {
        if (p && n >= count)
            return true;
        Release();
        p = (T*)DevAlloc(std::max<size_t>(count, 1) * sizeof(T)); // GpuMotionBlur.cu: through the host when it has one
        if (!p)
            return false;
        n = count;
        return true;
    }
    void Release()
    {
        DevFree(p);
        p = nullptr;
        n = 0;
    }
};

class DisFlow
{
public:
    static constexpr int kSlots = 8; // frames of one call (ProNoise: up to 7, OneEighty has 4)
    // Prepared frames (analysis image, pyramid, gradients: ~6 MB each at
    // 960 px) are kept, kPool of them, under the id the caller gives a frame.
    // A frame that only feeds the motion (the one before A or after B, B
    // itself on a source frame, the playback neighbour) and was prepared by
    // an earlier call is then used again without being uploaded: see Bind.
    static constexpr int kPool = 16;

    // Call with the engine's context current.
    void Release()
    {
        for (Slot& s : pool_)
        {
            for (auto& b : s.gray)
                b.Release();
            for (auto& b : s.gx)
                b.Release();
            for (auto& b : s.gy)
                b.Release();
            s.colour.Release();
            s.id = 0;
            s.bound = false;
        }
        for (auto& c : cur_)
            c = nullptr;
        colourRaw_.Release();
        for (auto* b : {&xx_, &yy_, &xy_, &sx_, &sy_, &vIx_, &vIy_, &vIz_, &vIxx_, &vIxy_, &vIyy_, &vIxz_, &vIyz_,
                        &vAvg_, &a11_, &a12_, &a22_, &b1_, &b2_, &sw_})
            b->Release();
        for (auto* b : {&S_, &U_[0], &U_[1], &W_, &dW_, &tW_, &f0_, &f1_, &f2_})
            b->Release();
        for (Raw& r : raw_)
            r.buf.Release(), r.valid = false;
        for (auto* b : {&e0_, &e1_, &e2_})
            b->Release();
        flagQ_[0].Release();
        flagQ_[1].Release();
    }

    // Analysis size and pyramid for a frame of W x H (returns false when the
    // frame is too small for DIS: the caller then uses the CPU path).
    bool Setup(int W, int H, int flowWidth, int preset)
    {
        p_ = Preset(preset);
        const double scale = std::min(1.0, (double)flowWidth / W);
        scale_ = scale;
        fw_ = std::max(1, (int)std::lround(W * scale));
        fh_ = std::max(1, (int)std::lround(H * scale));
        const int coarsest = std::min((int)(std::log(std::max(fw_, fh_) / (4.0 * kPsz)) / std::log(2.0) + 0.5),
                                      (int)(std::log(std::min(fw_, fh_) / (double)kPsz) / std::log(2.0)));
        if (coarsest < p_.finest || coarsest >= kMaxLevels)
            return false;
        coarsest_ = coarsest;
        lw_[0] = fw_;
        lh_[0] = fh_;
        // the finest level is resized straight from the analysis image; above it, halved
        lw_[p_.finest] = fw_ >> p_.finest;
        lh_[p_.finest] = fh_ >> p_.finest;
        for (int i = p_.finest + 1; i <= coarsest_; ++i)
        {
            lw_[i] = lw_[i - 1] / 2;
            lh_[i] = lh_[i - 1] / 2;
        }
        for (int i = p_.finest; i <= coarsest_; ++i)
            if (lw_[i] < kPsz || lh_[i] < kPsz)
                return false;
        return true;
    }

    int Fw() const { return fw_; }
    int Fh() const { return fh_; }
    double Scale() const { return scale_; }

    // Start of an engine call (after Setup): no frames in the slots yet.
    void BeginCall()
    {
        for (Slot& s : pool_)
            s.bound = false;
        for (auto& c : cur_)
            c = nullptr;
        for (Raw& r : raw_)
            r.valid = false;
        nWanted_ = 0;
    }

    // Forget the kept frames (after a failed call: they may hold anything).
    void Forget()
    {
        for (Slot& s : pool_)
            s.id = 0;
    }

    // Puts the kept frame `id` into the slot, if it is there: prepared from a
    // frame of W x H at the current analysis size, not long ago, and with the
    // same fingerprint (`hash`, of pixels sampled from the host frame: an
    // effect changed ahead of this one gives the same frame new content).
    bool Bind(int slot, unsigned long long id, unsigned long long hash, int W, int H)
    {
        if (!id)
            return false;
        const auto now = std::chrono::steady_clock::now();
        for (Slot& s : pool_)
            if (!s.bound && s.id == id && s.hash == hash && s.W == W && s.H == H && s.fw == fw_ && s.fh == fh_ &&
                s.finest == p_.finest && s.coarsest == coarsest_ && now - s.at < kPoolKeep)
            {
                s.bound = true;
                s.used = ++use_;
                cur_[slot] = &s;
                return true;
            }
        return false;
    }

    // Frame (float BGRA on the GPU) -> slot: analysis image, colour, pyramid,
    // gradients. id (0: none) / hash: what a later call's Bind finds it by.
    bool Prepare(int slot, const char* frame, size_t pitch, int W, int H, unsigned long long id,
                 unsigned long long hash, std::string* err)
    {
        // into this frame's older copy, else the entry unused the longest
        Slot* pick = nullptr;
        for (Slot& o : pool_)
            if (id && !o.bound && o.id == id)
            {
                pick = &o;
                break;
            }
        if (!pick)
            for (Slot& o : pool_)
                if (!o.bound && (!pick || o.used < pick->used))
                    pick = &o;
        Slot& s = *pick; // kPool > kSlots: one is always free
        s.id = 0;
        s.bound = true;
        s.used = ++use_;
        cur_[slot] = &s;
        for (Raw& r : raw_)
            if (r.from == slot || r.to == slot)
                r.valid = false;
        nWanted_ = 0;
        const size_t n0 = (size_t)fw_ * fh_;
        if (!s.gray[0].Ensure(n0) || !colourRaw_.Ensure(n0) || !s.colour.Ensure(n0))
            return Fail(err, "out of GPU memory (motion)");
        const dim3 b(16, 16);
        KAreaFrame<<<Grid2(fw_, fh_, b), b>>>(frame, pitch, W, H, fw_, fh_, s.gray[0].p, colourRaw_.p);
        KBox3<<<Grid2(fw_, fh_, b), b>>>(colourRaw_.p, fw_, fh_, s.colour.p);
        for (int i = p_.finest; i <= coarsest_; ++i)
        {
            const size_t n = (size_t)lw_[i] * lh_[i];
            if (i > 0 && !s.gray[i].Ensure(n))
                return Fail(err, "out of GPU memory (motion)");
            if (!s.gx[i].Ensure(n) || !s.gy[i].Ensure(n))
                return Fail(err, "out of GPU memory (motion)");
            if (i > 0)
            {
                const int src = i == p_.finest ? 0 : i - 1;
                KAreaGray<<<Grid2(lw_[i], lh_[i], b), b>>>(s.gray[src].p, lw_[src], lh_[src], s.gray[i].p, lw_[i], lh_[i]);
            }
            KSobel<<<Grid2(lw_[i], lh_[i], b), b>>>(s.gray[i].p, lw_[i], lh_[i], s.gx[i].p, s.gy[i].p);
        }
        s.id = id;
        s.hash = hash;
        s.W = W;
        s.H = H;
        s.fw = fw_;
        s.fh = fh_;
        s.finest = p_.finest;
        s.coarsest = coarsest_;
        s.at = std::chrono::steady_clock::now();
        return true;
    }

    // Motion from slot `from` to slot `to` (from(x) ~ to(x + f)), cleaned up
    // at motion boundaries if asked, stored into dst as full-res pixels times
    // sign (accumulate: added to dst, times `weight`).
    bool Compute(int from, int to, bool refineEdges, float weight, bool accumulate, char* dst, size_t dstPitch,
                 std::string* err)
    {
        const float2* f = RawFlow(from, to, err);
        return f && Store(f, from, refineEdges, weight, accumulate, dst, dstPitch, err);
    }

    // Quality Normal: velocity of slot `a` (per source frame, forward in
    // time) from both sides, a->next and a->prev, each with its reverse:
    // per pixel the side whose forward/backward check passes counts (a region
    // about to be covered was still visible a frame earlier), then the
    // motion-boundary clean-up. next / prev = -1 when missing (one side only).
    // Stored as full-res pixels times `weight`.
    bool ComputeTwoSided(int a, int next, int prev, bool refineEdges, float weight, char* dst, size_t dstPitch,
                         std::string* err)
    {
        const size_t n0 = (size_t)fw_ * fh_;
        const dim3 b(16, 16);
        if (next < 0 && prev < 0)
            return Fail(err, "no neighbouring frame for motion");
        if (prev < 0)
            return Compute(a, next, refineEdges, weight, false, dst, dstPitch, err);
        if (next < 0)
            return Compute(a, prev, refineEdges, -weight, false, dst, dstPitch, err);
        const float2* fn = RawFlow(a, next, err);
        const float2* fnb = fn ? RawFlow(next, a, err) : nullptr;
        const float2* fp = fnb ? RawFlow(a, prev, err) : nullptr;
        const float2* fpb = fp ? RawFlow(prev, a, err) : nullptr;
        if (!fpb)
            return false;
        if (!e0_.Ensure(n0) || !e1_.Ensure(n0) || !e2_.Ensure(n0) || !f2_.Ensure(n0))
            return Fail(err, "out of GPU memory (motion)");
        KConsistency<<<Grid2(fw_, fh_, b), b>>>(fn, fnb, fw_, fh_, e2_.p);
        KBox5<<<Grid2(fw_, fh_, b), b>>>(e2_.p, fw_, fh_, e0_.p);
        KConsistency<<<Grid2(fw_, fh_, b), b>>>(fp, fpb, fw_, fh_, e2_.p);
        KBox5<<<Grid2(fw_, fh_, b), b>>>(e2_.p, fw_, fh_, e1_.p);
        KMergeSides<<<(unsigned)((n0 + 255) / 256), 256>>>(fn, e0_.p, fp, e1_.p, (int)n0, f2_.p);
        return Store(f2_.p, a, refineEdges, weight, false, dst, dstPitch, err);
    }

    // Raw motion a later Compute / ComputeTwoSided of this call will ask
    // for: the first that needs one of them has all of them estimated in one
    // batch (see BatchIn). Call after the slots' Prepare.
    void Want(int from, int to)
    {
        for (int i = 0; i < nWanted_; ++i)
            if (wanted_[i][0] == from && wanted_[i][1] == to)
                return;
        if (nWanted_ < kMaxBatch)
        {
            wanted_[nWanted_][0] = from;
            wanted_[nWanted_][1] = to;
            ++nWanted_;
        }
    }

    // ... what ComputeTwoSided(a, next, prev) will ask for.
    void WantTwoSided(int a, int next, int prev)
    {
        if (next >= 0)
            Want(a, next);
        if (prev >= 0)
            Want(a, prev);
        if (next >= 0 && prev >= 0)
        {
            Want(next, a);
            Want(prev, a);
        }
    }

    // Test hook: raw motion from -> to (analysis pixels, no clean-up).
    const float2* RawFlow(int from, int to, std::string* err)
    {
        for (Raw& r : raw_)
            if (r.valid && r.from == from && r.to == to)
                return r.buf.p;
        // this one and whatever else was announced and isn't there yet
        int pairs[kMaxBatch][2] = {{from, to}};
        int n = 1;
        for (int i = 0; i < nWanted_ && n < kMaxBatch; ++i)
        {
            bool have = wanted_[i][0] == from && wanted_[i][1] == to;
            for (const Raw& r : raw_)
                have = have || (r.valid && r.from == wanted_[i][0] && r.to == wanted_[i][1]);
            if (!have)
            {
                pairs[n][0] = wanted_[i][0];
                pairs[n][1] = wanted_[i][1];
                ++n;
            }
        }
        nWanted_ = 0;
        // an entry for each: free ones first, then the oldest
        Raw* entry[kMaxBatch] = {};
        float2* out[kMaxBatch] = {};
        int fromSlot[kMaxBatch], toSlot[kMaxBatch];
        for (int i = 0; i < n; ++i)
        {
            auto taken = [&](const Raw* r) {
                for (int j = 0; j < i; ++j)
                    if (entry[j] == r)
                        return true;
                return false;
            };
            Raw* pick = nullptr;
            for (Raw& r : raw_)
                if (!r.valid && !taken(&r) && (!pick || r.stamp < pick->stamp))
                    pick = &r;
            if (!pick)
                for (Raw& r : raw_)
                    if (!taken(&r) && (!pick || r.stamp < pick->stamp))
                        pick = &r;
            pick->valid = false;
            if (!pick->buf.Ensure((size_t)fw_ * fh_))
                return Fail(err, "out of GPU memory (motion)"), nullptr;
            entry[i] = pick;
            out[i] = pick->buf.p;
            fromSlot[i] = pairs[i][0];
            toSlot[i] = pairs[i][1];
        }
        if (!Estimate(fromSlot, toSlot, out, n, err))
            return nullptr;
        for (int i = 0; i < n; ++i)
        {
            entry[i]->from = fromSlot[i];
            entry[i]->to = toSlot[i];
            entry[i]->valid = true;
            entry[i]->stamp = ++stamp_;
        }
        return out[0];
    }

private:
    // DIS from slot from[k] to slot to[k] into out[k] (analysis size and
    // pixels), for `count` flows at once (see BatchIn).
    bool Estimate(const int* from, const int* to, float2* const* out, int count, std::string* err)
    {
        for (int k = 0; k < count; ++k)
            if (!cur_[from[k]] || !cur_[to[k]])
                return Fail(err, "motion asked between frames that were not prepared");
        const int fin = p_.finest;
        const size_t nf = (size_t)count * lw_[fin] * lh_[fin];
        const size_t np =
            (size_t)count * (1 + (lw_[fin] - kPsz) / p_.stride) * (1 + (lh_[fin] - kPsz) / p_.stride);
        bool ok = S_.Ensure(np) && U_[0].Ensure(nf) && U_[1].Ensure(nf);
        for (auto* q : {&xx_, &yy_, &xy_, &sx_, &sy_})
            ok = ok && q->Ensure(np);
        if (p_.varIter > 0)
        {
            for (auto* q : {&vIx_, &vIy_, &vIz_, &vIxx_, &vIxy_, &vIyy_, &vIxz_, &vIyz_, &vAvg_, &a11_, &a12_, &a22_,
                            &b1_, &b2_, &sw_})
                ok = ok && q->Ensure(nf);
            ok = ok && W_.Ensure(nf) && dW_.Ensure(nf) && tW_.Ensure(nf);
        }
        if (!ok)
            return Fail(err, "out of GPU memory (motion)");

        const dim3 b(16, 16);
        const int iters = (int)std::floor(p_.gdIter / 2.0f);
        for (int i = coarsest_; i >= fin; --i)
        {
            const int w = lw_[i], h = lh_[i];
            const int ws = 1 + (w - kPsz) / p_.stride, hs = 1 + (h - kPsz) / p_.stride;
            float2* U = U_[i & 1].p;
            if (i == coarsest_)
                cudaMemsetAsync(U, 0, (size_t)count * w * h * sizeof(float2));
            BatchIn in = {};
            for (int k = 0; k < count; ++k)
            {
                in.I0[k] = cur_[from[k]]->gray[i].p;
                in.I1[k] = cur_[to[k]]->gray[i].p;
                in.gx[k] = cur_[from[k]]->gx[i].p;
                in.gy[k] = cur_[from[k]]->gy[i].p;
            }
            KStructure<<<Batched(Grid2(ws, hs, b), count), b>>>(in, w, ws, hs, p_.stride, xx_.p, yy_.p, xy_.p, sx_.p,
                                                                 sy_.p);
            const int stripeRows = (hs + kStripes - 1) / kStripes;
            KPatchSearch<<<dim3(kStripes, count), 32 * std::min(stripeRows, 32)>>>(
                U, in, xx_.p, yy_.p, xy_.p, sx_.p, sy_.p, w, h, ws, hs, p_.stride, iters, S_.p);
            KDensify<<<Batched(Grid2(w, h, b), count), b>>>(S_.p, in, w, h, ws, hs, p_.stride, U);
            if (p_.varIter > 0)
                Refine(in, U, w, h, count);
            if (i > fin)
            {
                BatchOut down = {};
                for (int k = 0; k < count; ++k)
                    down.p[k] = U_[(i - 1) & 1].p + (size_t)k * lw_[i - 1] * lh_[i - 1];
                KResizeFlow<<<Batched(Grid2(lw_[i - 1], lh_[i - 1], b), count), b>>>(U, w, h, down, lw_[i - 1],
                                                                                     lh_[i - 1], 2.0f);
            }
        }
        // to the analysis size, in analysis pixels
        BatchOut dst = {};
        for (int k = 0; k < count; ++k)
            dst.p[k] = out[k];
        KResizeFlow<<<Batched(Grid2(fw_, fh_, b), count), b>>>(U_[fin & 1].p, lw_[fin], lh_[fin], dst, fw_, fh_,
                                                               (float)(1 << fin));
        return true;
    }

    // Clean-up (colour of slot `colourSlot`) and store as full-res pixels.
    bool Store(const float2* f, int colourSlot, bool refineEdges, float weight, bool accumulate, char* dst,
               size_t dstPitch, std::string* err)
    {
        const dim3 b(16, 16);
        const float2* result = f;
        if (refineEdges)
        {
            constexpr int kReach = 42;
            const int qw = (fw_ + 3) / 4, qh = (fh_ + 3) / 4;
            if (!flagQ_[0].Ensure((size_t)qw * qh) || !flagQ_[1].Ensure((size_t)qw * qh) ||
                !f1_.Ensure((size_t)fw_ * fh_))
                return Fail(err, "out of GPU memory (motion)");
            KEdgeFlagQ<<<Grid2(qw, qh, b), b>>>(f, fw_, fh_, qw, qh, flagQ_[0].p);
            KDilateQ<<<Grid2(qw, qh, b), b>>>(flagQ_[0].p, qw, qh, kReach / 4 + 1, flagQ_[1].p);
            KEdgeRefine<<<Grid2(fw_, fh_, b), b>>>(f, cur_[colourSlot]->colour.p, flagQ_[1].p, fw_, fh_, qw, qh, f1_.p);
            result = f1_.p;
        }
        KStoreFlow<<<Grid2(fw_, fh_, b), b>>>(result, fw_, fh_, (float)(weight / scale_), accumulate ? 1 : 0, dst,
                                              dstPitch);
        return true;
    }

    struct Slot
    {
        Buf<float> gray[kMaxLevels], gx[kMaxLevels], gy[kMaxLevels];
        Buf<uchar4> colour;
        // what it was prepared from (see Bind); id 0: nothing to find
        unsigned long long id = 0, hash = 0;
        int W = 0, H = 0, fw = 0, fh = 0, finest = 0, coarsest = 0;
        std::chrono::steady_clock::time_point at;
        unsigned used = 0;  // order of use (least recently used goes first)
        bool bound = false; // in a slot of the current call
    };
    // A kept frame serves neighbouring output frames, which render within a
    // second or two of each other; past this it is prepared afresh.
    static constexpr std::chrono::seconds kPoolKeep{4};

    static dim3 Grid2(int w, int h, dim3 b) { return dim3((w + b.x - 1) / b.x, (h + b.y - 1) / b.y); }
    static dim3 Batched(dim3 g, int count) { return dim3(g.x, g.y, count); } // one layer of blocks per flow

    static bool Fail(std::string* err, const char* msg)
    {
        if (err)
            *err = msg;
        return false;
    }

    VarBufs Vars()
    {
        return {vIx_.p, vIy_.p, vIz_.p, vIxx_.p, vIxy_.p, vIyy_.p, vIxz_.p, vIyz_.p, vAvg_.p, a11_.p, a12_.p,
                a22_.p, b1_.p,  b2_.p,  sw_.p,   W_.p,    dW_.p,   tW_.p};
    }

    // Variational refinement of U (in place) at one level, `count` flows.
    void Refine(const BatchIn& in, float2* U, int w, int h, int count)
    {
        const dim3 b(16, 16), g = Batched(Grid2(w, h, b), count), gh = Batched(Grid2((w + 1) / 2, h, b), count);
        const int n = w * h;
        const size_t all = (size_t)count * n;
        VarBufs v = Vars();
        cudaMemcpyAsync(v.W, U, all * sizeof(float2), cudaMemcpyDeviceToDevice);
        cudaMemcpyAsync(v.tW, U, all * sizeof(float2), cudaMemcpyDeviceToDevice);
        cudaMemsetAsync(v.dW, 0, all * sizeof(float2));
        KVarWarp<<<g, b>>>(in, v.W, w, h, v.avg, v.Iz);
        KVarDeriv1<<<g, b>>>(v.avg, v.Iz, w, h, v.Ix, v.Iy, v.Ixz, v.Iyz);
        KVarDeriv2<<<g, b>>>(v.Ix, v.Iy, w, h, v.Ixx, v.Ixy, v.Iyy);
        for (int it = 0; it < p_.varIter; ++it)
        {
            KVarSmoothWeight<<<g, b>>>(v.tW, w, h, v.sw);
            KVarSystem<<<g, b>>>(v, w, h);
            for (int s = 0; s < kVrSor; ++s)
            {
                KVarSor<<<gh, b>>>(v, w, h, 0);
                KVarSor<<<gh, b>>>(v, w, h, 1);
            }
            KVarUpdate<<<dim3((n + 255) / 256, count), 256>>>(v.W, v.dW, n, v.tW);
        }
        cudaMemcpyAsync(U, v.tW, all * sizeof(float2), cudaMemcpyDeviceToDevice);
    }

    Params p_ = Preset(1);
    double scale_ = 1.0;
    int fw_ = 0, fh_ = 0, coarsest_ = 0;
    int lw_[kMaxLevels] = {}, lh_[kMaxLevels] = {};
    Slot pool_[kPool];
    Slot* cur_[kSlots] = {}; // the frames of the current call
    unsigned use_ = 0;
    Buf<uchar4> colourRaw_; // scratch: the analysis-size colour before smoothing
    Buf<float> xx_, yy_, xy_, sx_, sy_;
    Buf<float> vIx_, vIy_, vIz_, vIxx_, vIxy_, vIyy_, vIxz_, vIyz_, vAvg_, a11_, a12_, a22_, b1_, b2_, sw_;
    Buf<float2> S_, U_[2], W_, dW_, tW_, f0_, f1_, f2_;
    Buf<float> e0_, e1_, e2_; // two-sided: consistency errors
    struct Raw
    {
        int from = -1, to = -1;
        bool valid = false;
        unsigned stamp = 0;
        Buf<float2> buf;
    };
    Raw raw_[kMaxBatch]; // raw motion of this call, by (from, to): A->B is shared by A's and B's two-sided motion
    unsigned stamp_ = 0;
    int wanted_[kMaxBatch][2] = {}; // announced with Want, not estimated yet
    int nWanted_ = 0;
    Buf<unsigned char> flagQ_[2];
};

} // namespace oe::gpu::dis
