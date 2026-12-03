#pragma once
// ProNoise GPU denoiser (CUDA: GpuDenoise.cu).
//
// One output frame from the frame itself and up to 3 neighbours each side:
//   1. motion from the frame to every neighbour (DIS optical flow on the GPU,
//      DisFlowCuda.cuh, from OneEighty), neighbours warped onto the frame
//   2. noise profile measured from the frame minus its nearest warped
//      neighbour: noise level per channel (Y, Cb, Cr), per brightness band and
//      per spatial frequency band, no user sampling needed
//   3. temporal fusion: per pixel, neighbours averaged in where they match the
//      frame to within the measured noise
//   4. spatial clean-up of what is left (most where the temporal step found
//      few matches): Laplacian pyramid, each band scaled by a local Wiener gain

#include <climits>
#include <cstddef>
#include <memory>
#include <string>

namespace pn::gpu
{

constexpr int kMaxNeighbours = 6; // 3 each side
constexpr int kBins = 8;          // brightness bands of the noise profile
constexpr int kLevels = 6;        // most spatial frequency bands (pyramid levels); a frame uses PyramidLevels()

// Pyramid levels for a frame size: what is coarser than the last is left as
// it is. 4 left noise blotches of 16 px and more alone at 1080p (a camera test clip: the
// coarsest noise was the least reduced, 59% left, and reads as crawling); the
// same blotch is twice the pixels at UHD.
inline int PyramidLevels(int w, int h)
{
    const int m = w < h ? w : h;
    return m >= 1600 ? 6 : m >= 600 ? 5 : 4;
}
constexpr int kNoOffset = INT_MIN; // HostImage::offset not given

struct Settings
{
    // Strength: multiplies the measured noise level, for both steps: how
    // loosely a neighbour may match and still be averaged in, and how much
    // the spatial step takes out. 0 = the frame as it is.
    float luma = 1.0f;
    float chroma = 1.0f;     // ... for the chroma (Cb, Cr)
    float temporal = 1.0f;   // temporal tolerance: > 1 accepts looser matches (more denoising, more ghosting risk)
    // spatial step per pyramid level, finest first: multiplies the noise level
    // on top of luma (the effect's Fine = 0, Medium = 1, Coarse = 2 and up)
    float band[kLevels] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    bool bandChroma = false; // (tests) band[] on the chroma too, as before 3 Dec 2026
    // Chroma kept at least this much x how clearly the luma is signal at the
    // same place and level (0 = off): high chroma strength took the colour out
    // of an iris (3 Dec 2026).
    float chromaGuide = 1.0f;
    float sharpen = 0.0f;    // extra gain on clear luma detail: finest level up to x (1 + sharpen), next up to x (1 + sharpen / 2)
    // Spatial strength where the temporal step could use no neighbour, as a
    // multiple of luma / chroma (in proportion in between). Where neighbours
    // were averaged in, the spatial step cleans up what is left at luma /
    // chroma; where things move (a talking face) it does all the work. The
    // effect's Moving areas sets it (PnMovingSpatial: 3 at the default 100).
    float movingSpatial = 1.0f;
    // ... but the noise the spatial step cleans for never above movingCap x
    // luma / chroma of the measured level (0 = no cap), also where nothing
    // could be averaged (a whip pan, Frames each side 0). The effect's Moving
    // areas sets it (PnMovingCap: 2 at the default 100).
    float movingCap = 0.0f;
    // the variance share smoothed over (2R + 1)^2 before the spatial step; -1 = by width (7 x 7 at 1080p), 0 = off
    int shareRadius = -1;
    float amount = 1.0f;     // blend of the result over the original (1 = all result)
    bool useTemporal = true;
    bool useSpatial = true;
    float beta = 1.0f;       // Wiener over-subtraction (1 = textbook; higher removes more, eats low-contrast texture)
    int flowWidth = 960;     // analysis width for motion
    int flowPreset = 2;      // DIS preset: 0 ultrafast, 1 fast, 2 medium
    bool refineEdges = false; // motion-boundary clean-up (OneEighty's RefineFlowEdges)
    int view = 0;            // 0 result, 1 temporal support (white = all neighbours used), 2 removed noise x4
    float profileRate = 0.25f; // how fast the kept noise profile follows each frame's measurement (1 = no memory)
    // Which kept noise profile this call reads and updates: one per clip and
    // frame size (the effect: instance + size; 0 for a tool with one clip).
    unsigned long long profileKey = 0;
    // Noise estimate per histogram: RMS of |difference| below 3 sigma (true),
    // or the median of |difference| (false: the estimate before 3 Dec 2026,
    // which snaps to the source's code steps when the noise is about one step).
    bool rmsEstimate = true;
    // Correct the profile for noise the codec carries from frame to frame,
    // from how much more the neighbours 2 frames away differ than the nearest
    // ones (needs HostImage::offset on the frames).
    bool carryCorrection = true;
    // (tests) the temporal step's share of noise left counts the carry (true),
    // or takes the frames' noise as independent; pyramid levels, 0 = PyramidLevels()
    bool carryShare = true;
    int levels = 0;
};

// Noise standard deviation (0..1 scale) per pyramid band / channel / brightness.
// level 0 of `band` is the finest; `total` is the whole signal.
struct Profile
{
    float total[3][kBins] = {};
    float band[kLevels][3][kBins] = {};
    bool valid = false;
};

struct Stats
{
    double waitMs = 0; // for the engine (other calls) and the host's exclusive access to the device
    double uploadMs = 0, flowMs = 0, profileMs = 0, temporalMs = 0, spatialMs = 0, downloadMs = 0, totalMs = 0;
    int framesUploaded = 0;
    int framesUsed = 0; // the frame and the neighbours the call had in the end
    int framesHeld = 0; // of those, neighbours named by id only that the engine still held
    float support = 0;  // mean temporal support: 1 = every neighbour used everywhere, 0 = none
    // Mean |neighbour - frame| over a strip in the middle of the picture, in
    // 8-bit levels, for the neighbour that differs least and the one that
    // differs most (-1 without neighbours). About the noise level on a still
    // shot; 0 means a neighbour is a copy of the frame.
    float diffMin = -1, diffMax = -1;
    // Frame-to-frame correlation of the noise the profile was corrected for
    // (Settings::carryCorrection; luma, whole signal; measured every 4th call
    // and kept per profile key): 0 = none found, -1 = no correction (not
    // measured yet: no neighbours 1 and 2 frames away on either side so far).
    float carry = -1;
};

// A frame in host memory. Rows may run bottom-up: a negative row step, held
// as two's complement in rowBytes (Premiere hands such frames out).
struct HostImage
{
    const void* data = nullptr;
    size_t rowBytes = 0;
    int width = 0, height = 0;
    bool isFloat = false; // 4 x float32 B,G,R,A, else 4 x 8-bit
    bool argb = false;    // 8-bit only: bytes A,R,G,B instead of B,G,R,A
    // The frame is already on the GPU, in the engine's CUDA context (a frame
    // of Premiere's GPU pipeline): `data` is a device pointer, rows top-down,
    // 4 x float32 (isFloat) or 4 x half float (isHalf). Read as it is. With
    // an id the engine keeps its copy under that id for later calls, which
    // may then name the frame by id alone: `data` null (a neighbour only).
    // Such a frame takes part if the engine still holds it and is left out
    // otherwise (Stats::framesUsed tells). This is how Premiere's GPU filter
    // gets its neighbours without asking Premiere for them.
    bool onDevice = false;
    bool isHalf = false;
    // Names the frame's content (same clip frame = same id in every call;
    // 0 = none): a frame the engine still holds is not uploaded again (for
    // frames in host memory it also checks a fingerprint of the pixels, so
    // new content under an old id is noticed).
    unsigned long long id = 0;
    // Frames from the frame being denoised (-1 = the one before it, 0 = the
    // frame itself). Without it the engine takes the array as consecutive
    // frames for ordering, and makes no codec correction.
    int offset = kNoOffset;
};

struct HostOutput
{
    void* data = nullptr;
    size_t rowBytes = 0; // as HostImage
    bool isFloat = false;
    bool argb = false;
    bool onDevice = false; // as HostImage: written on the GPU, nothing downloaded
    bool isHalf = false;
};

// A CUDA device owned by the host (Premiere's MediaCore GPU Device Suite), as
// in OneEighty: an engine on it works in the host's CUDA context instead of
// creating its own, holds the host's exclusive access to the device around
// every call and allocates device memory through the host.
struct HostDevice
{
    virtual ~HostDevice() = default;
    virtual void* Context() = 0; // CUcontext
    virtual bool Acquire() = 0;  // exclusive access to the device
    virtual void Release() = 0;
    virtual void* Allocate(size_t bytes) = 0; // device memory, nullptr on failure
    virtual void Free(void* p) = 0;
};

class Engine
{
public:
    // Device 0, in a CUDA context of its own.
    static std::unique_ptr<Engine> Create(std::string* err);
    // In the host's context (see HostDevice). `dev` must outlive the engine.
    static std::unique_ptr<Engine> CreateOnHostDevice(HostDevice* dev, std::string* err);
    virtual ~Engine() = default;

    virtual std::string Describe() const = 0;

    // frames[center] is denoised; the others are its neighbours, the array in
    // time order. All the same size; formats may differ. Thread-safe (serialised).
    // The output may be the memory of frames[center] (in place).
    virtual bool Process(const HostImage* frames, int n, int center, const Settings& s, const HostOutput& out,
                         Stats* stats, std::string* err) = 0;

    // Whether the engine holds a frame under this id (see HostImage::id). It
    // may be gone by the next Process: that call then does without it.
    virtual bool Holds(unsigned long long id, int width, int height) const = 0;

    // The noise profile kept under `key` (see Settings::profileKey).
    virtual Profile GetProfile(unsigned long long key) const = 0;
};

} // namespace pn::gpu
