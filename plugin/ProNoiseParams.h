#pragma once
// Effect parameters and shared helpers. No SDK includes here (kept free of
// Adobe headers so any translation unit can use it).

#define PN_NAME        "ProNoise"
#define PN_MATCH_NAME  "ThinkVP ProNoise"
#define PN_CATEGORY    "ProNoise"
#define PN_DESCRIPTION "GPU noise reduction that measures the noise from the footage itself."
#define PN_RELEASES_URL "https://github.com/thinkvp/ProNoise/releases"

// Keep in sync with AE_Effect_Version in ProNoisePiPL.r
#define MAJOR_VERSION 0
#define MINOR_VERSION 1
#define BUG_VERSION   1
#define STAGE_VERSION PF_Stage_DEVELOP
#define BUILD_VERSION 1

// Parameter indices in UI order (0 = input layer; group start/end markers
// count as parameters in the AE API).
enum
{
    PN_INPUT = 0,
    PN_STRENGTH,   // strength (temporal and spatial), % of PN_STRENGTH_SCALE x the measured noise level
    PN_SHARPEN,    // extra gain on clear luma detail, %
    PN_ADV_START,  // ---- "Advanced"
    PN_CHROMA,     // chroma strength relative to Strength, %
    PN_FINE,       // spatial step on the luma, finest pyramid level, % (colour: PN_CHROMA alone)
    PN_MEDIUM,     // ... level 1
    PN_COARSE,     // ... levels 2 and up
    PN_RADIUS,     // neighbouring frames each side
    PN_TEMPORAL,   // temporal tolerance, %
    PN_MOVING,     // spatial clean-up where no neighbour could be used, %
    PN_MIX,        // result over original, %
    PN_VIEW,
    PN_LOG,
    PN_ADV_END,    // ----
    PN_UPDATES,    // "Check for updates" button: opens PN_RELEASES_URL
    PN_NUM_PARAMS
};

// Disk IDs identify parameters in saved projects: never reuse a retired ID.
enum
{
    PN_STRENGTH_DISK_ID = 1,
    PN_ADV_START_DISK_ID = 2,
    PN_CHROMA_DISK_ID = 3,
    PN_RADIUS_DISK_ID = 4,
    PN_TEMPORAL_DISK_ID = 5,
    PN_MIX_DISK_ID = 6,
    PN_VIEW_DISK_ID = 7,
    PN_LOG_DISK_ID = 8,
    PN_ADV_END_DISK_ID = 9,
    PN_SHARPEN_DISK_ID = 10,
    PN_FINE_DISK_ID = 11,
    PN_MEDIUM_DISK_ID = 12,
    PN_COARSE_DISK_ID = 13,
    PN_MOVING_DISK_ID = 14,
    PN_UPDATES_DISK_ID = 15,
};

// "Moving areas" (p = value / 100): where the temporal step could use no
// neighbour, the spatial step cleans for up to (1 + 2p) x Strength, never
// for more than (1 + p) x Strength of the measured noise (Settings::
// movingSpatial / movingCap). At 100 (3 and 2): a talking presenter's eyes,
// hair and beard steady without losing their detail (3 Dec 2026).
inline float PnMovingSpatial(double pct) { return (float)(1.0 + 2.0 * pct / 100.0); }
inline float PnMovingCap(double pct) { return (float)(1.0 + pct / 100.0); }

// The sliders at their defaults (100, Colour noise 150) are the look picked by
// eye in Premiere on 3 Dec 2026, as the sliders read then: Strength 200,
// Fine / Medium / Coarse 30 / 25 / 75, Motion tolerance 10. A wide, hard
// temporal match (most neighbours averaged in, none half) and a light
// clean-up of fine grain within the frame: the earlier defaults (0.75, all
// levels 1, tolerance 1) smoothed and lost detail.
//
// Strength 100 = this x the measured noise level, for both steps.
#define PN_STRENGTH_SCALE 1.5
// Fine / Medium / Coarse 100 = these x Strength in the spatial step (luma).
#define PN_FINE_BASE 0.3
#define PN_MEDIUM_BASE 0.25
#define PN_COARSE_BASE 0.75
inline float PnBand(double base, double pct) { return (float)(base * (pct > 0 ? pct : 0) / 100.0); }
// Motion tolerance: 100 = 0.1 (Settings::temporal: a hard cut at the
// measured noise x Strength), 300 = 0.9 (about the soft match before 3 Dec
// 2026).
inline float PnTemporal(double pct) { return (float)(0.1 * (pct / 100.0) * (pct / 100.0)); }

// Popup entries are 1-based
enum
{
    PN_VIEW_RESULT = 1,
    PN_VIEW_SUPPORT, // where neighbouring frames were used (white = all of them)
    PN_VIEW_REMOVED, // what was taken out, x4 around grey
    PN_VIEW_COUNT = PN_VIEW_REMOVED
};
#define PN_VIEW_CHOICES "Result|Frames used|Removed noise"

#define PN_RADIUS_DEFAULT 3
#define PN_CHROMA_DEFAULT 150 // Colour noise: chroma strength, % of Strength (3 Dec 2026: 150 with the luma guide)
#define PN_RADIUS_MAX 3

namespace pn
{
// Appends a line to the debug log, %TEMP%\ProNoise.log (Log.cpp).
void Log(const char* fmt, ...);
} // namespace pn
