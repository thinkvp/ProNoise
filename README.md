# ProNoise

GPU video noise reduction for Premiere Pro. It measures the noise from the
footage itself, so there is no profile to build: drop it on a clip and it
works.

![Original and ProNoise side by side, with 200% zooms on a dark TV screen and a jacket's weave](images/comparison.png)

- **No profile to pick.** The noise is measured continuously from the
  differences between neighbouring frames, per brightness level and grain
  size, and corrected for noise the camera's codec carries from frame to
  frame.
- **Motion-compensated.** Each frame is averaged with up to 3 neighbours
  each side where they match, following the motion (optical flow on the GPU).
- **Keeps texture.** What is left is cleaned up within the frame, lightly by
  default, so skin, hair and fabric keep their detail. Colour is kept where
  the picture has detail (an iris, a lip line).
- **Fast.** Runs in Premiere's CUDA GPU pipeline: frames stay on the GPU.

## Requirements

- Adobe Premiere Pro 2026 (26.x), Windows 10 or 11 (64-bit)
- NVIDIA GeForce RTX 20-series or newer with a current driver. Without a
  usable NVIDIA GPU the effect passes the footage through unchanged.
- Best with Premiere's renderer set to *Mercury Playback Engine GPU
  Acceleration (CUDA)* (File > Project Settings > General).

## Install

Download the latest release from
[Releases](https://github.com/thinkvp/ProNoise/releases):

- **Installer:** run `ProNoise-v…-setup.exe` (uninstall from Windows
  Settings > Apps), or
- **Zip:** close Premiere Pro, After Effects and Media Encoder, unzip, and
  run `Install ProNoise.bat`.

In Premiere Pro: **Effects > Video Effects > ProNoise > ProNoise**. On log
footage, put it before the LUT / Lumetri Color.

## Controls

| Control | Range, default | |
|---|---|---|
| Strength | 0-300, 100 | How much of the measured noise to take out. 0 leaves the footage untouched. Mostly sets how readily neighbouring frames are averaged in. |
| Sharpen | 0-100, 0 | Extra crispness on edges and texture the denoiser found (not the noise). 20-50 is the useful range. |
| Advanced > Colour noise | 0-400, 150 | The same for the colour channels, relative to Strength. 0 leaves colour noise as it is. |
| Advanced > Fine / Medium / Coarse grain | 0-300, 100 each | Clean-up of the brightness within the frame, by grain size. Lower keeps more texture; it matters most where things move. |
| Advanced > Frames each side | 0-3, 3 | Neighbouring frames used. 0 = within the frame only. |
| Advanced > Motion tolerance | 10-300, 100 | How loosely a neighbour may match and still be used. Lower it if moving things smear. |
| Advanced > Moving areas | 0-200, 100 | Clean-up where neighbouring frames can't be used (a talking face, hair): higher is steadier and softer. About 50 keeps more skin texture on close-ups. |
| Advanced > Mix | 0-100, 100 | Blend with the original. |
| Advanced > View | Result / Frames used / Removed noise | For checking: where neighbours were used (white = all), or what was taken out (x4 around grey). |
| Advanced > Write debug log | off | One line per frame in `%TEMP%\ProNoise.log`. |
| ProNoise v… > Check for updates | button | Opens the Releases page; the row shows the installed version. |

## How it works

For each frame and its neighbours:

1. **Motion.** DIS optical flow from the frame to every neighbour on the GPU
   (from [OneEighty](https://github.com/thinkvp/OneEighty)); each neighbour
   is warped onto the frame.
2. **Noise profile.** The frame minus its nearest warped neighbour holds
   twice the noise and, where the motion is right, little else. Its robust
   RMS gives the noise level per channel (Y, Cb, Cr), per brightness band and
   per pyramid level. It is corrected for noise the codec carries from frame
   to frame (from how much more frames two apart differ) and averaged over
   frames, so it follows the clip.
3. **Temporal.** Per pixel, each neighbour is averaged in when its 5 x 5
   patch matches the frame to within the measured noise. What is left of the
   noise is tracked per pixel, counting the share the frames have in common.
4. **Spatial.** A Laplacian pyramid of the result, each band scaled by a
   local Wiener gain against the noise left: light on fine grain by default,
   more where few neighbours matched. Chroma is kept wherever the luma shows
   real detail.

It works on the frame's values as they are (gamma or log), in 32-bit float.
In Premiere's GPU pipeline the engine keeps the frames it has seen, so a
frame's neighbours are usually already on the GPU; Premiere is asked for
them only after a jump.

## Limitations

- NVIDIA GPUs only (CUDA).
- The first frame after jumping to a new spot takes longer: its neighbours
  have to be fetched.
- With Premiere's software renderer the effect still works, but fetching
  neighbouring frames through the After Effects API is very slow.
- The noise profile follows the clip; across a hard cut it takes a few
  frames to settle.

## Building from source

Needs Visual Studio 2022 Build Tools, the CUDA Toolkit 13 (`CUDA_PATH`, or
the default install folder) and the Adobe After Effects and Premiere Pro
SDKs (licensed separately by Adobe, not in this repository) unpacked into
`sdk\ae` and `sdk\premiere`.

```
plugin\build.bat              # -> plugin\build\ProNoise.aex + pn_offline.exe, GPU code for this machine
plugin\build.bat release      # GPU code for RTX 20-series and newer
plugin\install.bat            # once, as administrator: links Adobe's plug-in folder to plugin\build
python release\make_release.py   # -> dist\ProNoise-v<ver>-setup.exe (Inno Setup 6) and -win64.zip
```

`build.bat` works while Premiere is open (it moves the loaded plug-in
aside); restart Premiere to load the new build. Remove the `install.bat`
link (`rmdir`) before installing a release on the same machine.

| Folder | |
|---|---|
| `plugin\gpu` | the denoising engine (CUDA) and the optical flow |
| `plugin` | the Premiere effect: controls and rendering (`ProNoise.cpp`), Premiere's GPU pipeline (`GpuFilter.cpp`, `PremiereGpu.cpp`) |
| `plugin\tools\pn_offline.cpp` | offline test tool: raw frames in, denoised frames out, through the same engine |
| `test` | synthetic test clips with a known clean answer, scoring (PSNR / SSIM), crops; needs ffmpeg |
| `release` | installer script, release packaging, the README that ships with it |

Testing without Premiere: `test\make_test_clip.ps1` makes the synthetic
clips, `test\run.ps1 noisy_25` denoises one and scores it against the clean
version. Any clip: `ffmpeg -i clip.mp4 -f rawvideo -pix_fmt bgra in.bgra`,
then `pn_offline in.bgra W H out.bgra` (options at the top of
`pn_offline.cpp`).

## Licence

MIT, see [LICENSE](LICENSE). Third-party components: see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
