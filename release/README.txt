ProNoise {VERSION}
==================

GPU video noise reduction for Premiere Pro. It measures the noise from the
footage itself - per brightness level and grain size, from the differences
between neighbouring frames - so there is no profile to build: drop it on a
clip and it works. It averages each frame with its neighbours where they
match (following the motion), then cleans up what is left within the frame.

https://github.com/thinkvp/ProNoise


REQUIREMENTS
  - Adobe Premiere Pro (tested with Premiere Pro 2026 / 26.x)
  - Windows 10 or 11 (64-bit)
  - NVIDIA GeForce RTX 20-series or newer with a current driver. Without a
    usable NVIDIA GPU the effect passes the footage through unchanged.
  - Fastest with Premiere's renderer on "Mercury Playback Engine GPU
    Acceleration (CUDA)" (File > Project Settings > General): frames then
    stay on the GPU.


INSTALL
  Installer: run ProNoise-v...-setup.exe (uninstall from Windows Settings >
  Apps). Or, from the zip:
  1. Close Premiere Pro, After Effects and Media Encoder.
  2. Double-click "Install ProNoise.bat" and allow it to make changes.
  3. Start Premiere Pro: Effects > Video Effects > ProNoise > ProNoise.
  To remove a zip install, run "Uninstall ProNoise.bat".


USING IT
  Drop the effect on a clip. On log footage put it before the LUT / Lumetri
  colour. The defaults are a light touch that keeps texture (skin, fabric);
  turn Strength up for more.

  Strength            How much of the measured noise to take out (0 = the
                      footage untouched). Mostly sets how readily
                      neighbouring frames are averaged in.
  Sharpen             Extra crispness on edges and texture the denoiser
                      found (not the noise). 20-50 is the useful range.
  Advanced
    Colour noise      The same for the colour channels, relative to
                      Strength. Colour is kept where the picture has detail
                      (an iris, a lip line).
    Fine / Medium /   Clean-up of the brightness within the frame, by grain
    Coarse grain      size. Lower keeps more texture; it matters most where
                      things move.
    Frames each side  Neighbouring frames used (0-3).
    Motion tolerance  How loosely a neighbour may match and still be used.
                      Lower it if moving things smear.
    Moving areas      Clean-up where neighbouring frames can't be used (a
                      talking face, hair): higher is steadier and softer.
    Mix               Blend with the original.
    View              Result, Frames used (white = all neighbours used) or
                      Removed noise (x4) - for checking.
    Write debug log   One line per frame in %TEMP%\ProNoise.log.
  Check for updates   Opens the releases page in your browser; the row
                      shows the installed version.

  Settings saved in projects made with an earlier version keep their
  values; reset the effect to get the current defaults.


TIPS
  - The first frame after jumping to a new spot takes a little longer (it
    needs its neighbours). Frames each side 2 is a little faster than 3.
  - For 10-bit, log or graded footage, tick "Render at Maximum Depth" when
    exporting so the effect works in 32-bit float.


LICENCE
  MIT - see LICENSE.txt. Third-party components: see THIRD_PARTY_NOTICES.md.
