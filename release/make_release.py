"""Package a release from the current build:

    plugin\\build.bat release      (GPU code for RTX 20-series and newer)
    python release/make_release.py

-> dist/ProNoise-v<version>-setup.exe   Inno Setup installer (needs Inno Setup 6)
-> dist/ProNoise-v<version>-win64.zip   manual install: .aex + install / uninstall
                                        scripts, README.txt, LICENSE, notices
The version is read from plugin/ProNoiseParams.h.
--dist <folder>: write there instead of dist/ (to try a package without
touching released files).
--test-root <folder>: also build a dry-run installer that installs under that
folder (no administrator rights; see TestRoot in ProNoise.iss).
"""
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REL = ROOT / "release"
AEX = ROOT / "plugin" / "build" / "ProNoise.aex"

params = (ROOT / "plugin" / "ProNoiseParams.h").read_text(encoding="utf-8")
ver = ".".join(re.search(rf"#define {k}\s+(\d+)", params).group(1) for k in ("MAJOR_VERSION", "MINOR_VERSION", "BUG_VERSION"))
if not AEX.exists():
    raise SystemExit(f"{AEX} not found - run plugin\\build.bat release first")

# The release build carries GPU code for every supported card (build.bat release): a build for this
# machine's GPU only would fail on other cards. cuobjdump lists what the .aex holds.
cuda = Path(os.environ.get("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4"))
cuobjdump = cuda / "bin" / "cuobjdump.exe"
if cuobjdump.exists():
    r = subprocess.run([str(cuobjdump), "--list-elf", str(AEX)], capture_output=True, text=True)
    archs = sorted(set(re.findall(r"sm_(\d+)", r.stdout)), key=int)
    need = ["75", "86", "89", "120"]
    if [a for a in need if a not in archs]:
        raise SystemExit(f"{AEX} has GPU code for sm_{', sm_'.join(archs) or '?'} only - run plugin\\build.bat release")
    print("GPU code for sm_" + ", sm_".join(archs))
else:
    print(f"warning: {cuobjdump} not found, GPU architectures not checked")

dist = Path(sys.argv[sys.argv.index("--dist") + 1]).resolve() if "--dist" in sys.argv else ROOT / "dist"
dist.mkdir(parents=True, exist_ok=True)
readme = (REL / "README.txt").read_text(encoding="utf-8").replace("{VERSION}", f"v{ver}")
(dist / "README.txt").write_text(readme.replace("\n", "\r\n"), encoding="utf-8", newline="")

# ---- zip (manual install)
out = dist / f"ProNoise-v{ver}-win64.zip"
folder = f"ProNoise-v{ver}"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(AEX, f"{folder}/ProNoise.aex")
    for name in ("Install ProNoise.bat", "Uninstall ProNoise.bat"):
        z.write(REL / name, f"{folder}/{name}")
    z.write(dist / "README.txt", f"{folder}/README.txt")
    z.write(ROOT / "LICENSE", f"{folder}/LICENSE.txt")
    z.write(ROOT / "THIRD_PARTY_NOTICES.md", f"{folder}/THIRD_PARTY_NOTICES.md")
print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")

# ---- installer (Inno Setup)
candidates = [shutil.which("ISCC"),
              Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Inno Setup 6" / "ISCC.exe",
              Path(r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe"),
              Path(r"C:\Program Files\Inno Setup 6\ISCC.exe")]
iscc = next((Path(c) for c in candidates if c and Path(c).exists()), None)
if not iscc:
    print("Inno Setup 6 not found: skipped the installer")
else:
    builds = [[]]
    if "--test-root" in sys.argv:
        builds.append([f"/DTestRoot={Path(sys.argv[sys.argv.index('--test-root') + 1]).resolve()}"])
    for extra in builds:
        r = subprocess.run([str(iscc), "/Q", f"/DAppVersion={ver}", f"/DRootDir={ROOT}", f"/DDistDir={dist}"] + extra +
                           [str(REL / "ProNoise.iss")], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(r.stdout + r.stderr)
        exe = dist / f"ProNoise-v{ver}-setup{'-test' if extra else ''}.exe"
        print(f"wrote {exe} ({exe.stat().st_size / 1e6:.1f} MB)")
print(f"version {ver}")
