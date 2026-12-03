@echo off
rem Builds build\ProNoise.aex (x64 Release) plus the offline test tool build\pn_offline.exe, with the
rem VS 2022 Build Tools and the CUDA toolkit. Close Premiere first (it locks the .aex).
rem   build.bat           GPU code for this machine's class of GPU only (RTX 50: fast to compile)
rem   build.bat release   GPU code for RTX 20-series and newer
setlocal
cd /d "%~dp0"
set "PATH=%PATH%;C:\Program Files (x86)\Microsoft Visual Studio\Installer"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1

rem Adobe SDKs (not in git, Adobe licence): sdk\ae, sdk\premiere
set "SDK=%~dp0..\sdk\ae\Examples"
if not defined CUDA_PATH set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4"
set "OUT=%~dp0build"
set "OBJ=%~dp0build\obj"
if not exist "%OBJ%" mkdir "%OBJ%"

set CFLAGS=/nologo /c /O2 /EHsc /MD /W3 /WX /std:c++17 /DMSWindows /DWIN32 /D_WINDOWS /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS
set AEINC=/I "%SDK%\Headers" /I "%SDK%\Headers\SP" /I "%SDK%\Util" /I "%SDK%\Resources"
rem Premiere SDK headers, for PremiereGpu.cpp only (they clash with the AE SDK headers)
set PRINC=/I "%~dp0..\sdk\premiere\Examples\Headers"
set CUDALIBS="%CUDA_PATH%\lib\x64\cudart_static.lib" "%CUDA_PATH%\lib\x64\cuda.lib"
set GENCODE=-gencode arch=compute_120,code=sm_120
if /i "%~1"=="release" set GENCODE=-gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 -gencode arch=compute_120,code=compute_120

echo [1/5] PiPL resource
cl /nologo /I "%SDK%\Headers" /EP ProNoisePiPL.r > "%OBJ%\ProNoisePiPL.rr" || exit /b 1
"%SDK%\Resources\PiPLtool.exe" "%OBJ%\ProNoisePiPL.rr" "%OBJ%\ProNoisePiPL.rrc" || exit /b 1
cl /nologo /D "MSWindows" /EP "%OBJ%\ProNoisePiPL.rrc" > "%OBJ%\ProNoisePiPL.rc" || exit /b 1
rc /nologo /fo "%OBJ%\ProNoisePiPL.res" "%OBJ%\ProNoisePiPL.rc" || exit /b 1

echo [2/5] Compile C++
cl %CFLAGS% %AEINC% /Fo"%OBJ%\\" ProNoise.cpp || exit /b 1
cl %CFLAGS% /I "%CUDA_PATH%\include" /Fo"%OBJ%\\" Log.cpp tools\pn_offline.cpp || exit /b 1
cl %CFLAGS% %PRINC% /Fo"%OBJ%\\" PremiereGpu.cpp GpuFilter.cpp || exit /b 1

echo [3/5] Compile CUDA
rem Per-thread default stream, as OneEighty: in Premiere's CUDA context our work must not queue behind
rem (or hold up) Premiere's own streams, as the legacy default stream would.
"%CUDA_PATH%\bin\nvcc.exe" -c -O3 -std=c++17 --default-stream per-thread -Xcompiler "/MD /EHsc /W3" ^
   %GENCODE% -o "%OBJ%\GpuDenoise.obj" gpu\GpuDenoise.cu || exit /b 1

echo [4/5] Link offline test tool
link /nologo /OUT:"%OUT%\pn_offline.exe" "%OBJ%\pn_offline.obj" "%OBJ%\GpuDenoise.obj" %CUDALIBS% || exit /b 1

echo [5/5] Link plugin
rem CUDA 13's cuda.lib/cudart_static load the NVIDIA driver at runtime (no nvcuda.dll import),
rem so the plugin still loads on machines without NVIDIA (and passes frames through).
rem Premiere keeps the loaded .aex open, but Windows lets a loaded file be renamed: the old one is
rem moved aside (and deleted by a later build), so a build works while Premiere runs. Premiere
rem loads the new one at its next start.
del /q "%OUT%\ProNoise.old-*" >nul 2>nul
if exist "%OUT%\ProNoise.aex" del /q "%OUT%\ProNoise.aex" >nul 2>nul
if exist "%OUT%\ProNoise.aex" ren "%OUT%\ProNoise.aex" "ProNoise.old-%RANDOM%" || exit /b 1
link /nologo /DLL /OUT:"%OUT%\ProNoise.aex" /IMPLIB:"%OBJ%\ProNoise.lib" ^
   "%OBJ%\ProNoise.obj" "%OBJ%\Log.obj" "%OBJ%\PremiereGpu.obj" "%OBJ%\GpuFilter.obj" "%OBJ%\GpuDenoise.obj" ^
   "%OBJ%\ProNoisePiPL.res" %CUDALIBS% kernel32.lib user32.lib shell32.lib dxgi.lib || exit /b 1

echo BUILD OK: %OUT%\ProNoise.aex
