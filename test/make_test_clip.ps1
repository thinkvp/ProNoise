# Makes a clean 1080p test clip with a known-correct answer, and noisy versions of it.
#
# Scene: a 4K still photo under a slow camera pan (sub-pixel motion after the
# downscale: sky gradient, deep shadow, sand, rock, water) with a patch of
# fine rock texture swinging across it (moving subject, occlusion edges).
# Sources are Windows' own wallpapers (clean after the 2x downscale).
#
#   work\clean.mkv        lossless, the answer
#   work\noisy_<S>.mkv    + Gaussian noise of strength S on R, G, B, new every frame, lossless
#   work\cam_<S>.mp4      the same through a camera-like codec (H.264 4:2:0, 50 Mbit/s)
#   work\*.bgra           raw frames of each, for pn_offline
#
#   .\make_test_clip.ps1 [-Frames 50] [-Strengths 10,25]
param([int]$Frames = 50, [int[]]$Strengths = @(10, 25))
$ErrorActionPreference = 'Stop'
$work = Join-Path $PSScriptRoot 'work'
New-Item -ItemType Directory -Force $work | Out-Null
$bg = 'C:\Windows\Web\Screen\img100.jpg'
$fg = 'C:\Windows\Web\Wallpaper\Theme1\img3.jpg'

$graph = "[1]crop=520:520:700:300[fg];" +
         "[0][fg]overlay=x='1500+420*sin(2*PI*n/40)':y='820+7*n'[c];" +
         "[c]crop=3456:1944:'100+3*n':'60+1*n',scale=1920:1080:flags=lanczos,format=bgr0[out]"
ffmpeg -v error -y -loop 1 -framerate 25 -i $bg -loop 1 -framerate 25 -i $fg -filter_complex $graph -map '[out]' `
    -frames:v $Frames -c:v ffv1 "$work\clean.mkv"
ffmpeg -v error -y -i "$work\clean.mkv" -f rawvideo -pix_fmt bgra "$work\clean.bgra"

foreach ($s in $Strengths) {
    ffmpeg -v error -y -i "$work\clean.mkv" -vf "format=gbrp,noise=alls=${s}:allf=t,format=bgr0" -c:v ffv1 "$work\noisy_$s.mkv"
    ffmpeg -v error -y -i "$work\noisy_$s.mkv" -f rawvideo -pix_fmt bgra "$work\noisy_$s.bgra"
    ffmpeg -v error -y -i "$work\noisy_$s.mkv" -c:v libx264 -pix_fmt yuv420p -b:v 50M -maxrate 50M -bufsize 50M `
        -preset medium -g 12 -bf 2 -color_primaries bt709 -color_trc bt709 -colorspace bt709 "$work\cam_$s.mp4"
    ffmpeg -v error -y -i "$work\cam_$s.mp4" -f rawvideo -pix_fmt bgra "$work\cam_$s.bgra"
}
Get-ChildItem $work -Include *.mkv, *.mp4 -Recurse | Select-Object Name, @{n = 'MB'; e = { [math]::Round($_.Length / 1MB, 1) } }
