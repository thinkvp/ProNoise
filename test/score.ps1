# PSNR / SSIM of raw B,G,R,A frames (or any video file) against the clean clip.
#   .\score.ps1 work\out.bgra [-Ref work\clean.mkv] [-Size 1920x1080]
# Prints one line: name, PSNR (dB, over R, G, B), SSIM.
param([Parameter(Mandatory)][string]$File, [string]$Ref = "$PSScriptRoot\work\clean.mkv", [string]$Size = '1920x1080')
$in = if ($File -match '\.bgra$') { @('-f', 'rawvideo', '-pix_fmt', 'bgra', '-s', $Size, '-r', '25', '-i', $File) } else { @('-i', $File) }
$log = & ffmpeg -hide_banner -nostats @in -i $Ref -lavfi "[0]format=gbrp[a];[1]format=gbrp[b];[a][b]psnr[p];[0]format=gbrp[c];[1]format=gbrp[d];[c][d]ssim;[p]nullsink" -f null - 2>&1 | Out-String
$psnr = if ($log -match 'PSNR.*?average:([\d.]+)') { $Matches[1] } else { '?' }
$ssim = if ($log -match 'SSIM.*?All:([\d.]+)') { $Matches[1] } else { '?' }
'{0,-28} PSNR {1} dB   SSIM {2}' -f (Split-Path $File -Leaf), $psnr, $ssim
