# Denoise one of the test clips with pn_offline and score it against the clean clip.
#   .\run.ps1 noisy_25 [-Tag name] [pn_offline options...]
# Writes work\out_<clip>[_<tag>].bgra and prints timing (last line of the tool) + PSNR / SSIM.
param([Parameter(Mandatory)][string]$Clip, [string]$Tag = '', [Parameter(ValueFromRemainingArguments)][string[]]$Opts)
$work = Join-Path $PSScriptRoot 'work'
$out = Join-Path $work ("out_$Clip" + $(if ($Tag) { "_$Tag" } else { '' }) + '.bgra')
$log = & "$PSScriptRoot\..\plugin\build\pn_offline.exe" "$work\$Clip.bgra" 1920 1080 $out -quiet @Opts
$mean = ($log | Where-Object { $_ -match '^mean of' }) -replace '^mean of \d+ frames: ', ''
$score = & "$PSScriptRoot\score.ps1" $out
"$score   [$($Opts -join ' ')]"
"    $mean"
