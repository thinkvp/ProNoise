# Side-by-side crop of one frame from several clips in work\, for a look.
# A clip is named without extension: <name>.bgra (8-bit raw), <name>.bgra64 (16-bit raw), or .mkv / .mov / .mp4.
#   .\crop.ps1 -Out work\cmp.png -Frame 20 -Rect 400:300:560:420 [-Zoom 2] [-SLog3] [-Gain 1.0] noisy_25 out_noisy_25 clean
# -SLog3: view through the approximate S-Log3 -> Rec.709 curve (slog3_view.cube).
# -Gain:  contrast around mid grey after that, to make faint noise visible.
[CmdletBinding(PositionalBinding = $false)]
param([Parameter(Mandatory)][string]$Out, [int]$Frame = 20, [string]$Rect = '400:300:560:420', [int]$Zoom = 2,
      [switch]$SLog3, [double]$Gain = 1.0, [string]$Size = '1920x1080',
      [Parameter(ValueFromRemainingArguments)][string[]]$Clips)
$work = Join-Path $PSScriptRoot 'work'
$view = ''
if ($SLog3) { $view += "format=gbrp16le,lut1d=file='" + (($PSScriptRoot -replace '\\', '/') -replace ':', '\:') + "/slog3_view.cube',eq=saturation=1.4," }
if ($Gain -ne 1.0) { $view += 'eq=contrast=' + $Gain.ToString([Globalization.CultureInfo]::InvariantCulture) + ',' }
$in = @(); $graph = ''; $i = 0
foreach ($c in $Clips) {
    if (Test-Path "$work\$c.bgra") { $in += @('-f', 'rawvideo', '-pix_fmt', 'bgra', '-s', $Size, '-i', "$work\$c.bgra") }
    elseif (Test-Path "$work\$c.bgra64") { $in += @('-f', 'rawvideo', '-pix_fmt', 'bgra64le', '-s', $Size, '-i', "$work\$c.bgra64") }
    else { $in += @('-i', (Get-ChildItem $work -Filter "$c.*" | Where-Object Extension -in '.mkv', '.mov', '.mp4' | Select-Object -First 1).FullName) }
    $graph += "[$i]select=eq(n\,$Frame),crop=$Rect,${view}scale=iw*${Zoom}:ih*${Zoom}:flags=neighbor,format=rgb24[v$i];"
    $i++
}
$graph += (0..($i - 1) | ForEach-Object { "[v$_]" }) -join ''
$graph += $(if ($i -gt 1) { "hstack=$i" } else { 'null' })
& ffmpeg -v error -y @in -filter_complex $graph -frames:v 1 $Out
