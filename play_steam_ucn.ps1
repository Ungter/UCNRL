param(
    [switch]$Live,
    [switch]$Calibrate,
    [string]$Ckpt = "",
    [double]$GlideMs = 40.0
)

$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$argsList = @("-m", "ucnrl.bridge.play_steam", "--glide-ms", "$GlideMs")
if ($Live) { $argsList += "--live" }
if ($Calibrate) { $argsList += "--calibrate" }
if ($Ckpt -ne "") { $argsList += @("--ckpt", $Ckpt) }
& $py @argsList
