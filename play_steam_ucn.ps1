param(
    [switch]$Live,
    [switch]$Calibrate,
    [string]$Ckpt = "",
    [double]$GlideMs = 40.0
)

$py = "F:\UCNRL\.venv\Scripts\python.exe"
$argsList = @("-m", "ucnrl.bridge.play_steam", "--glide-ms", "$GlideMs")
if ($Live) { $argsList += "--live" }
if ($Calibrate) { $argsList += "--calibrate" }
if ($Ckpt -ne "") { $argsList += @("--ckpt", $Ckpt) }
& $py @argsList
