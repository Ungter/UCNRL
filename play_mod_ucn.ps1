param(
    [switch]$Live,
    [ValidateSet("hybrid", "memory")][string]$State = "hybrid",
    [string]$Ckpt = "",
    [string]$Record = "",
    [switch]$ManualArm,
    [ValidateSet("auto", "dxgi", "gdi")][string]$Capture = "auto",
    [double]$GlideMs = 40.0
)

$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$argsList = @("-m", "ucnrl.bridge.play_mod", "--state", $State, "--glide-ms", "$GlideMs", "--capture", $Capture)
if ($Live) { $argsList += "--live" }
if ($ManualArm) { $argsList += "--manual-arm" }
if ($Ckpt -ne "") { $argsList += @("--ckpt", $Ckpt) }
if ($Record -ne "") { $argsList += @("--record", $Record) }
& $py @argsList
