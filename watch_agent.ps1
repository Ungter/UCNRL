param(
    [string]$Mode = "50/20",
    [string]$Ckpt = "",
    [int]$Seed = 99999,
    [double]$Speed = 1.0
)

$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$argsList = @("-m", "ucnrl.viz.live_viewer", "--mode", $Mode, "--seed", "$Seed", "--speed", "$Speed")
if ($Ckpt -ne "") {
    $argsList += @("--ckpt", $Ckpt)
}
& $py @argsList
