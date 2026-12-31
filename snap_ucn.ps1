param(
    [string]$Prefix = "snap",
    [switch]$NoBeep
)

$py = "F:\UCNRL\.venv\Scripts\python.exe"
$argsList = @("-m", "ucnrl.bridge.snap_hotkey", "--prefix", $Prefix)
if ($NoBeep) { $argsList += "--no-beep" }
& $py @argsList
