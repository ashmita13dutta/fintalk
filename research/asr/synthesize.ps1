# Synthesizes the utterances of a manifest with the Windows (OneCore) voices installed on this PC. Offline, nothing is sent anywhere.
#   powershell -NoProfile -ExecutionPolicy Bypass -File synthesize.ps1 -Manifest manifest.json -OutDir audio
# Manifest: a JSON list of {"id": "...", "voice": "Hemant", "text": "...", "speak": "optional spoken form"}; one <id>.wav is written per item (existing files are kept).
param([Parameter(Mandatory = $true)][string]$Manifest, [Parameter(Mandatory = $true)][string]$OutDir)

Add-Type -AssemblyName System.Runtime.WindowsRuntime
[Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType = WindowsRuntime] | Out-Null
[Windows.Storage.Streams.DataReader, Windows.Storage.Streams, ContentType = WindowsRuntime] | Out-Null

$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
        $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Await($op, $type) {
    $task = $asTask.MakeGenericMethod($type).Invoke($null, @($op))
    $task.Wait(-1) | Out-Null
    $task.Result
}

$voices = [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices
if ($Manifest -eq 'list') { $voices | ForEach-Object { "$($_.DisplayName) | $($_.Language) | $($_.Gender)" }; exit 0 }
$items = Get-Content -Raw -Encoding UTF8 $Manifest | ConvertFrom-Json
New-Item -ItemType Directory -Force $OutDir | Out-Null
$synth = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer
$done = 0
foreach ($item in $items) {
    $path = Join-Path $OutDir ($item.id + '.wav')
    if (Test-Path $path) { continue }
    $voice = $voices | Where-Object { $_.DisplayName -like "*$($item.voice)*" } | Select-Object -First 1
    if ($null -eq $voice) { Write-Output "NO VOICE $($item.voice) for $($item.id)"; continue }
    $synth.Voice = $voice
    $say = if ($item.speak) { $item.speak } else { $item.text }
    $stream = Await ($synth.SynthesizeTextToStreamAsync($say)) ([Windows.Media.SpeechSynthesis.SpeechSynthesisStream])
    $reader = New-Object Windows.Storage.Streams.DataReader($stream.GetInputStreamAt(0))
    Await ($reader.LoadAsync([uint32]$stream.Size)) ([uint32]) | Out-Null
    $bytes = New-Object byte[] ([int]$stream.Size)
    $reader.ReadBytes($bytes)
    [System.IO.File]::WriteAllBytes($path, $bytes)
    $done++
}
Write-Output "synthesized $done new file(s) into $OutDir"
