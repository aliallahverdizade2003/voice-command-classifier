# Local fixtures for the demo checkpoint only. Hold Mark out of training.
param([string]$Destination = "$env:TEMP\NovaV4")
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$format = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(16000,16,1)
$voice = New-Object System.Speech.Synthesis.SpeechSynthesizer
$null = New-Item -ItemType Directory -Force -Path $Destination
try {
    foreach ($speaker in 'David','Zira','Mark') {
        $name = ($voice.GetInstalledVoices() | Where-Object {$_.VoiceInfo.Name -like "*$speaker*"} | Select-Object -First 1).VoiceInfo.Name
        if (!$name) { Write-Warning "Missing $speaker"; continue }
        $voice.SelectVoice($name)
        foreach ($rate in -3,-1,1,3) {
            $voice.Rate = $rate
            $phrases = 'Hey Nova','Hey, Nova','Hey Novah','Hey','Nova','Hey Nora','Okay','Hey Google','Hey Noah','hello','doctor','freeze','increase gain','Hey Nola','go back','Nora','hey there','play music','Hey Sarah','over','emergency','no thank you'
            for ($i=0; $i -lt $phrases.Count; $i++) {
                $voice.SetOutputToWaveFile((Join-Path $Destination "$speaker-$i-$rate.wav"), $format)
                $voice.Speak($phrases[$i])
                $voice.SetOutputToNull()
            }
        }
    }
} finally { $voice.Dispose() }
