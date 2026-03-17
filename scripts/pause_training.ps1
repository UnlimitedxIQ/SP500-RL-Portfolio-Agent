param(
    [Parameter(Mandatory = $true)]
    [string]$RunId,
    [string]$RunsDir = ""
)

$scriptRoot = if ($PSScriptRoot) { $PSScriptRoot } else { Split-Path -Parent $MyInvocation.MyCommand.Path }
if ([string]::IsNullOrWhiteSpace($RunsDir)) {
    $RunsDir = Join-Path (Split-Path -Parent $scriptRoot) 'runs'
}

$runRoot = Join-Path $RunsDir $RunId
if (-not (Test-Path $runRoot)) {
    throw "Run not found: $runRoot"
}

$controlDir = Join-Path $runRoot 'control'
New-Item -ItemType Directory -Force -Path $controlDir | Out-Null
$pauseFlag = Join-Path $controlDir 'pause.flag'
Set-Content -Path $pauseFlag -Value (Get-Date -Format o) -Encoding utf8

$pidFile = Join-Path $runRoot 'pid.txt'
if (Test-Path $pidFile) {
    $pidValue = (Get-Content -Path $pidFile -Raw).Trim()
    Write-Output "Pause requested for run $RunId (pid=$pidValue)."
} else {
    Write-Output "Pause requested for run $RunId."
}
Write-Output "Flag: $pauseFlag"
Write-Output 'Training will pause at the next safe checkpoint.'
