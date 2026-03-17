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

$pauseFlag = Join-Path (Join-Path $runRoot 'control') 'pause.flag'
if (Test-Path $pauseFlag) {
    Remove-Item -Path $pauseFlag -Force
    Write-Output "Resume requested for run $RunId."
} else {
    Write-Output "No pause flag present for run $RunId."
}
