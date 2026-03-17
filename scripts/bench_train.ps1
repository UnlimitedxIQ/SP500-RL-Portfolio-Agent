param(
    [Parameter(Mandatory = $true)]
    [string]$Config,
    [string]$RunId = $(Get-Date -Format 'yyyyMMdd_HHmmss'),
    [string]$Python = '.venv\Scripts\python.exe'
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

$sw = [System.Diagnostics.Stopwatch]::StartNew()
& $Python -m run_experiment --config $Config --run-id $RunId
$code = $LASTEXITCODE
$sw.Stop()

Write-Host ("elapsed_sec={0:N2} run_id={1} exit_code={2}" -f $sw.Elapsed.TotalSeconds, $RunId, $code)
exit $code
