<#
.SYNOPSIS
    Reproduce every result in the report: data -> experiments -> figures -> statistical tests.

.DESCRIPTION
    The script only calls the commands listed in the README ("Reproducing the results"); no logic of its own.
    The runner skips jobs that already have results, so rerunning after an interruption is safe.

    -Mode quick : checks the pipeline in minutes (small n, 1 seed); writes to results_local/reproduce.
    -Mode full  : the real scaling protocol; writes to results/. Takes hours.

.EXAMPLE
    .\scripts\reproduce.ps1 -Mode quick
.EXAMPLE
    .\scripts\reproduce.ps1 -Mode full -Workers 4 -HostLabel lab-server
#>
[CmdletBinding()]
param(
    [ValidateSet("quick", "full")]
    [string]$Mode = "quick",
    [string[]]$Datasets = @("covtype", "fashion_mnist"),
    [string[]]$Models = @("logreg", "linear_svm", "rbf_svm", "rff_svm", "nystroem_svm", "mlp"),
    [int]$Workers = 0,
    [string]$Results = "",
    [string]$HostLabel = "",
    [string]$Reference = "rbf_svm",
    [string]$Python = "python",
    [switch]$IncludeDefault,
    [switch]$SkipRun
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

if ($Mode -eq "quick") {
    $protocol = "quick"
    if (-not $Results) { $Results = "results_local/reproduce" }
    $IncludeDefault = $true  # quick also works before tuning
} else {
    $protocol = "scaling"
    if (-not $Results) { $Results = "results" }
}

function Invoke-Step([string]$Title, [string[]]$Arguments) {
    Write-Host ""
    Write-Host "==> $Title" -ForegroundColor Cyan
    Write-Host "    $Python $($Arguments -join ' ')"
    # Python logs to stderr, which PowerShell 5.1 treats as an error under Stop; check the exit code only.
    $ErrorActionPreference = "Continue"
    & $Python @Arguments 2>&1 | ForEach-Object { "$_" }
    $code = $LASTEXITCODE
    $ErrorActionPreference = "Stop"
    if ($code -ne 0) {
        throw "Step '$Title' failed (exit code $code). See the log above."
    }
}

$common = @("protocol=$protocol", "paths.results=$Results")
if ($Workers -gt 0) { $common += "n_workers=$Workers" }
if ($HostLabel) { $common += "host_label=$HostLabel" }
$filter = @()
if ($IncludeDefault) { $filter += "--include-default" }

$start = Get-Date
foreach ($ds in $Datasets) {
    Invoke-Step "Prepare data: $ds" @("-m", "svmscale.data.prepare", "--dataset", $ds, "--verify")
}

if (-not $SkipRun) {
    foreach ($ds in $Datasets) {
        Invoke-Step "Run $protocol on $ds" (
            @("-m", "svmscale.run", "-m", "model=$($Models -join ',')", "dataset=$ds") + $common
        )
    }
}

foreach ($ds in $Datasets) {
    $base = @("--root", $Results, "--protocol", $protocol, "--dataset", $ds) + $filter
    Invoke-Step "Figures: $ds" (@("-m", "svmscale.analysis.plots") + $base)
    Invoke-Step "Statistical tests: $ds" (@("-m", "svmscale.analysis.stats", "--reference", $Reference) + $base)
}

$elapsed = (Get-Date) - $start
Write-Host ""
Write-Host ("Done in {0:hh\:mm\:ss}. Figures: {1}/figures/{2}/, tables: {1}/tables/{2}/" -f $elapsed, $Results, $protocol) -ForegroundColor Green
