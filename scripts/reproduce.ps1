<#
.SYNOPSIS
    Reproduce every result in the report: data -> experiments -> figures -> statistical tests.

.DESCRIPTION
    The script only calls the commands listed in the README ("Reproduce"); no logic of its own.
    The runner skips jobs that already have results, so rerunning after an interruption is safe.

    -Mode quick : checks the pipeline in minutes (small n, 1 seed); writes to results_local/reproduce.
    -Mode full  : the real scaling protocol; writes to results/. Takes hours.

    Each model runs as its own command. A model with tuned values in
    configs/experiment/<dataset>_<model>.yaml runs from that file; the others run with their
    default hyperparameters (and are drawn dashed). Full mode runs 4 parallel jobs with one BLAS
    thread each, as the official run did; on Covertype the kernel approximations and the MLP run
    2 jobs instead (one RFF or Nystroem job needs about 14 GB at the full pool). Pass -Workers to
    force one value for every model. Statistical tests are computed against the RBF SVM and
    against RFF (the 5-seed reference for paired t-tests).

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
    [switch]$TunedOnly,
    [switch]$SkipRun
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

if ($Mode -eq "quick") {
    $protocol = "quick"
    if (-not $Results) { $Results = "results_local/reproduce" }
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
if ($HostLabel) { $common += "host_label=$HostLabel" }
# Untuned models are plotted (dashed) unless -TunedOnly; quick mode always keeps them.
$filter = @()
if (-not $TunedOnly -or $Mode -eq "quick") { $filter += "--include-default" }
# Models that need 2 parallel jobs on Covertype (memory at the full pool).
$memoryHeavy = @("rff_svm", "nystroem_svm", "mlp")

function Get-ModelArgs([string]$ds, [string]$model) {
    if (Test-Path "configs/experiment/${ds}_${model}.yaml") { return @("experiment=${ds}_${model}") }
    return @("model=$model", "dataset=$ds")
}

function Get-WorkerArgs([string]$ds, [string]$model) {
    if ($Workers -gt 0) { return @("n_workers=$Workers") }
    if ($Mode -ne "full") { return @() }
    if ($ds -eq "covtype" -and $memoryHeavy -contains $model) { return @("n_workers=2") }
    return @("n_workers=4")
}

$start = Get-Date
foreach ($ds in $Datasets) {
    Invoke-Step "Prepare data: $ds" @("-m", "svmscale.data.prepare", "--dataset", $ds, "--verify")
}

if (-not $SkipRun) {
    foreach ($ds in $Datasets) {
        foreach ($model in $Models) {
            Invoke-Step "Run $protocol on ${ds}: $model" (
                @("-m", "svmscale.run") + (Get-ModelArgs $ds $model) + (Get-WorkerArgs $ds $model) + $common
            )
        }
    }
}

foreach ($ds in $Datasets) {
    $base = @("--root", $Results, "--protocol", $protocol, "--dataset", $ds) + $filter
    Invoke-Step "Figures: $ds" (@("-m", "svmscale.analysis.plots") + $base)
    Invoke-Step "Statistical tests vs ${Reference}: $ds" (@("-m", "svmscale.analysis.stats", "--reference", $Reference) + $base)
    if ($Models -contains "rff_svm" -and $Reference -ne "rff_svm") {
        $rffBase = @("--root", $Results, "--protocol", $protocol, "--dataset", $ds, "--include-default")
        Invoke-Step "Statistical tests vs rff_svm: $ds" (@("-m", "svmscale.analysis.stats", "--reference", "rff_svm") + $rffBase)
    }
}

$elapsed = (Get-Date) - $start
Write-Host ""
Write-Host ("Done in {0:hh\:mm\:ss}. Figures: {1}/figures/{2}/, tables: {1}/tables/{2}/" -f $elapsed, $Results, $protocol) -ForegroundColor Green
