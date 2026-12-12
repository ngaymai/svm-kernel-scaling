<#
.SYNOPSIS
    Tái lập mọi kết quả trong báo cáo: dữ liệu -> thí nghiệm -> hình -> kiểm định.

.DESCRIPTION
    Script chỉ gọi đúng các lệnh ghi trong README (mục "Tái lập kết quả"), không có logic riêng.
    Job nào đã có kết quả thì runner tự bỏ qua, nên chạy lại script sau khi bị ngắt là an toàn.

    -Mode quick : kiểm tra pipeline trong vài phút (n nhỏ, 1 seed), ghi vào results_local/reproduce.
    -Mode full  : chạy thật theo protocol scaling, ghi vào results/. Mất nhiều giờ.

.EXAMPLE
    .\scripts\reproduce.ps1 -Mode quick
.EXAMPLE
    .\scripts\reproduce.ps1 -Mode full -Workers 4 -HostLabel may-lab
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
    $IncludeDefault = $true  # quick chạy được cả khi chưa tune
} else {
    $protocol = "scaling"
    if (-not $Results) { $Results = "results" }
}

function Invoke-Step([string]$Title, [string[]]$Arguments) {
    Write-Host ""
    Write-Host "==> $Title" -ForegroundColor Cyan
    Write-Host "    $Python $($Arguments -join ' ')"
    # Python ghi log ra stderr; PowerShell 5.1 coi đó là lỗi nếu để Stop, nên chỉ xét exit code.
    $ErrorActionPreference = "Continue"
    & $Python @Arguments 2>&1 | ForEach-Object { "$_" }
    $code = $LASTEXITCODE
    $ErrorActionPreference = "Stop"
    if ($code -ne 0) {
        throw "Bước '$Title' lỗi (exit code $code). Xem log ở trên."
    }
}

$common = @("protocol=$protocol", "paths.results=$Results")
if ($Workers -gt 0) { $common += "n_workers=$Workers" }
if ($HostLabel) { $common += "host_label=$HostLabel" }
$filter = @()
if ($IncludeDefault) { $filter += "--include-default" }

$start = Get-Date
foreach ($ds in $Datasets) {
    Invoke-Step "Chuẩn bị dữ liệu $ds" @("-m", "svmscale.data.prepare", "--dataset", $ds, "--verify")
}

if (-not $SkipRun) {
    foreach ($ds in $Datasets) {
        Invoke-Step "Thí nghiệm $protocol trên $ds" (
            @("-m", "svmscale.run", "-m", "model=$($Models -join ',')", "dataset=$ds") + $common
        )
    }
}

foreach ($ds in $Datasets) {
    $base = @("--root", $Results, "--protocol", $protocol, "--dataset", $ds) + $filter
    Invoke-Step "Biểu đồ $ds" (@("-m", "svmscale.analysis.plots") + $base)
    Invoke-Step "Kiểm định $ds" (@("-m", "svmscale.analysis.stats", "--reference", $Reference) + $base)
}

$elapsed = (Get-Date) - $start
Write-Host ""
Write-Host ("Xong sau {0:hh\:mm\:ss}. Hình: {1}/figures/{2}/, bảng: {1}/tables/{2}/" -f $elapsed, $Results, $protocol) -ForegroundColor Green
