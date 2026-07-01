param(
    [string]$Python = "python",
    [string]$Workspace = "<WORKSPACE>",
    [string]$BridgeEndpoint = "http://127.0.0.1:28545/",
    [string]$ModelPath = "<WORKSPACE>\logs\ppo_paper_dev_1_best_proto.pt",
    [string]$Seeds = "42",
    [int]$SceneCount = 5,
    [int]$ValidatorCount = 31,
    [int]$MMin = 4,
    [int]$MMax = 11,
    [string]$OutputRoot = "<WORKSPACE>\paper_experiment_outputs",
    [string]$RunName = "",
    [double[]]$FailureProbs = @(0.0, 0.05, 0.10, 0.20),
    [double[]]$InvalidProbs = @(0.0, 0.05, 0.10, 0.20),
    [double[]]$JitterMsList = @(5.0, 15.0, 40.0)
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($RunName)) {
    $RunName = "robustness_{0}" -f (Get-Date -Format "yyyyMMdd_HHmmss")
}
$RunDir = Join-Path $OutputRoot $RunName
New-Item -ItemType Directory -Force -Path $RunDir | Out-Null

$SeedList = @()
foreach ($part in ([regex]::Split([string]$Seeds, '[,\s]+'))) {
    if (-not [string]::IsNullOrWhiteSpace($part)) {
        $SeedList += [int]$part
    }
}
if ($SeedList.Count -le 0) {
    throw "No valid seeds parsed from -Seeds '$Seeds'"
}

$startAgents = Join-Path $Workspace "scripts\fisco_local\start_dynamic_bft_agents_local.ps1"
$stopAgents = Join-Path $Workspace "scripts\fisco_local\stop_dynamic_bft_agents_local.ps1"
$runner = Join-Path $Workspace "scripts\fisco_local\run_final_test_contract_submit.ps1"

function Run-Case {
    param(
        [string]$Variant,
        [double]$FailureProb,
        [double]$InvalidProb,
        [double]$JitterMs
    )
    powershell -NoProfile -ExecutionPolicy Bypass -File $stopAgents | Out-Null
    powershell -NoProfile -ExecutionPolicy Bypass -File $startAgents `
        -Count $ValidatorCount `
        -StartPort 28600 `
        -BaseDelayMs 4 `
        -JitterMs $JitterMs `
        -InvalidProb $InvalidProb `
        -FailureProb $FailureProb `
        -OutputFile (Join-Path $RunDir "agent_endpoints.txt") | Out-Host

    $variantDir = Join-Path $RunDir $Variant
    New-Item -ItemType Directory -Force -Path $variantDir | Out-Null
    foreach ($Seed in $SeedList) {
        powershell -NoProfile -ExecutionPolicy Bypass -File $runner `
            -Python $Python `
            -Workspace $Workspace `
            -ModelPath $ModelPath `
            -BridgeEndpoint $BridgeEndpoint `
            -Selector best_proto `
            -OutputDir $variantDir `
            -ValidatorCount $ValidatorCount `
            -MMin $MMin `
            -MMax $MMax `
            -SceneCount $SceneCount `
            -Seed $Seed `
            -OutputTag ("{0}_seed{1}" -f $Variant, $Seed) `
            -ChannelMode "policy"
    }
}

foreach ($FailureProb in $FailureProbs) {
    $variant = "robust_failure_{0}" -f (($FailureProb.ToString("0.00")) -replace "\.", "p")
    Run-Case -Variant $variant -FailureProb $FailureProb -InvalidProb 0.0 -JitterMs 15.0
}

foreach ($InvalidProb in $InvalidProbs) {
    $variant = "robust_invalid_{0}" -f (($InvalidProb.ToString("0.00")) -replace "\.", "p")
    Run-Case -Variant $variant -FailureProb 0.0 -InvalidProb $InvalidProb -JitterMs 15.0
}

foreach ($JitterMs in $JitterMsList) {
    $variant = "robust_jitter_{0}ms" -f ([int]$JitterMs)
    Run-Case -Variant $variant -FailureProb 0.0 -InvalidProb 0.0 -JitterMs $JitterMs
}

$collector = Join-Path $Workspace "scripts\paper_experiments\collect_rebuilt_results.py"
& $Python $collector --input_dir $RunDir --output_csv (Join-Path $RunDir "summary_metrics.csv")
Write-Host ("[ROBUSTNESS] output={0}" -f $RunDir)

