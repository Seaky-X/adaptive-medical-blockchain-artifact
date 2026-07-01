param(
    [string]$Python = "python",
    [string]$Workspace = "<WORKSPACE>",
    [string]$BridgeEndpoint = "http://127.0.0.1:28545/",
    [string]$SignerHookEndpoint = "http://127.0.0.1:28546/",
    [string]$Seeds = "0",
    [int]$SceneCount = 5,
    [int]$FinalStepsPerScene = 30,
    [int]$ValidatorCount = 31,
    [int]$PauseSecondsBetweenRuns = 10,
    [double]$ChainRpcTimeoutSeconds = 150.0,
    [int]$SignerHookHealthTimeoutSeconds = 10,
    [double]$ResourcePenaltyScale = 2.0,
    [double]$ResourceScoreWeight = 0.50,
    [switch]$SkipPressureStress,
    [switch]$SkipBoundaryStress
)

$ErrorActionPreference = "Stop"

$suite = Join-Path $Workspace "scripts\paper_experiments\run_fisco_ablation_suite.ps1"
if (-not (Test-Path $suite)) {
    throw "Ablation suite not found: $suite"
}

$stamp = Get-Date -Format "yyyyMMdd_HHmmss"

if (-not $SkipPressureStress) {
    $pressureRun = "fisco_efficiency_pressure_tx180_deadline070_${stamp}"
    Write-Host "[EFFICIENCY] running pressure amplification experiment -> $pressureRun"
    powershell -NoProfile -ExecutionPolicy Bypass -File $suite `
        -Python $Python `
        -Workspace $Workspace `
        -BridgeEndpoint $BridgeEndpoint `
        -SignerHookEndpoint $SignerHookEndpoint `
        -RunName $pressureRun `
        -Seeds $Seeds `
        -SceneCount $SceneCount `
        -FinalStepsPerScene $FinalStepsPerScene `
        -ValidatorCount $ValidatorCount `
        -TxGenRate 180 `
        -DeadlineCompress 0.70 `
        -ResourcePenaltyScale $ResourcePenaltyScale `
        -ResourceScoreWeight $ResourceScoreWeight `
        -ChainRpcTimeoutSeconds $ChainRpcTimeoutSeconds `
        -SignerHookHealthTimeoutSeconds $SignerHookHealthTimeoutSeconds `
        -PauseSecondsBetweenRuns $PauseSecondsBetweenRuns `
        -SkipRoundRobin `
        -SkipFixedUrg `
        -SkipFixedNor
}

if (-not $SkipBoundaryStress) {
    $boundaryRun = "fisco_efficiency_boundary_mn_${stamp}"
    Write-Host "[EFFICIENCY] running fixed-configuration boundary experiment -> $boundaryRun"
    powershell -NoProfile -ExecutionPolicy Bypass -File $suite `
        -Python $Python `
        -Workspace $Workspace `
        -BridgeEndpoint $BridgeEndpoint `
        -SignerHookEndpoint $SignerHookEndpoint `
        -RunName $boundaryRun `
        -Seeds $Seeds `
        -SceneCount $SceneCount `
        -FinalStepsPerScene $FinalStepsPerScene `
        -ValidatorCount $ValidatorCount `
        -TxGenRate 150 `
        -DeadlineCompress 0.85 `
        -ResourcePenaltyScale $ResourcePenaltyScale `
        -ResourceScoreWeight $ResourceScoreWeight `
        -IncludeSizeStress `
        -ChainRpcTimeoutSeconds $ChainRpcTimeoutSeconds `
        -SignerHookHealthTimeoutSeconds $SignerHookHealthTimeoutSeconds `
        -PauseSecondsBetweenRuns $PauseSecondsBetweenRuns `
        -SkipRoundRobin `
        -SkipFixedUrg `
        -SkipFixedNor
}

Write-Host "[EFFICIENCY] done"

