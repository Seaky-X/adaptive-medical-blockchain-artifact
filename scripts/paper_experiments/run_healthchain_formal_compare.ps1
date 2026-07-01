param(
    [string]$Python = "python",
    [string]$Workspace = "<WORKSPACE>",
    [string]$BridgeEndpoint = "http://127.0.0.1:28545/",
    [string]$SignerHookEndpoint = "http://127.0.0.1:28546/",
    [string]$Seeds = "0,1,42",
    [int]$SceneCount = 5,
    [int]$FinalStepsPerScene = 50,
    [int]$ValidatorCount = 31,
    [double]$ChainRpcTimeoutSeconds = 90.0,
    [int]$SignerHookHealthTimeoutSeconds = 10,
    [int]$PauseSecondsBetweenRuns = 5,
    [string]$RunName = ""
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($RunName)) {
    $RunName = "healthchain_formal_compare_{0}" -f (Get-Date -Format "yyyyMMdd_HHmmss")
}

$suite = Join-Path $Workspace "scripts\paper_experiments\run_fisco_ablation_suite.ps1"
if (-not (Test-Path $suite)) {
    throw "Ablation suite not found: $suite"
}

Write-Host "[HEALTHCHAIN-COMPARE] running proposed_dynamic vs Healthchain-RL-style"
Write-Host ("[HEALTHCHAIN-COMPARE] seeds={0} scenes={1} steps={2} validators={3}" -f $Seeds, $SceneCount, $FinalStepsPerScene, $ValidatorCount)

powershell -NoProfile -ExecutionPolicy Bypass -File $suite `
    -Python $Python `
    -Workspace $Workspace `
    -BridgeEndpoint $BridgeEndpoint `
    -SignerHookEndpoint $SignerHookEndpoint `
    -RunName $RunName `
    -Seeds $Seeds `
    -SceneCount $SceneCount `
    -FinalStepsPerScene $FinalStepsPerScene `
    -ValidatorCount $ValidatorCount `
    -ChainRpcTimeoutSeconds $ChainRpcTimeoutSeconds `
    -SignerHookHealthTimeoutSeconds $SignerHookHealthTimeoutSeconds `
    -PauseSecondsBetweenRuns $PauseSecondsBetweenRuns `
    -IncludeHealthchainStyle `
    -SkipFixedMn `
    -SkipMaxPressure `
    -SkipRoundRobin `
    -SkipFixedUrg `
    -SkipFixedNor

exit $LASTEXITCODE

