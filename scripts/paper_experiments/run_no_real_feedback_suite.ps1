param(
    [string]$Python = "python",
    [string]$Workspace = "<WORKSPACE>",
    [string]$ModelPathTemplate = "<WORKSPACE>\logs\ppo_paper_final_seed{seed}_best_proto.pt",
    [string]$Seeds = "0,1,42",
    [int]$SceneCount = 5,
    [int]$FinalStepsPerScene = 50,
    [int]$ValidatorCount = 31,
    [string]$OutputRoot = "<WORKSPACE>\paper_experiment_outputs",
    [string]$RunName = "",
    [int]$PauseSecondsBetweenRuns = 2,
    [int]$TxGenRate = 120,
    [double]$DeadlineCompress = 1.0,
    [double]$LocalLatencyJitterMs = 15.0,
    [double]$LocalNodeFailureProb = 0.0,
    [double]$ResourcePenaltyScale = 1.0,
    [double]$ResourceScoreWeight = 0.0
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($RunName)) {
    $RunName = "ablation_no_real_feedback_{0}" -f (Get-Date -Format "yyyyMMdd_HHmmss")
}

$RunDir = Join-Path $OutputRoot $RunName
New-Item -ItemType Directory -Force -Path $RunDir | Out-Null

$runner = Join-Path $Workspace "scripts\fisco_local\run_final_test_local_backend.ps1"
$collector = Join-Path $Workspace "scripts\paper_experiments\collect_ablation_results.py"
if (-not (Test-Path $runner)) {
    throw "Local backend final-test runner not found: $runner"
}
if (-not (Test-Path $collector)) {
    throw "Collector not found: $collector"
}

$SeedList = @()
foreach ($part in ([regex]::Split([string]$Seeds, '[,\s]+'))) {
    if (-not [string]::IsNullOrWhiteSpace($part)) {
        $SeedList += [int]$part
    }
}
if ($SeedList.Count -le 0) {
    throw "No valid seeds parsed from -Seeds '$Seeds'"
}

foreach ($Seed in $SeedList) {
    $modelPath = $ModelPathTemplate.Replace("{seed}", [string]$Seed)
    if (-not (Test-Path $modelPath)) {
        throw "Model checkpoint not found for seed ${Seed}: $modelPath"
    }
    $variantDir = Join-Path $RunDir "no_real_feedback_local"
    New-Item -ItemType Directory -Force -Path $variantDir | Out-Null
    $tag = "no_real_feedback_seed{0}_scenes{1}_steps{2}" -f $Seed, $SceneCount, $FinalStepsPerScene
    Write-Host ("[NO-REAL-FEEDBACK] seed={0} output={1}" -f $Seed, $variantDir)
    powershell -NoProfile -ExecutionPolicy Bypass -File $runner `
        -Python $Python `
        -Workspace $Workspace `
        -ModelPath $modelPath `
        -Selector current `
        -OutputDir $variantDir `
        -ValidatorCount $ValidatorCount `
        -SceneCount $SceneCount `
        -FinalStepsPerScene $FinalStepsPerScene `
        -Seed $Seed `
        -OutputTag $tag `
        -TxGenRate $TxGenRate `
        -DeadlineCompress $DeadlineCompress `
        -LocalLatencyJitterMs $LocalLatencyJitterMs `
        -LocalNodeFailureProb $LocalNodeFailureProb `
        -ResourcePenaltyScale $ResourcePenaltyScale `
        -ResourceScoreWeight $ResourceScoreWeight
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
    if ($PauseSecondsBetweenRuns -gt 0) {
        Start-Sleep -Seconds $PauseSecondsBetweenRuns
    }
}

$bySeed = Join-Path $RunDir "ablation_by_seed.csv"
$summary = Join-Path $RunDir "ablation_summary.csv"
& $Python $collector --input_dir $RunDir --by_seed_csv $bySeed --summary_csv $summary
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host ("[NO-REAL-FEEDBACK] output={0}" -f $RunDir)

