param(
    [string]$Python = "python",
    [string]$Workspace = "<WORKSPACE>",
    [int]$Episodes = 500,
    [int]$StepsPerEp = 50,
    [int]$ValidatorCount = 11,
    [int]$MMin = 4,
    [int]$MMax = 11,
    [int]$Seed = 42,
    [string]$OutputTag = ""
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($OutputTag)) {
    $OutputTag = "seed{0}" -f $Seed
}
$safeTag = $OutputTag -replace '[^A-Za-z0-9_.-]', '_'

$train = Join-Path $Workspace "rl\train_rl_ppo_single_global.py"
$setDir = Join-Path $Workspace "rl\data\set-a"
$outcomes = Join-Path $Workspace "rl\data\Outcomes-a.txt"
$finalSetDir = Join-Path $Workspace "rl\data\set-b"
$finalOutcomes = Join-Path $Workspace "rl\data\Outcomes-b.txt"
$logDir = Join-Path $Workspace "logs"
$modelPath = Join-Path $logDir ("ppo_paper_final_{0}.pt" -f $safeTag)
$metricsCsv = Join-Path $logDir ("train_metrics_paper_final_{0}.csv" -f $safeTag)
$episodeMetricsCsv = Join-Path $logDir ("train_episode_metrics_paper_final_{0}.csv" -f $safeTag)
$finalTestOutput = Join-Path $logDir ("ppo_paper_final_{0}_final_test.json" -f $safeTag)

if (-not (Test-Path $Python)) {
    throw "Python not found: $Python"
}
if (-not (Test-Path $train)) {
    throw "Training script not found: $train"
}
if (-not (Test-Path $setDir)) {
    throw "set-a not found: $setDir"
}
if (-not (Test-Path $outcomes)) {
    throw "Outcomes-a not found: $outcomes"
}
if (-not (Test-Path $finalSetDir)) {
    throw "set-b not found: $finalSetDir"
}
if (-not (Test-Path $finalOutcomes)) {
    throw "Outcomes-b not found: $finalOutcomes"
}
if (-not (Test-Path $logDir)) {
    New-Item -ItemType Directory -Path $logDir | Out-Null
}

Write-Host "[PAPER-TRAIN] workspace=$Workspace"
Write-Host "[PAPER-TRAIN] seed=$Seed tag=$safeTag episodes=$Episodes steps_per_ep=$StepsPerEp"
Write-Host "[PAPER-TRAIN] model -> $modelPath"
Write-Host "[PAPER-TRAIN] metrics -> $metricsCsv"
Write-Host "[PAPER-TRAIN] episode metrics -> $episodeMetricsCsv"

& $Python $train `
    --data_mode physionet `
    --set_dir $setDir `
    --outcomes $outcomes `
    --model_path $modelPath `
    --metrics_csv $metricsCsv `
    --episode_metrics_csv $episodeMetricsCsv `
    --episodes $Episodes `
    --steps_per_ep $StepsPerEp `
    --eval_every_ep 20 `
    --prototype_eval_every_ep 20 `
    --prototype_eval_scene_count 5 `
    --prototype_eval_rounds 40 `
    --prototype_finetune 1 `
    --execution_validator_count $ValidatorCount `
    --m_min $MMin `
    --m_max $MMax `
    --seed $Seed `
    --final_test_enable 1 `
    --final_test_set_dir $finalSetDir `
    --final_test_outcomes $finalOutcomes `
    --final_test_model_selector best_proto `
    --final_test_disable_online_guidance 1 `
    --final_test_output $finalTestOutput

if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "[PAPER-TRAIN] final test -> $finalTestOutput"
Write-Host "[PAPER-TRAIN] best-proto checkpoint should be -> $($modelPath -replace '\.pt$', '_best_proto.pt')"

