param(
    [string]$Python = "python",
    [string]$Workspace = "<WORKSPACE>",
    [string]$ModelPath = "<WORKSPACE>\logs\ppo_paper_final_seed0_best_proto.pt",
    [string]$Selector = "current",
    [string]$OutputDir = "",
    [int]$ValidatorCount = 31,
    [int]$MMin = 4,
    [int]$MMax = 11,
    [int]$SceneCount = 5,
    [int]$FinalStepsPerScene = 50,
    [int]$Seed = 0,
    [string]$OutputTag = "",
    [int]$TxGenRate = 120,
    [double]$DeadlineCompress = 1.0,
    [double]$LocalLatencyJitterMs = 15.0,
    [double]$LocalNodeFailureProb = 0.0,
    [double]$ResourcePenaltyScale = 1.0,
    [double]$ResourceScoreWeight = 0.0,
    [int]$ForceM = 0,
    [int]$ForceN = -1,
    [ValidateSet("", "policy", "round_robin", "SEC", "URG", "NOR", "target", "max_pressure", "max_queue", "max_overdue")]
    [string]$ChannelMode = "policy"
)

$ErrorActionPreference = "Stop"

$train = Join-Path $Workspace "rl\train_rl_ppo_single_global.py"
$setDir = Join-Path $Workspace "rl\data\set-a"
$outcomes = Join-Path $Workspace "rl\data\Outcomes-a.txt"
$finalSetDir = Join-Path $Workspace "rl\data\set-b"
$finalOutcomes = Join-Path $Workspace "rl\data\Outcomes-b.txt"
$logDir = Join-Path $Workspace "paper_experiment_outputs\no_real_feedback_local"
if (-not [string]::IsNullOrWhiteSpace($OutputDir)) {
    $logDir = $OutputDir
}
if ([string]::IsNullOrWhiteSpace($OutputTag)) {
    $OutputTag = "local_seed{0}_scenes{1}_steps{2}" -f $Seed, $SceneCount, $FinalStepsPerScene
}
$safeTag = $OutputTag -replace '[^A-Za-z0-9_.-]', '_'
$runName = "{0}_{1}" -f $Selector, $safeTag
$outJson = Join-Path $logDir ("local_backend_{0}_final_test.json" -f $runName)
$metricsCsv = Join-Path $logDir ("local_backend_metrics_{0}.csv" -f $runName)
$episodeMetricsCsv = Join-Path $logDir ("local_backend_episode_metrics_{0}.csv" -f $runName)

if (-not (Test-Path $Python)) {
    throw "Python not found: $Python"
}
if (-not (Test-Path $train)) {
    throw "Training script not found: $train"
}
if (-not (Test-Path $ModelPath)) {
    throw "Model checkpoint not found: $ModelPath"
}
if (-not (Test-Path $logDir)) {
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
}

& $Python $train `
    --data_mode physionet `
    --set_dir $setDir `
    --outcomes $outcomes `
    --model_path $ModelPath `
    --save_final_model 0 `
    --metrics_csv $metricsCsv `
    --episode_metrics_csv $episodeMetricsCsv `
    --episodes 1 `
    --steps_per_ep $FinalStepsPerScene `
    --update_every_ep 999 `
    --tx_gen_rate $TxGenRate `
    --deadline_compress $DeadlineCompress `
    --eval_every_ep 0 `
    --prototype_eval_every_ep 0 `
    --prototype_finetune 0 `
    --prototype_chain_backend local_multinode `
    --prototype_local_latency_jitter_ms $LocalLatencyJitterMs `
    --prototype_local_node_failure_prob $LocalNodeFailureProb `
    --execution_validator_count $ValidatorCount `
    --m_min $MMin `
    --m_max $MMax `
    --final_test_enable 1 `
    --final_test_set_dir $finalSetDir `
    --final_test_outcomes $finalOutcomes `
    --final_test_model_selector $Selector `
    --final_test_disable_online_guidance 1 `
    --final_test_output $outJson `
    --final_test_scene_count $SceneCount `
    --final_test_chain_backend local_multinode `
    --final_test_chain_id pbft_vrf_local `
    --final_test_chain_execution_mode train `
    --final_test_chain_reset_policy session `
    --final_test_force_m $ForceM `
    --final_test_force_n $ForceN `
    --final_test_resource_penalty_scale $ResourcePenaltyScale `
    --final_test_resource_score_weight $ResourceScoreWeight `
    --final_test_channel_mode $ChannelMode `
    --seed $Seed

if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

if (-not (Test-Path $outJson)) {
    throw "Final-test output was not created: $outJson"
}

$json = Get-Content $outJson -Raw | ConvertFrom-Json
$m = $json.metrics
Write-Host ("output={0}" -f $outJson)
Write-Host (
    "local_backend selector={0} tag={1} seed={2} validators={3} m_range={4}..{5} force_m={6} force_n={7} ch_mode={8} reward={9:N3} match={10:N3} macro={11:N3} m_mean={12:N2} n_mean={13:N2} used={14:N2} phi={15:N4}" -f `
    $Selector,
    $safeTag,
    $Seed,
    $ValidatorCount,
    $MMin,
    $MMax,
    $ForceM,
    $ForceN,
    $ChannelMode,
    [double]$m.eval_reward_mean,
    [double]$m.eval_match_rate,
    [double]$m.eval_macro_match_rate,
    [double]$m.eval_m_mean,
    [double]$m.eval_n_mean,
    [double]$m.eval_used_mean,
    [double]$m.eval_chain_real_phi_mean
)

