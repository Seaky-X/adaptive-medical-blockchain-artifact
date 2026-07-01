param(
    [string]$Python = "python",
    [string]$Workspace = "<WORKSPACE>",
    [string]$ModelPath = "<WORKSPACE>\logs\ppo_paper_dev_1.pt",
    [string]$BridgeEndpoint = "http://127.0.0.1:28545/",
    [string]$Selector = "best_proto",
    [string]$OutputDir = "",
    [int]$ValidatorCount = 11,
    [int]$MMin = 4,
    [int]$MMax = 11,
    [int]$SceneCount = 1,
    [int]$FinalStepsPerScene = 10,
    [int]$Seed = 42,
    [string]$OutputTag = "",
    [double]$ChainRpcTimeoutSeconds = 30.0,
    [int]$ChainRpcStrict = 0,
    [int]$TxGenRate = 120,
    [double]$DeadlineCompress = 1.0,
    [int]$OverdueGraceSec = 8,
    [int]$OverdueGraceUrg = 4,
    [int]$OverdueGraceNor = 6,
    [double]$ResourcePenaltyScale = 1.0,
    [double]$ResourceScoreWeight = 0.0,
    [int]$ForceM = 0,
    [int]$ForceN = -1,
    [ValidateSet("", "policy", "round_robin", "SEC", "URG", "NOR", "target", "max_pressure", "max_queue", "max_overdue")]
    [string]$ChannelMode = "policy"
)

$train = Join-Path $Workspace "rl\train_rl_ppo_single_global.py"
$setDir = Join-Path $Workspace "rl\data\set-a"
$outcomes = Join-Path $Workspace "rl\data\Outcomes-a.txt"
$finalSetDir = Join-Path $Workspace "rl\data\set-b"
$finalOutcomes = Join-Path $Workspace "rl\data\Outcomes-b.txt"
$logDir = Join-Path $Workspace "logs"
if (-not [string]::IsNullOrWhiteSpace($OutputDir)) {
    $logDir = $OutputDir
}
if ([string]::IsNullOrWhiteSpace($OutputTag)) {
    $OutputTag = "seed{0}_scenes{1}" -f $Seed, $SceneCount
}
$safeTag = $OutputTag -replace '[^A-Za-z0-9_.-]', '_'
$effectiveSelector = $Selector
$modelLeaf = Split-Path -Leaf $ModelPath
if ($Selector -eq "best_proto" -and ($modelLeaf -match "_best_proto(\.|_)|_best_")) {
    # The supplied checkpoint is already a selected/best checkpoint. In this case the
    # training script must evaluate the currently loaded model rather than searching
    # for a nested <model>_best_proto.pt that does not exist.
    $effectiveSelector = "current"
}
$runName = "{0}_{1}" -f $effectiveSelector, $safeTag
$outJson = Join-Path $logDir ("fisco_contract_submit_{0}_final_test.json" -f $runName)
$metricsCsv = Join-Path $logDir ("fisco_contract_submit_metrics_{0}.csv" -f $runName)
$episodeMetricsCsv = Join-Path $logDir ("fisco_contract_submit_episode_metrics_{0}.csv" -f $runName)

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
    New-Item -ItemType Directory -Path $logDir | Out-Null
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
    --overdue_grace_sec $OverdueGraceSec `
    --overdue_grace_urg $OverdueGraceUrg `
    --overdue_grace_nor $OverdueGraceNor `
    --eval_every_ep 0 `
    --prototype_eval_every_ep 0 `
    --prototype_finetune 0 `
    --execution_validator_count $ValidatorCount `
    --m_min $MMin `
    --m_max $MMax `
    --final_test_enable 1 `
    --final_test_set_dir $finalSetDir `
    --final_test_outcomes $finalOutcomes `
    --final_test_model_selector $effectiveSelector `
    --final_test_disable_online_guidance 1 `
    --final_test_output $outJson `
    --final_test_scene_count $SceneCount `
    --final_test_chain_backend fisco_bcos `
    --final_test_chain_rpc_endpoint $BridgeEndpoint `
    --final_test_chain_rpc_timeout_s $ChainRpcTimeoutSeconds `
    --final_test_chain_rpc_strict $ChainRpcStrict `
    --final_test_chain_id pbft_vrf_testnet `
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
    Write-Error ("Final-test output was not created: {0}. Check above for '[WARN] final test skipped' or checkpoint selector mismatch. model={1} selector={2} effective_selector={3}" -f $outJson, $ModelPath, $Selector, $effectiveSelector)
    exit 2
}

$json = Get-Content $outJson -Raw | ConvertFrom-Json
$m = $json.metrics
Write-Host ("output={0}" -f $outJson)
Write-Host (
    "contract_submit selector={0} tag={1} seed={2} validators={3} m_range={4}..{5} force_m={6} force_n={7} ch_mode={8} score={9:N3} match={10:N3} macro={11:N3} m_mean={12:N2} n_mean={13:N2} used={14:N2} util={15:N3} res_eff={16:N4} cost_tx={17:N4} submit_attempt={18:N3} submit_success={19:N3} observed_commit={20:N3} evidence={21:N3} agent_rate={22:N3} candidate_nodes={23:N0} last_fisco_block={24}" -f `
    $effectiveSelector,
    $safeTag,
    $Seed,
    $ValidatorCount,
    $MMin,
    $MMax,
    $ForceM,
    $ForceN,
    $ChannelMode,
    [double]$m.eval_score,
    [double]$m.eval_match_rate,
    [double]$m.eval_macro_match_rate,
    [double]$m.eval_m_mean,
    [double]$m.eval_n_mean,
    [double]$m.eval_used_mean,
    [double]$m.eval_selected_n_utilization_mean,
    [double]$m.eval_resource_efficiency,
    [double]$m.eval_cost_per_tx,
    [double]$m.eval_chain_submit_attempt_rate,
    [double]$m.eval_chain_submit_success_rate,
    [double]$m.eval_chain_observed_commit_rate,
    [double]$m.eval_chain_evidence_recorded_rate,
    [double]$m.eval_chain_dynamic_bft_agent_rate,
    [double]$m.eval_chain_candidate_node_count_max,
    [int]$m.eval_chain_last_fisco_block
)

