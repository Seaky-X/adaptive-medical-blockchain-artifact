param(
    [string]$Python = "python",
    [string]$Workspace = "<WORKSPACE>",
    [string]$ModelPath = "<WORKSPACE>\logs\ppo_paper_final_seed0_best_proto.pt",
    [string]$BridgeEndpoint = "http://127.0.0.1:28545/",
    [string]$OutputDir = "",
    [int]$ValidatorCount = 31,
    [int]$MMin = 4,
    [int]$MMax = 11,
    [int]$SceneCount = 5,
    [int]$FinalStepsPerScene = 50,
    [int]$Seed = 0,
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
    [ValidateSet("max_pressure", "target", "max_queue", "max_overdue")]
    [string]$HeuristicChannelMode = "max_pressure"
)

$ErrorActionPreference = "Stop"

$evalScript = Join-Path $Workspace "rl\eval_healthchain_rl_style.py"
if (-not (Test-Path $evalScript)) {
    throw "Healthchain-style evaluator not found: $evalScript"
}
if ([string]::IsNullOrWhiteSpace($OutputTag)) {
    $OutputTag = "healthchain_rl_style_seed{0}_scenes{1}_steps{2}" -f $Seed, $SceneCount, $FinalStepsPerScene
}
$setDir = Join-Path $Workspace "rl\data\set-a"
$outcomes = Join-Path $Workspace "rl\data\Outcomes-a.txt"
$finalSetDir = Join-Path $Workspace "rl\data\set-b"
$finalOutcomes = Join-Path $Workspace "rl\data\Outcomes-b.txt"
$logDir = Join-Path $Workspace "logs"
if (-not [string]::IsNullOrWhiteSpace($OutputDir)) {
    $logDir = $OutputDir
}
if (-not (Test-Path $logDir)) {
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
}
$safeTag = $OutputTag -replace '[^A-Za-z0-9_.-]', '_'
$outJson = Join-Path $logDir ("healthchain_rl_style_{0}_final_test.json" -f $safeTag)
$metricsCsv = Join-Path $logDir ("healthchain_rl_style_metrics_{0}.csv" -f $safeTag)
$episodeMetricsCsv = Join-Path $logDir ("healthchain_rl_style_episode_metrics_{0}.csv" -f $safeTag)

Write-Host ("[HEALTHCHAIN-RL-STYLE] heuristic_channel={0} dynamic_mn=healthchain_rl_style seed={1}" -f $HeuristicChannelMode, $Seed)

& $Python $evalScript `
    --data_mode physionet `
    --set_dir $finalSetDir `
    --outcomes $finalOutcomes `
    --checkpoint_path $ModelPath `
    --output $outJson `
    --metrics_csv $metricsCsv `
    --episode_metrics_csv $episodeMetricsCsv `
    --scene_count $SceneCount `
    --steps_per_scene $FinalStepsPerScene `
    --seed $Seed `
    --validator_count $ValidatorCount `
    --m_min $MMin `
    --m_max $MMax `
    --tx_gen_rate $TxGenRate `
    --deadline_compress $DeadlineCompress `
    --overdue_grace_sec $OverdueGraceSec `
    --overdue_grace_urg $OverdueGraceUrg `
    --overdue_grace_nor $OverdueGraceNor `
    --resource_penalty_scale $ResourcePenaltyScale `
    --resource_score_weight $ResourceScoreWeight `
    --channel_mode $HeuristicChannelMode `
    --chain_backend fisco_bcos `
    --chain_rpc_endpoint $BridgeEndpoint `
    --chain_rpc_timeout_s $ChainRpcTimeoutSeconds `
    --chain_rpc_strict $ChainRpcStrict `
    --chain_id pbft_vrf_testnet `
    --chain_execution_mode train `
    --chain_reset_policy session

if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

if (-not (Test-Path $outJson)) {
    throw "Healthchain-style final-test output was not created: $outJson"
}

$json = Get-Content $outJson -Raw | ConvertFrom-Json
$m = $json.metrics
Write-Host ("output={0}" -f $outJson)
Write-Host (
    "healthchain_rl_style tag={0} seed={1} validators={2} m_range={3}..{4} heuristic_ch={5} score={6:N3} match={7:N3} macro={8:N3} m_mean={9:N2} n_mean={10:N2} used={11:N2} util={12:N3} res_eff={13:N4} cost_tx={14:N4} submit_success={15:N3} observed_commit={16:N3} evidence={17:N3} agent_rate={18:N3} candidate_nodes={19:N0} last_fisco_block={20}" -f `
    $safeTag,
    $Seed,
    $ValidatorCount,
    $MMin,
    $MMax,
    $HeuristicChannelMode,
    [double]$m.eval_score,
    [double]$m.eval_match_rate,
    [double]$m.eval_macro_match_rate,
    [double]$m.eval_m_mean,
    [double]$m.eval_n_mean,
    [double]$m.eval_used_mean,
    [double]$m.eval_block_utilization,
    [double]$m.eval_resource_efficiency,
    [double]$m.eval_cost_per_tx,
    [double]$m.eval_chain_submit_success_rate,
    [double]$m.eval_chain_observed_commit_rate,
    [double]$m.eval_chain_evidence_recorded_rate,
    [double]$m.eval_chain_dynamic_bft_agent_rate,
    [double]$m.eval_chain_candidate_node_count_max,
    [int]$m.eval_chain_last_fisco_block
)

exit $LASTEXITCODE

