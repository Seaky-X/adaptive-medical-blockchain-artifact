param(
    [string]$Python = "python",
    [string]$Workspace = "<WORKSPACE>",
    [string]$BridgeEndpoint = "http://127.0.0.1:28545/",
    [string]$SignerHookEndpoint = "http://127.0.0.1:28546/",
    [string]$ModelPathTemplate = "<WORKSPACE>\logs\ppo_paper_final_seed{seed}_best_proto.pt",
    [string]$Seeds = "0,1,42",
    [int]$SceneCount = 5,
    [int]$FinalStepsPerScene = 50,
    [int]$ValidatorCount = 31,
    [int]$MMin = 4,
    [int]$MMax = 11,
    [int]$FixedM = 7,
    [int]$FixedN = 80,
    [int]$SmallFixedM = 4,
    [int]$SmallFixedN = 40,
    [int]$LargeFixedM = 11,
    [int]$LargeFixedN = 120,
    [string]$OutputRoot = "<WORKSPACE>\paper_experiment_outputs",
    [string]$RunName = "",
    [int]$PauseSecondsBetweenRuns = 3,
    [int]$BridgeHealthTimeoutSeconds = 5,
    [int]$SignerHookHealthTimeoutSeconds = 8,
    [double]$ChainRpcTimeoutSeconds = 30.0,
    [int]$ChainRpcStrict = 0,
    [int]$TxGenRate = 120,
    [double]$DeadlineCompress = 1.0,
    [int]$OverdueGraceSec = 8,
    [int]$OverdueGraceUrg = 4,
    [int]$OverdueGraceNor = 6,
    [double]$ResourcePenaltyScale = 1.0,
    [double]$ResourceScoreWeight = 0.0,
    [switch]$SkipBridgeHealthCheck,
    [switch]$AllowChainMetricFailure,
    [switch]$IncludeSizeStress,
    [switch]$IncludeHealthchainStyle,
    [switch]$SkipProposed,
    [switch]$SkipFixedMn,
    [switch]$SkipMaxPressure,
    [switch]$SkipRoundRobin,
    [switch]$SkipFixedUrg,
    [switch]$SkipFixedNor
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($RunName)) {
    $RunName = "fisco_ablation_{0}" -f (Get-Date -Format "yyyyMMdd_HHmmss")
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

$runner = Join-Path $Workspace "scripts\fisco_local\run_final_test_contract_submit.ps1"
$healthchainRunner = Join-Path $Workspace "scripts\fisco_local\run_healthchain_style_contract_submit.ps1"
$collector = Join-Path $Workspace "scripts\paper_experiments\collect_ablation_results.py"
if (-not (Test-Path $runner)) {
    throw "Final-test runner not found: $runner"
}
if (-not (Test-Path $healthchainRunner)) {
    throw "Healthchain-style runner not found: $healthchainRunner"
}
if (-not (Test-Path $collector)) {
    throw "Collector not found: $collector"
}

function Resolve-ModelPathForSeed {
    param([int]$Seed)
    $path = $ModelPathTemplate.Replace("{seed}", [string]$Seed)
    if (-not (Test-Path $path)) {
        throw "Model checkpoint not found for seed ${Seed}: $path"
    }
    return $path
}

function Test-BridgeHealth {
    param([string]$Endpoint)
    if ($SkipBridgeHealthCheck) {
        return
    }
    try {
        $resp = Invoke-WebRequest -Uri $Endpoint -UseBasicParsing -TimeoutSec $BridgeHealthTimeoutSeconds
        $body = $resp.Content | ConvertFrom-Json
    } catch {
        throw ("Bridge health check failed before ablation run. endpoint={0} error={1}" -f $Endpoint, $_.Exception.Message)
    }
    $problems = @()
    if (-not $body.ok) {
        $problems += "ok=false"
    }
    if ([string]$body.fisco_submit_mode -ne "contract_submit" -and [string]$body.submit_mode -ne "contract_submit") {
        $problems += ("submit_mode={0}/{1}" -f $body.submit_mode, $body.fisco_submit_mode)
    }
    if ([int]$body.fisco_signer_hook_configured -ne 1 -and [int]$body.signer_hook_configured -ne 1) {
        $problems += "signer_hook_configured=0"
    }
    if ([int]$body.dynamic_bft_agent_configured -ne 1) {
        $problems += "dynamic_bft_agent_configured=0"
    }
    if ([int]$body.dynamic_bft_agent_count -lt $ValidatorCount) {
        $problems += ("dynamic_bft_agent_count={0}<validators={1}" -f $body.dynamic_bft_agent_count, $ValidatorCount)
    }
    if ([string]$body.fisco_probe_mode -ne "live") {
        $problems += ("fisco_probe_mode={0}" -f $body.fisco_probe_mode)
    }
    if ([int]$body.fisco_block_number -le 0) {
        $problems += ("fisco_block_number={0}" -f $body.fisco_block_number)
    }
    if ($problems.Count -gt 0) {
        throw ("Bridge is reachable but not ready for live contract-submit ablation: {0}" -f ($problems -join "; "))
    }
}

function Test-SignerHookHealth {
    param([string]$Endpoint)
    if ($SkipBridgeHealthCheck -or [string]::IsNullOrWhiteSpace($Endpoint)) {
        return
    }
    try {
        $resp = Invoke-WebRequest -Uri $Endpoint -UseBasicParsing -TimeoutSec $BridgeHealthTimeoutSeconds
        $body = $resp.Content | ConvertFrom-Json
    } catch {
        throw ("Signer hook GET health check failed. endpoint={0} error={1}" -f $Endpoint, $_.Exception.Message)
    }
    if (-not $body.ok) {
        throw ("Signer hook is reachable but not ok. endpoint={0}" -f $Endpoint)
    }
    if ([int]$body.static_signed_tx_configured -ne 1 -and [int]$body.signer_command_configured -ne 1) {
        throw ("Signer hook has no static signed tx or signer command configured. endpoint={0}" -f $Endpoint)
    }

    # A healthy hook should fail fast with a warning or return a direct-submit
    # response. If this POST hangs, the bridge cannot obtain a signed tx during
    # live contract-submit evaluation.
    $payload = @{
        health_check = 1
        payload_hash = "0x00"
        contract_intent = @{
            recommended_method = "health_check"
            payload_hash = "0x00"
        }
    } | ConvertTo-Json -Depth 8
    try {
        $post = Invoke-WebRequest -Uri $Endpoint -Method POST -ContentType "application/json" -Body $payload -UseBasicParsing -TimeoutSec $SignerHookHealthTimeoutSeconds
        $postBody = $post.Content | ConvertFrom-Json
    } catch {
        throw ("Signer hook POST health check failed or timed out. endpoint={0} timeout_s={1} error={2}" -f $Endpoint, $SignerHookHealthTimeoutSeconds, $_.Exception.Message)
    }
    $hasSigned = -not [string]::IsNullOrWhiteSpace([string]$postBody.signed_transaction_data)
    $hasDirectSubmit = ([int]$postBody.submit_attempted -eq 1)
    $warning = [string]$postBody.warning
    if (-not $hasSigned -and -not $hasDirectSubmit -and [string]::IsNullOrWhiteSpace($warning)) {
        throw ("Signer hook POST returned neither signed tx, direct-submit result, nor warning. endpoint={0}" -f $Endpoint)
    }
}

function Test-FinalChainMetrics {
    param(
        [string]$JsonPath,
        [string]$Variant,
        [int]$Seed
    )
    if ($AllowChainMetricFailure) {
        return
    }
    if (-not (Test-Path $JsonPath)) {
        throw "Final-test JSON missing after variant run: $JsonPath"
    }
    $payload = Get-Content -Path $JsonPath -Raw | ConvertFrom-Json
    $m = $payload.metrics
    $problems = @()
    if ([double]$m.eval_chain_rpc_error_count -gt 0) {
        $problems += ("rpc_error_count={0}" -f $m.eval_chain_rpc_error_count)
    }
    if ([double]$m.eval_chain_submit_success_rate -lt 0.999) {
        $problems += ("submit_success_rate={0}" -f $m.eval_chain_submit_success_rate)
    }
    if ([double]$m.eval_chain_observed_commit_rate -lt 0.999) {
        $problems += ("observed_commit_rate={0}" -f $m.eval_chain_observed_commit_rate)
    }
    if ([double]$m.eval_chain_dynamic_bft_agent_rate -lt 0.999) {
        $problems += ("dynamic_bft_agent_rate={0}" -f $m.eval_chain_dynamic_bft_agent_rate)
    }
    if ([double]$m.eval_chain_evidence_recorded_rate -lt 0.999) {
        $problems += ("evidence_recorded_rate={0}" -f $m.eval_chain_evidence_recorded_rate)
    }
    if ($problems.Count -gt 0) {
        throw ("Invalid live-chain result for variant={0} seed={1}: {2}. Use -AllowChainMetricFailure only for debugging, not for paper metrics. json={3}" -f $Variant, $Seed, ($problems -join "; "), $JsonPath)
    }
}

function Invoke-AblationVariant {
    param(
        [string]$Variant,
        [string]$Description,
        [int]$Seed,
        [int]$ForceM,
        [int]$ForceN,
        [string]$ChannelMode,
        [switch]$UseHealthchainRunner
    )

    $modelPath = Resolve-ModelPathForSeed -Seed $Seed
    $variantDir = Join-Path $RunDir $Variant
    New-Item -ItemType Directory -Force -Path $variantDir | Out-Null
    $tag = "{0}_seed{1}_scenes{2}_steps{3}" -f $Variant, $Seed, $SceneCount, $FinalStepsPerScene

    $mnModeLabel = if ($UseHealthchainRunner) { "healthchain_rl_style" } else { "policy" }
    Write-Host ("[ABLATION] variant={0} seed={1} force_m={2} force_n={3} mn_mode={4} channel={5}" -f $Variant, $Seed, $ForceM, $ForceN, $mnModeLabel, $ChannelMode)
    Test-BridgeHealth -Endpoint $BridgeEndpoint
    Test-SignerHookHealth -Endpoint $SignerHookEndpoint
    if ($UseHealthchainRunner) {
        powershell -NoProfile -ExecutionPolicy Bypass -File $healthchainRunner `
            -Python $Python `
            -Workspace $Workspace `
            -ModelPath $modelPath `
            -BridgeEndpoint $BridgeEndpoint `
            -OutputDir $variantDir `
            -ValidatorCount $ValidatorCount `
            -MMin $MMin `
            -MMax $MMax `
            -SceneCount $SceneCount `
            -FinalStepsPerScene $FinalStepsPerScene `
            -Seed $Seed `
            -OutputTag $tag `
            -ChainRpcTimeoutSeconds $ChainRpcTimeoutSeconds `
            -ChainRpcStrict $ChainRpcStrict `
            -TxGenRate $TxGenRate `
            -DeadlineCompress $DeadlineCompress `
            -OverdueGraceSec $OverdueGraceSec `
            -OverdueGraceUrg $OverdueGraceUrg `
            -OverdueGraceNor $OverdueGraceNor `
            -ResourcePenaltyScale $ResourcePenaltyScale `
            -ResourceScoreWeight $ResourceScoreWeight `
            -HeuristicChannelMode $ChannelMode
    } else {
        powershell -NoProfile -ExecutionPolicy Bypass -File $runner `
            -Python $Python `
            -Workspace $Workspace `
            -ModelPath $modelPath `
            -BridgeEndpoint $BridgeEndpoint `
            -Selector current `
            -OutputDir $variantDir `
            -ValidatorCount $ValidatorCount `
            -MMin $MMin `
            -MMax $MMax `
            -SceneCount $SceneCount `
            -FinalStepsPerScene $FinalStepsPerScene `
            -Seed $Seed `
            -OutputTag $tag `
            -ChainRpcTimeoutSeconds $ChainRpcTimeoutSeconds `
            -ChainRpcStrict $ChainRpcStrict `
            -TxGenRate $TxGenRate `
            -DeadlineCompress $DeadlineCompress `
            -OverdueGraceSec $OverdueGraceSec `
            -OverdueGraceUrg $OverdueGraceUrg `
            -OverdueGraceNor $OverdueGraceNor `
            -ResourcePenaltyScale $ResourcePenaltyScale `
            -ResourceScoreWeight $ResourceScoreWeight `
            -ForceM $ForceM `
            -ForceN $ForceN `
            -ChannelMode $ChannelMode
    }

    if ($LASTEXITCODE -ne 0) {
        throw "Variant failed: $Variant seed=$Seed"
    }
    if ($UseHealthchainRunner) {
        $outJson = Join-Path $variantDir ("healthchain_rl_style_{0}_final_test.json" -f $tag)
    } else {
        $outJson = Join-Path $variantDir ("fisco_contract_submit_current_{0}_final_test.json" -f $tag)
    }
    Test-FinalChainMetrics -JsonPath $outJson -Variant $Variant -Seed $Seed
    if ($PauseSecondsBetweenRuns -gt 0) {
        Start-Sleep -Seconds $PauseSecondsBetweenRuns
    }

    [pscustomobject]@{
        variant = $Variant
        seed = $Seed
        model_path = $modelPath
        force_m = $ForceM
        force_n = $ForceN
        mn_mode = $mnModeLabel
        channel_mode = $ChannelMode
        resource_penalty_scale = $ResourcePenaltyScale
        resource_score_weight = $ResourceScoreWeight
        description = $Description
    }
}

$manifest = @()
foreach ($Seed in $SeedList) {
    if (-not $SkipProposed) {
        $manifest += Invoke-AblationVariant `
            -Variant "proposed_dynamic" `
            -Description "PPO outputs ch_t, m_t, and n_t." `
            -Seed $Seed -ForceM 0 -ForceN -1 -ChannelMode "policy"
    }

    if ($IncludeHealthchainStyle) {
        $manifest += Invoke-AblationVariant `
            -Variant "healthchain_rl_style" `
            -Description "Healthchain-RL-style baseline: heuristic channel selection with demand/chain-state driven dynamic m_t,n_t; no PPO joint ch_t,m_t,n_t and no explicit three-pool starvation scheduling." `
            -Seed $Seed -ForceM 0 -ForceN -1 -ChannelMode "max_pressure" -UseHealthchainRunner
    }

    if (-not $SkipFixedMn) {
        $manifest += Invoke-AblationVariant `
            -Variant "fixed_mn_policy_channel" `
            -Description "PPO chooses ch_t, while m and n are fixed." `
            -Seed $Seed -ForceM $FixedM -ForceN $FixedN -ChannelMode "policy"
    }

    if (-not $SkipMaxPressure) {
        $manifest += Invoke-AblationVariant `
            -Variant "max_pressure_fixed_mn" `
            -Description "Heuristic max-pressure channel selection with fixed m and n." `
            -Seed $Seed -ForceM $FixedM -ForceN $FixedN -ChannelMode "max_pressure"
    }

    if ($IncludeSizeStress) {
        $manifest += Invoke-AblationVariant `
            -Variant "policy_channel_small_mn" `
            -Description "PPO chooses ch_t, while m and n are fixed to a small low-cost configuration." `
            -Seed $Seed -ForceM $SmallFixedM -ForceN $SmallFixedN -ChannelMode "policy"

        $manifest += Invoke-AblationVariant `
            -Variant "policy_channel_large_mn" `
            -Description "PPO chooses ch_t, while m and n are fixed to a large high-capacity configuration." `
            -Seed $Seed -ForceM $LargeFixedM -ForceN $LargeFixedN -ChannelMode "policy"

        $manifest += Invoke-AblationVariant `
            -Variant "max_pressure_small_mn" `
            -Description "Max-pressure channel selection with a small low-cost fixed m,n configuration." `
            -Seed $Seed -ForceM $SmallFixedM -ForceN $SmallFixedN -ChannelMode "max_pressure"

        $manifest += Invoke-AblationVariant `
            -Variant "max_pressure_large_mn" `
            -Description "Max-pressure channel selection with a large high-capacity fixed m,n configuration." `
            -Seed $Seed -ForceM $LargeFixedM -ForceN $LargeFixedN -ChannelMode "max_pressure"
    }

    if (-not $SkipRoundRobin) {
        $manifest += Invoke-AblationVariant `
            -Variant "round_robin_fixed_mn" `
            -Description "Round-robin channel selection with fixed m and n." `
            -Seed $Seed -ForceM $FixedM -ForceN $FixedN -ChannelMode "round_robin"
    }

    if (-not $SkipFixedUrg) {
        $manifest += Invoke-AblationVariant `
            -Variant "fixed_urg_fixed_mn" `
            -Description "Always select URG with fixed m and n." `
            -Seed $Seed -ForceM $FixedM -ForceN $FixedN -ChannelMode "URG"
    }

    if (-not $SkipFixedNor) {
        $manifest += Invoke-AblationVariant `
            -Variant "fixed_nor_fixed_mn" `
            -Description "Always select NOR with fixed m and n." `
            -Seed $Seed -ForceM $FixedM -ForceN $FixedN -ChannelMode "NOR"
    }
}

$manifestPath = Join-Path $RunDir "manifest.csv"
$manifest | Export-Csv -NoTypeInformation -Encoding UTF8 -Path $manifestPath

& $Python $collector --input_dir $RunDir

Write-Host ("[ABLATION] output={0}" -f $RunDir)

