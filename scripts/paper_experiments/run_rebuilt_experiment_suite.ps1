param(
    [string]$Python = "python",
    [string]$Workspace = "<WORKSPACE>",
    [string]$BridgeEndpoint = "http://127.0.0.1:28545/",
    [string]$ModelPath = "<WORKSPACE>\logs\ppo_paper_dev_1_best_proto.pt",
    [string]$Seeds = "0,1,2,42,43",
    [int]$SceneCount = 5,
    [int]$ValidatorCount = 31,
    [int]$MMin = 4,
    [int]$MMax = 11,
    [int]$FixedM = 7,
    [int]$FixedN = 80,
    [string]$OutputRoot = "<WORKSPACE>\paper_experiment_outputs",
    [string]$RunName = "",
    [switch]$SkipMain,
    [switch]$SkipFixedMn,
    [switch]$SkipHeuristicSelector,
    [switch]$SkipRoundRobinStatic
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($RunName)) {
    $RunName = "rebuilt_{0}" -f (Get-Date -Format "yyyyMMdd_HHmmss")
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
if (-not (Test-Path $runner)) {
    throw "Final-test runner not found: $runner"
}

function Invoke-FinalTestVariant {
    param(
        [string]$Variant,
        [int]$Seed,
        [int]$ForceM,
        [int]$ForceN,
        [string]$ChannelMode
    )

    $variantDir = Join-Path $RunDir $Variant
    New-Item -ItemType Directory -Force -Path $variantDir | Out-Null
    $tag = "{0}_seed{1}_scenes{2}" -f $Variant, $Seed, $SceneCount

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
        -OutputTag $tag `
        -ForceM $ForceM `
        -ForceN $ForceN `
        -ChannelMode $ChannelMode
}

$manifest = @()

foreach ($Seed in $SeedList) {
    if (-not $SkipMain) {
        Invoke-FinalTestVariant -Variant "main_dynamic_real_chain" -Seed $Seed -ForceM 0 -ForceN -1 -ChannelMode "policy"
        $manifest += [pscustomobject]@{ variant = "main_dynamic_real_chain"; seed = $Seed; description = "PPO outputs ch_t,m_t,n_t; real-chain feedback enabled." }
    }

    if (-not $SkipFixedMn) {
        Invoke-FinalTestVariant -Variant "ablation_fixed_mn_policy_ch" -Seed $Seed -ForceM $FixedM -ForceN $FixedN -ChannelMode "policy"
        $manifest += [pscustomobject]@{ variant = "ablation_fixed_mn_policy_ch"; seed = $Seed; description = "PPO chooses ch_t, but m,n are fixed; isolates dynamic configuration contribution." }
    }

    if (-not $SkipHeuristicSelector) {
        Invoke-FinalTestVariant -Variant "ablation_max_pressure_fixed_mn" -Seed $Seed -ForceM $FixedM -ForceN $FixedN -ChannelMode "max_pressure"
        $manifest += [pscustomobject]@{ variant = "ablation_max_pressure_fixed_mn"; seed = $Seed; description = "Heuristic max-pressure selector with fixed m,n; isolates PPO selector contribution." }
    }

    if (-not $SkipRoundRobinStatic) {
        Invoke-FinalTestVariant -Variant "ablation_round_robin_fixed_mn" -Seed $Seed -ForceM $FixedM -ForceN $FixedN -ChannelMode "round_robin"
        $manifest += [pscustomobject]@{ variant = "ablation_round_robin_fixed_mn"; seed = $Seed; description = "No PPO channel and no dynamic m,n; static scheduling baseline." }
    }
}

$manifestPath = Join-Path $RunDir "manifest.csv"
$manifest | Export-Csv -NoTypeInformation -Encoding UTF8 -Path $manifestPath

$collector = Join-Path $Workspace "scripts\paper_experiments\collect_rebuilt_results.py"
if (Test-Path $collector) {
    & $Python $collector --input_dir $RunDir --output_csv (Join-Path $RunDir "summary_metrics.csv")
}

Write-Host ("[PAPER-EXPERIMENTS] output={0}" -f $RunDir)

