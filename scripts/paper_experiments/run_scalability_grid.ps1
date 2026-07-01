param(
    [string]$Python = "python",
    [string]$Workspace = "<WORKSPACE>",
    [string]$BridgeEndpoint = "http://127.0.0.1:28545/",
    [string]$ModelPath = "<WORKSPACE>\logs\ppo_paper_dev_1_best_proto.pt",
    [string]$Seeds = "42",
    [int]$SceneCount = 5,
    [int[]]$NodeCounts = @(4, 11, 21, 31),
    [string]$OutputRoot = "<WORKSPACE>\paper_experiment_outputs",
    [string]$RunName = ""
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($RunName)) {
    $RunName = "scalability_{0}" -f (Get-Date -Format "yyyyMMdd_HHmmss")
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

foreach ($NodeCount in $NodeCounts) {
    $mMax = [Math]::Min(11, [Math]::Max(4, $NodeCount))
    $variant = "scale_nodes_{0}_mmax_{1}" -f $NodeCount, $mMax
    $variantDir = Join-Path $RunDir $variant
    New-Item -ItemType Directory -Force -Path $variantDir | Out-Null

    powershell -NoProfile -ExecutionPolicy Bypass -File $stopAgents | Out-Null
    powershell -NoProfile -ExecutionPolicy Bypass -File $startAgents `
        -Count $NodeCount `
        -StartPort 28600 `
        -BaseDelayMs 4 `
        -JitterMs 15 `
        -OutputFile (Join-Path $RunDir "agent_endpoints.txt") | Out-Host

    foreach ($Seed in $SeedList) {
        powershell -NoProfile -ExecutionPolicy Bypass -File $runner `
            -Python $Python `
            -Workspace $Workspace `
            -ModelPath $ModelPath `
            -BridgeEndpoint $BridgeEndpoint `
            -Selector best_proto `
            -OutputDir $variantDir `
            -ValidatorCount $NodeCount `
            -MMin 4 `
            -MMax $mMax `
            -SceneCount $SceneCount `
            -Seed $Seed `
            -OutputTag ("{0}_seed{1}" -f $variant, $Seed) `
            -ChannelMode "policy"
    }
}

$collector = Join-Path $Workspace "scripts\paper_experiments\collect_rebuilt_results.py"
& $Python $collector --input_dir $RunDir --output_csv (Join-Path $RunDir "summary_metrics.csv")
Write-Host ("[SCALABILITY] output={0}" -f $RunDir)

