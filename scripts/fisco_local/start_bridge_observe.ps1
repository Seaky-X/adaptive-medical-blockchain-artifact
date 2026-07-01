param(
    [string]$Python = "python",
    [string]$Workspace = "<WORKSPACE>",
    [string]$HostName = "127.0.0.1",
    [int]$Port = 28545,
    [string]$ChainId = "pbft_vrf_testnet",
    [string]$GroupId = "1",
    [string]$FiscoRpcEndpoint = "http://127.0.0.1:8545/",
    [double]$TimeoutSeconds = 5.0,
    [ValidateSet("observe_only", "contract_submit")]
    [string]$SubmitMode = "observe_only",
    [string]$SignerHookEndpoint = "",
    [double]$SignerHookTimeoutSeconds = 120.0,
    [int]$ReceiptPollAttempts = 4,
    [double]$ReceiptPollIntervalSeconds = 0.25,
    [string]$CommitteeAgentEndpoints = "",
    [string]$CommitteeAgentEndpointFile = "",
    [double]$CommitteeAgentTimeoutSeconds = 1.5,
    [int]$CommitteeAgentFallbackToSim = 0,
    [int]$NoVrf = 0
)

$bridge = Join-Path $Workspace "chain\fisco_bcos_bridge.py"
if (-not (Test-Path $Python)) {
    throw "Python not found: $Python"
}
if (-not (Test-Path $bridge)) {
    throw "Bridge script not found: $bridge"
}

Write-Host "[FISCO-BRIDGE] starting bridge submit_mode=$SubmitMode"
Write-Host "[FISCO-BRIDGE] upstream FISCO RPC: $FiscoRpcEndpoint"
if ($SubmitMode -eq "contract_submit" -and [string]::IsNullOrWhiteSpace($SignerHookEndpoint)) {
    Write-Warning "contract_submit needs a signer hook or signed_transaction_data in consensus payload; otherwise rounds will report missing_signed_transaction_data."
}

$bridgeArgs = @(
    "--host", $HostName,
    "--port", [string]$Port,
    "--chain_id", $ChainId,
    "--group_id", $GroupId,
    "--fisco_rpc_endpoint", $FiscoRpcEndpoint,
    "--fisco_rpc_timeout_s", [string]$TimeoutSeconds,
    "--submit_mode", $SubmitMode,
    "--receipt_poll_attempts", [string]$ReceiptPollAttempts,
    "--receipt_poll_interval_s", [string]$ReceiptPollIntervalSeconds
)

if (-not [string]::IsNullOrWhiteSpace($SignerHookEndpoint)) {
    $bridgeArgs += @(
        "--signer_hook_endpoint", $SignerHookEndpoint,
        "--signer_hook_timeout_s", [string]$SignerHookTimeoutSeconds
    )
}
if ([string]::IsNullOrWhiteSpace($CommitteeAgentEndpoints) -and -not [string]::IsNullOrWhiteSpace($CommitteeAgentEndpointFile)) {
    if (-not (Test-Path $CommitteeAgentEndpointFile)) {
        throw "Committee agent endpoint file not found: $CommitteeAgentEndpointFile"
    }
    $CommitteeAgentEndpoints = (Get-Content -Path $CommitteeAgentEndpointFile -Raw).Trim()
}
if (-not [string]::IsNullOrWhiteSpace($CommitteeAgentEndpoints)) {
    $bridgeArgs += @(
        "--committee_agent_endpoints", $CommitteeAgentEndpoints,
        "--committee_agent_timeout_s", [string]$CommitteeAgentTimeoutSeconds,
        "--committee_agent_fallback_to_sim", [string]$CommitteeAgentFallbackToSim
    )
}
if ($NoVrf -ne 0) {
    $bridgeArgs += @("--disable_vrf", "1")
}

& $Python $bridge @bridgeArgs

