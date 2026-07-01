param(
    [string]$Python = "python",
    [string]$Workspace = "<WORKSPACE>",
    [string]$HostName = "127.0.0.1",
    [int]$Port = 28545,
    [string]$ChainId = "pbft_vrf_testnet",
    [string]$GroupId = "1",
    [string]$FiscoRpcEndpoint = "http://127.0.0.1:8545/",
    [string]$SignerHookEndpoint = "http://127.0.0.1:28546/",
    [double]$TimeoutSeconds = 5.0,
    [double]$SignerHookTimeoutSeconds = 120.0,
    [int]$ReceiptPollAttempts = 8,
    [double]$ReceiptPollIntervalSeconds = 0.5,
    [string]$CommitteeAgentEndpoints = "",
    [string]$CommitteeAgentEndpointFile = "",
    [double]$CommitteeAgentTimeoutSeconds = 1.5,
    [int]$CommitteeAgentFallbackToSim = 0,
    [int]$NoVrf = 0
)

$startBridge = Join-Path $Workspace "scripts\fisco_local\start_bridge_observe.ps1"
if (-not (Test-Path $startBridge)) {
    throw "Bridge launcher not found: $startBridge"
}

$bridgeArgs = @(
    "-ExecutionPolicy", "Bypass",
    "-File", $startBridge,
    "-Python", $Python,
    "-Workspace", $Workspace,
    "-HostName", $HostName,
    "-Port", [string]$Port,
    "-ChainId", $ChainId,
    "-GroupId", $GroupId,
    "-FiscoRpcEndpoint", $FiscoRpcEndpoint,
    "-TimeoutSeconds", [string]$TimeoutSeconds,
    "-SubmitMode", "contract_submit",
    "-SignerHookEndpoint", $SignerHookEndpoint,
    "-SignerHookTimeoutSeconds", [string]$SignerHookTimeoutSeconds,
    "-ReceiptPollAttempts", [string]$ReceiptPollAttempts,
    "-ReceiptPollIntervalSeconds", [string]$ReceiptPollIntervalSeconds,
    "-CommitteeAgentTimeoutSeconds", [string]$CommitteeAgentTimeoutSeconds,
    "-CommitteeAgentFallbackToSim", [string]$CommitteeAgentFallbackToSim,
    "-NoVrf", [string]$NoVrf
)

if (-not [string]::IsNullOrWhiteSpace($CommitteeAgentEndpoints)) {
    $bridgeArgs += @("-CommitteeAgentEndpoints", $CommitteeAgentEndpoints)
}
if (-not [string]::IsNullOrWhiteSpace($CommitteeAgentEndpointFile)) {
    $bridgeArgs += @("-CommitteeAgentEndpointFile", $CommitteeAgentEndpointFile)
}

& powershell -NoProfile @bridgeArgs

