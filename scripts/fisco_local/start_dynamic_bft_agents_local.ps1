param(
    [string]$Python = "python",
    [string]$Workspace = "<WORKSPACE>",
    [string]$HostName = "127.0.0.1",
    [int]$StartPort = 28600,
    [int]$Count = 31,
    [double]$BaseDelayMs = 4.0,
    [double]$JitterMs = 15.0,
    [double]$InvalidProb = 0.0,
    [double]$FailureProb = 0.0,
    [int]$Seed = 42,
    [string]$OutputFile = ""
)

$agent = Join-Path $Workspace "chain\dynamic_bft_node_agent.py"
$logDir = Join-Path $Workspace "logs\dynamic_bft_agents"
if (-not (Test-Path $Python)) {
    throw "Python not found: $Python"
}
if (-not (Test-Path $agent)) {
    throw "Dynamic BFT node-agent not found: $agent"
}
if (-not (Test-Path $logDir)) {
    New-Item -ItemType Directory -Path $logDir | Out-Null
}
if ([string]::IsNullOrWhiteSpace($OutputFile)) {
    $OutputFile = Join-Path $logDir "agent_endpoints.txt"
}

$endpoints = @()
$pids = @()
function Quote-Arg([string]$Value) {
    if ($Value -match '[\s"]') {
        return '"' + ($Value -replace '"', '\"') + '"'
    }
    return $Value
}
for ($i = 0; $i -lt $Count; $i++) {
    $port = $StartPort + $i
    $name = "dyn-bft-{0:D2}" -f $i
    $args = @(
        $agent,
        "--host", $HostName,
        "--port", [string]$port,
        "--node_name", $name,
        "--base_delay_ms", [string]$BaseDelayMs,
        "--jitter_ms", [string]$JitterMs,
        "--invalid_prob", [string]$InvalidProb,
        "--failure_prob", [string]$FailureProb,
        "--seed", [string]($Seed + $i)
    )
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $Python
    $psi.Arguments = [string]::Join(" ", ($args | ForEach-Object { Quote-Arg ([string]$_) }))
    $psi.UseShellExecute = $true
    $psi.WindowStyle = [System.Diagnostics.ProcessWindowStyle]::Hidden
    $proc = [System.Diagnostics.Process]::Start($psi)
    if ($null -eq $proc) {
        throw "Failed to start dynamic BFT node-agent on port $port"
    }
    $pids += $proc.Id
    $endpoints += ("http://{0}:{1}/" -f $HostName, $port)
}

$endpointText = [string]::Join(",", $endpoints)
Set-Content -Path $OutputFile -Value $endpointText -Encoding ASCII
Set-Content -Path (Join-Path $logDir "agent_pids.txt") -Value ([string]::Join("`n", $pids)) -Encoding ASCII

Write-Host ("[DYN-BFT-AGENTS] started count={0} ports={1}..{2}" -f $Count, $StartPort, ($StartPort + $Count - 1))
Write-Host ("[DYN-BFT-AGENTS] endpoints_file={0}" -f $OutputFile)
Write-Host $endpointText

