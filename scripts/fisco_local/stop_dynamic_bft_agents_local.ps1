param(
    [string]$Workspace = "<WORKSPACE>"
)

$pidFile = Join-Path $Workspace "logs\dynamic_bft_agents\agent_pids.txt"
if (-not (Test-Path $pidFile)) {
    Write-Warning "PID file not found: $pidFile"
    exit 0
}

$pids = Get-Content -Path $pidFile | Where-Object { -not [string]::IsNullOrWhiteSpace($_) }
foreach ($pidText in $pids) {
    $pidValue = 0
    if ([int]::TryParse($pidText, [ref]$pidValue)) {
        $proc = Get-Process -Id $pidValue -ErrorAction SilentlyContinue
        if ($null -ne $proc) {
            Stop-Process -Id $pidValue -Force
            Write-Host ("[DYN-BFT-AGENTS] stopped pid={0}" -f $pidValue)
        }
    }
}

