param(
    [Parameter(Mandatory = $true)]
    [string]$HostIp,

    [int]$P2PStartPort = 30300,

    [int]$NodeCount = 16,

    [switch]$IncludeChannelPorts,

    [int]$ChannelStartPort = 20200
)

$isAdmin = ([Security.Principal.WindowsPrincipal] [Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator
)
if (-not $isAdmin) {
    throw "Please run this script from an Administrator PowerShell window."
}

$wslIpRaw = wsl.exe hostname -I
$WslIp = ($wslIpRaw -split "\s+" | Where-Object { $_ -match "^\d+\.\d+\.\d+\.\d+$" } | Select-Object -First 1)
if (-not $WslIp) {
    throw "Unable to detect WSL IPv4 address from: $wslIpRaw"
}

Write-Host "[FISCO-PORTPROXY] HostIp=$HostIp WslIp=$WslIp P2P=$P2PStartPort..$($P2PStartPort + $NodeCount - 1)"

for ($i = 0; $i -lt $NodeCount; $i++) {
    $port = $P2PStartPort + $i
    netsh interface portproxy delete v4tov4 listenaddress=$HostIp listenport=$port 2>$null | Out-Null
    netsh interface portproxy add v4tov4 listenaddress=$HostIp listenport=$port connectaddress=$WslIp connectport=$port | Out-Null
}

$p2pRange = "$P2PStartPort-$($P2PStartPort + $NodeCount - 1)"
if (-not (Get-NetFirewallRule -DisplayName "FISCO WSL P2P $HostIp $p2pRange" -ErrorAction SilentlyContinue)) {
    New-NetFirewallRule `
        -DisplayName "FISCO WSL P2P $HostIp $p2pRange" `
        -Direction Inbound `
        -Action Allow `
        -Protocol TCP `
        -LocalPort $p2pRange | Out-Null
}

if ($IncludeChannelPorts) {
    Write-Host "[FISCO-PORTPROXY] Channel=$ChannelStartPort..$($ChannelStartPort + $NodeCount - 1)"
    for ($i = 0; $i -lt $NodeCount; $i++) {
        $port = $ChannelStartPort + $i
        netsh interface portproxy delete v4tov4 listenaddress=$HostIp listenport=$port 2>$null | Out-Null
        netsh interface portproxy add v4tov4 listenaddress=$HostIp listenport=$port connectaddress=$WslIp connectport=$port | Out-Null
    }

    $channelRange = "$ChannelStartPort-$($ChannelStartPort + $NodeCount - 1)"
    if (-not (Get-NetFirewallRule -DisplayName "FISCO WSL Channel $HostIp $channelRange" -ErrorAction SilentlyContinue)) {
        New-NetFirewallRule `
            -DisplayName "FISCO WSL Channel $HostIp $channelRange" `
            -Direction Inbound `
            -Action Allow `
            -Protocol TCP `
            -LocalPort $channelRange | Out-Null
    }
}

Write-Host "[FISCO-PORTPROXY] Current rules:"
netsh interface portproxy show v4tov4

