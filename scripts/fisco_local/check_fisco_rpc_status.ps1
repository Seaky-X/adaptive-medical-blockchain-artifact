param(
    [string]$Endpoint = "http://127.0.0.1:8545",
    [int]$GroupId = 1
)

function Invoke-FiscoRpc {
    param([string]$Method)
    $body = @{
        jsonrpc = "2.0"
        method = $Method
        params = @($GroupId)
        id = 1
    } | ConvertTo-Json -Compress
    (Invoke-RestMethod -Method Post -Uri $Endpoint -ContentType "application/json" -Body $body).result
}

$blockNumber = Invoke-FiscoRpc -Method "getBlockNumber"
$sealers = Invoke-FiscoRpc -Method "getSealerList"
$peers = Invoke-FiscoRpc -Method "getGroupPeers"
$sync = Invoke-FiscoRpc -Method "getSyncStatus"
$consensus = Invoke-FiscoRpc -Method "getConsensusStatus"
$firstConsensus = @($consensus)[0]

[PSCustomObject]@{
    endpoint = $Endpoint
    block_number = $blockNumber
    sealer_count = @($sealers).Count
    group_peer_count = @($peers).Count
    sync_peer_count = @($sync.peers).Count
    tx_pool_size = $sync.txPoolSize
    consensus_connected_nodes = $firstConsensus.connectedNodes
    consensus_node_num = $firstConsensus.nodeNum
    consensus_leader_failed = $firstConsensus.leaderFailed
    consensus_view = $firstConsensus.currentView
} | Format-List

