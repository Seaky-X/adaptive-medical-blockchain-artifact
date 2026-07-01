param(
    [string]$Python = "python",
    [string]$Workspace = "<WORKSPACE>",
    [string]$HostName = "127.0.0.1",
    [int]$Port = 28546,
    [string]$StaticSignedTx = "",
    [string]$SignerCommand = "",
    [double]$CommandTimeoutSeconds = 120.0,
    [string]$ContractAddress = "",
    [string]$ConsoleDir = "<WSL_HOME>/fisco31/nodes/10.9.9.139/console",
    [string]$GroupId = "1",
    [int]$UseWsl = 1,
    [double]$SubmitterTimeoutSeconds = 90.0,
    [ValidateSet("v1", "v2", "v3")]
    [string]$RecordMethod = "v3"
)

$hook = Join-Path $Workspace "chain\fisco_signer_hook_proxy.py"
$submitter = Join-Path $Workspace "chain\fisco_console_contract_submitter.py"
if (-not (Test-Path $Python)) {
    throw "Python not found: $Python"
}
if (-not (Test-Path $hook)) {
    throw "Signer hook proxy not found: $hook"
}
if (-not (Test-Path $submitter)) {
    throw "FISCO console submitter not found: $submitter"
}

function Quote-CmdArg([string]$Value) {
    $text = [string]$Value
    if ($text -match '[\s"]') {
        return '"' + ($text -replace '"', '\"') + '"'
    }
    return $text
}

if ([string]::IsNullOrWhiteSpace($SignerCommand) -and -not [string]::IsNullOrWhiteSpace($ContractAddress)) {
    $SignerCommand = [string]::Join(" ", @(
        (Quote-CmdArg $Python),
        (Quote-CmdArg $submitter),
        "--contract_address", (Quote-CmdArg $ContractAddress),
        "--console_dir", (Quote-CmdArg $ConsoleDir),
        "--group_id", (Quote-CmdArg $GroupId),
        "--use_wsl", [string]$UseWsl,
        "--timeout_s", [string]$SubmitterTimeoutSeconds,
        "--record_method", (Quote-CmdArg $RecordMethod)
    ))
}

if ([string]::IsNullOrWhiteSpace($StaticSignedTx) -and [string]::IsNullOrWhiteSpace($SignerCommand)) {
    Write-Warning "No signer configured. This proxy will start, but contract_submit will return no_static_signed_tx_or_signer_command_configured."
}

$argsList = @(
    "--host", $HostName,
    "--port", [string]$Port,
    "--command_timeout_s", [string]$CommandTimeoutSeconds
)
if (-not [string]::IsNullOrWhiteSpace($StaticSignedTx)) {
    $argsList += @("--static_signed_tx", $StaticSignedTx)
}
if (-not [string]::IsNullOrWhiteSpace($SignerCommand)) {
    $argsList += @("--signer_command", $SignerCommand)
}

& $Python $hook @argsList

