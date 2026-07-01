param(
    [string]$Python = "python",
    [string]$Seeds = "0,1,42",
    [string]$Scenes = "real,balanced,sec_heavy,urg_heavy,nor_heavy",
    [int]$Steps = 50,
    [int]$TxGenRate = 120,
    [ValidateSet("strict", "calibrated", "both")]
    [string]$FormulaMode = "calibrated",
    [ValidateSet("policy", "target", "max_pressure", "max_queue", "max_overdue", "round_robin", "SEC", "URG", "NOR")]
    [string]$ChannelMode = "policy",
    [string]$OutDir = "results"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$ResolvedOutDir = if ([System.IO.Path]::IsPathRooted($OutDir)) { $OutDir } else { Join-Path $Root $OutDir }
& $Python (Join-Path $Root "run_baseline_compare.py") `
    --seeds $Seeds `
    --scenes $Scenes `
    --steps $Steps `
    --tx_gen_rate $TxGenRate `
    --formula_mode $FormulaMode `
    --channel_mode $ChannelMode `
    --out_dir $ResolvedOutDir

exit $LASTEXITCODE
