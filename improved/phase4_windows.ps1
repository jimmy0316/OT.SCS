[CmdletBinding()]
param([ValidateSet('Setup','Pilot','History','OfficialHistory','Daily','Schedule','Remove','Analysis','Kis','Test')][string]$Mode='Test',
      [string]$Python="$env:USERPROFILE\OT.SCS\.venv\Scripts\python.exe")
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$dir=Join-Path $env:LOCALAPPDATA 'OT.SCS'
$vault=Join-Path $dir 'phase4.xml'
$task='OT.SCS Phase4'
$keys=@('KRX_ID','KRX_PW','KRX_API_KEY','DART_API_KEY','FRED_API_KEY','KIS_APP_KEY','KIS_APP_SECRET')
if ($Mode -eq 'Setup') {
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $values=@{}
    foreach ($k in $keys) {
        $v=Read-Host -AsSecureString -Prompt $k
        if (!$v.Length) {throw "Missing $k"}
        $values[$k]=$v
    }
    $values | Export-Clixml -LiteralPath $vault
    Write-Output "Saved for this Windows user on this computer"
    exit 0
}
if ($Mode -eq 'Remove') {
    Unregister-ScheduledTask -TaskName $task -Confirm:$false
    exit 0
}
if (!(Test-Path -LiteralPath $Python)) {throw 'Python not found'}
if ($Mode -eq 'Schedule') {
    $action=New-ScheduledTaskAction -Execute "$PSHOME\powershell.exe" -Argument ('-NoProfile -NonInteractive -File "'+$PSCommandPath+'" -Mode Daily -Python "'+$Python+'"') -WorkingDirectory $PSScriptRoot
    $trigger=New-ScheduledTaskTrigger -Daily -At '20:30'
    $settings=New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 6)
    $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    Register-ScheduledTask -TaskName $task -Action $action -Trigger $trigger -Settings $settings -Principal $principal
    exit 0
}
if ($Mode -eq 'Test') {
    & $Python -X utf8 -m unittest discover -v
    exit $LASTEXITCODE
}
if ($Mode -eq 'Analysis') {
    & $Python -X utf8 phase4.py --full
    exit $LASTEXITCODE
}
$values=Import-Clixml -LiteralPath $vault
$mutex=New-Object System.Threading.Mutex($false,'Local\OTSCSPhase4')
if (!$mutex.WaitOne(0)) {throw 'Already running'}
try {
    $options=@('windows_collect.py','--sources','flow','official','dart','alfred','kis')
    if ($Mode -eq 'OfficialHistory') {$options=@('windows_collect.py','--sources','official','--from-day','20150102')}
    if ($Mode -eq 'Pilot') {$options=@('windows_collect.py','--pilot','--sources','flow','official','kis')}
    if ($Mode -eq 'Kis') {$options=@('windows_collect.py','--sources','kis')}
    if ($Mode -eq 'Daily') {$options=@('windows_collect.py','--daily','--sources','flow','official','kis')}
    foreach ($k in $keys) {
        if ($Mode -eq 'OfficialHistory' -and $k -ne 'KRX_API_KEY') {continue}
        if ($Mode -eq 'Kis' -and $k -notlike 'KIS_*') {continue}
        if ($Mode -ne 'History' -and $k -in @('DART_API_KEY','FRED_API_KEY')) {continue}
        $c=New-Object System.Management.Automation.PSCredential('local',$values[$k])
        [Environment]::SetEnvironmentVariable($k,$c.GetNetworkCredential().Password,'Process')
    }
    if ($Mode -eq 'Daily') {
        & $Python -X utf8 -u @options *> (Join-Path $dir 'daily.log')
    } else {
        & $Python -X utf8 -u @options
    }
    $rc=$LASTEXITCODE
} finally {
    foreach ($k in $keys) {[Environment]::SetEnvironmentVariable($k,$null,'Process')}
    $mutex.ReleaseMutex()
    $mutex.Dispose()
}
exit $rc
