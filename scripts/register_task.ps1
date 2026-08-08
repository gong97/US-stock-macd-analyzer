<#
.SYNOPSIS
    Register (or update) the Task Scheduler entry for the daily Qlib rebuild.

.DESCRIPTION
    Creates a weekday task that runs rebuild_qlib_data.ps1 after the US close.

    Runs as the current user, in the user's context, without requiring stored
    credentials -- the task needs no elevation and no network share, so
    "run whether user is logged on or not" would only add a password prompt
    for no benefit. It runs on next logon if the machine was asleep.

    Re-running this script replaces any existing task of the same name, so it
    is safe to use for changing the schedule.

.PARAMETER Time
    Local start time, HH:mm. Default 09:00.

    Morning rather than evening on purpose. At 09:00 ET the regular session
    has not opened, so the newest daily bar Yahoo serves is the previous
    session's -- complete, settled, and past any late corrections. An evening
    schedule would be marginally fresher but depends on the machine being on
    at a specific hour; a morning one only needs it on sometime that day,
    because StartWhenAvailable catches up a missed trigger.

.PARAMETER TaskName
    Scheduled task name. Default "QlibUS-DailyRebuild".

.PARAMETER Unregister
    Remove the task instead of creating it.

.EXAMPLE
    .\scripts\register_task.ps1
    .\scripts\register_task.ps1 -Time 18:30
    .\scripts\register_task.ps1 -Unregister
#>

[CmdletBinding()]
param(
    [string]$Time = "09:00",
    [string]$TaskName = "QlibUS-DailyRebuild",
    [switch]$Unregister
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$ScriptPath = Join-Path $PSScriptRoot "rebuild_qlib_data.ps1"

if ($Unregister) {
    if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        Write-Output "Removed scheduled task '$TaskName'."
    } else {
        Write-Output "No task named '$TaskName' exists."
    }
    exit 0
}

if (-not (Test-Path $ScriptPath)) {
    Write-Error "Cannot find $ScriptPath"
    exit 1
}

if (-not (Test-Path (Join-Path $RepoRoot ".venv\Scripts\python.exe"))) {
    Write-Error "No .venv in $RepoRoot. Create it before scheduling."
    exit 1
}

# -NoProfile keeps the run independent of the interactive profile; -Bypass
# avoids depending on the machine's execution policy, which a future policy
# change could otherwise break silently.
$action = New-ScheduledTaskAction `
    -Execute "powershell.exe" `
    -Argument "-NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$ScriptPath`"" `
    -WorkingDirectory $RepoRoot

# Fires every day, including weekends. The script decides whether there is
# actually a new session to capture, and records what it last built -- so a
# redundant run is a cheap no-op, while a Saturday run still rescues Friday's
# bar if the machine was off on Friday. Restricting the trigger to weekdays
# would lose exactly that recovery.
$trigger = New-ScheduledTaskTrigger -Daily -At $Time

$settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -DontStopOnIdleEnd `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 30) `
    -MultipleInstances IgnoreNew `
    -RestartCount 2 `
    -RestartInterval (New-TimeSpan -Minutes 10)

# Laptops default to skipping tasks on battery, which would silently drop runs.
$settings.DisallowStartIfOnBatteries = $false
$settings.StopIfGoingOnBatteries = $false

$principal = New-ScheduledTaskPrincipal `
    -UserId "$env:USERDOMAIN\$env:USERNAME" `
    -LogonType Interactive `
    -RunLevel Limited

if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
    Write-Output "Replacing existing task '$TaskName'..."
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
}

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $action `
    -Trigger $trigger `
    -Settings $settings `
    -Principal $principal `
    -Description "Full rebuild of the Qlib US S&P 500 dataset after the US close. Skips weekends and market holidays." | Out-Null

Write-Output ""
Write-Output "Registered '$TaskName'"
Write-Output "  runs      : daily at $Time (local: $((Get-TimeZone).Id))"
Write-Output "              the script skips days with no new session"
Write-Output "  script    : $ScriptPath"
Write-Output "  logs      : $(Join-Path $RepoRoot 'logs')"
Write-Output ""
Write-Output "Run it now         : Start-ScheduledTask -TaskName '$TaskName'"
Write-Output "Check last result  : Get-ScheduledTaskInfo -TaskName '$TaskName'"
Write-Output "Remove it          : .\scripts\register_task.ps1 -Unregister"
