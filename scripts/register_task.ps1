<#
.SYNOPSIS
    Register (or update) the Task Scheduler entry for the Qlib dataset rebuild.

.DESCRIPTION
    Creates a weekly (or, with -Daily, daily) task that runs
    rebuild_qlib_data.ps1 in the morning, when the previous session is settled.

    Runs as the current user, in the user's context, without requiring stored
    credentials -- the task needs no elevation and no network share, so
    "run whether user is logged on or not" would only add a password prompt
    for no benefit. It runs on next logon if the machine was asleep.

    Re-running this script replaces any existing task of the same name, so it
    is safe to use for changing the schedule.

.PARAMETER Daily
    Rebuild every day instead of weekly. The dataset feeds only the Qlib
    training path, which is currently disabled, so weekly is the default.

.PARAMETER DayOfWeek
    Which day the weekly run fires. Default Saturday, so the week's last
    completed session (Friday) is captured.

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
    .\scripts\register_task.ps1                      # weekly, Saturday 09:00
    .\scripts\register_task.ps1 -Daily              # back to every day
    .\scripts\register_task.ps1 -DayOfWeek Sunday
    .\scripts\register_task.ps1 -Unregister
#>

[CmdletBinding()]
param(
    [string]$Time = "09:00",
    [string]$TaskName = "QlibUS-DailyRebuild",
    [switch]$Daily,
    [ValidateSet("Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday")]
    [string]$DayOfWeek = "Saturday",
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

# Weekly by default. The dataset feeds only the Qlib training path, which is
# currently disabled -- the daily MACD report reads yfinance directly and does
# not touch the binary store at all. Daily rebuilds were 2 minutes of work per
# weekday producing something nothing consumed.
#
# Weekly keeps the data close enough to current that picking the ML work back
# up costs one incremental run rather than a full 22-minute rebuild.
#
# Saturday, so the week's last completed session (Friday) is captured. The
# script still checks its last_bar.txt marker, so a run with nothing new is a
# one-second no-op; combined with StartWhenAvailable, a missed Saturday is
# caught up whenever the machine is next on rather than waiting a full week.
#
# Pass -Daily to restore the previous behaviour.
#
# The limit is 120 minutes because the rebuild covers the broad universe too:
# about 25 minutes when Yahoo is cooperative, and the old 30-minute limit would
# kill a slow run partway through the dump.
if ($Daily) {
    $trigger = New-ScheduledTaskTrigger -Daily -At $Time
} else {
    $trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek $DayOfWeek -At $Time
}

# WakeToRun since 2026-12-04: four Saturdays in a row (11-14 to 11-28) the run
# either started late on catch-up or stopped mid-download with no closing log
# line, most likely the machine sleeping; the data sat at 2026-11-06.
$settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -WakeToRun `
    -DontStopOnIdleEnd `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 120) `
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
    -Description "Rebuild of the Qlib US dataset. Feeds the ML training path only -- the daily MACD report does not read it. Skips runs with no new trading session." | Out-Null

Write-Output ""
Write-Output "Registered '$TaskName'"
$cadence = if ($Daily) { "daily" } else { "weekly on $DayOfWeek" }
Write-Output "  runs      : $cadence at $Time (local: $((Get-TimeZone).Id))"
Write-Output "              the script skips runs with no new session"
Write-Output "  script    : $ScriptPath"
Write-Output "  logs      : $(Join-Path $RepoRoot 'logs')"
Write-Output ""
Write-Output "Run it now         : Start-ScheduledTask -TaskName '$TaskName'"
Write-Output "Check last result  : Get-ScheduledTaskInfo -TaskName '$TaskName'"
Write-Output "Remove it          : .\scripts\register_task.ps1 -Unregister"
