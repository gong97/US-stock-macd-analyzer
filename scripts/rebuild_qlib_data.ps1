<#
.SYNOPSIS
    Rebuild the Qlib US dataset. Intended for Task Scheduler, after the close.

.DESCRIPTION
    Full rebuild rather than an incremental update. At roughly 2.5 minutes for
    the S&P 500 the saving from an incremental path is not worth its failure
    modes -- in particular, yfinance applies split adjustments retroactively,
    so a split rewrites all prior prices and an append-only store would hold
    two different adjustment bases at once, silently.

    Skips weekends and US market holidays, so a scheduled weekday run does not
    burn a download on a day with no new bar.

    Writes a dated log and prunes logs older than 30 days.

.PARAMETER Start
    History start date. Defaults to 2015-01-01.

.PARAMETER Force
    Run even when the market was closed today.

.EXAMPLE
    .\scripts\rebuild_qlib_data.ps1
    .\scripts\rebuild_qlib_data.ps1 -Force -Start 2020-01-01
#>

[CmdletBinding()]
param(
    [string]$Start = "2015-01-01",
    [switch]$Force
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$LogDir = Join-Path $RepoRoot "logs"
$LogFile = Join-Path $LogDir ("qlib_rebuild_{0}.log" -f (Get-Date -Format "yyyyMMdd"))

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function Write-Log {
    param([string]$Message, [string]$Level = "INFO")
    $line = "{0} {1,-7} {2}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Level, $Message
    Write-Output $line
    Add-Content -Path $LogFile -Value $line -Encoding utf8
}

function Test-MarketHoliday {
    <#
        US market holidays for the current year. Only the fixed and
        computable ones -- Good Friday moves with Easter, so it is derived
        rather than hard-coded, and observed dates shift off weekends.
    #>
    param([datetime]$Date)

    $y = $Date.Year

    function Get-Observed {
        param([datetime]$d)
        switch ($d.DayOfWeek) {
            "Saturday" { return $d.AddDays(-1) }
            "Sunday"   { return $d.AddDays(1) }
            default    { return $d }
        }
    }

    function Get-NthWeekday {
        param([int]$Year, [int]$Month, [System.DayOfWeek]$Day, [int]$N)
        $first = Get-Date -Year $Year -Month $Month -Day 1
        $offset = ([int]$Day - [int]$first.DayOfWeek + 7) % 7
        return $first.AddDays($offset + 7 * ($N - 1))
    }

    function Get-LastWeekday {
        param([int]$Year, [int]$Month, [System.DayOfWeek]$Day)
        $last = (Get-Date -Year $Year -Month $Month -Day 1).AddMonths(1).AddDays(-1)
        $offset = ([int]$last.DayOfWeek - [int]$Day + 7) % 7
        return $last.AddDays(-$offset)
    }

    # Anonymous Gregorian algorithm for Easter, then back up to Good Friday.
    $a = $y % 19; $b = [math]::Floor($y / 100); $c = $y % 100
    $d = [math]::Floor($b / 4); $e = $b % 4
    $f = [math]::Floor(($b + 8) / 25); $g = [math]::Floor(($b - $f + 1) / 3)
    $h = (19 * $a + $b - $d - $g + 15) % 30
    $i = [math]::Floor($c / 4); $k = $c % 4
    $l = (32 + 2 * $e + 2 * $i - $h - $k) % 7
    $m = [math]::Floor(($a + 11 * $h + 22 * $l) / 451)
    $month = [math]::Floor(($h + $l - 7 * $m + 114) / 31)
    $day = (($h + $l - 7 * $m + 114) % 31) + 1
    $easter = Get-Date -Year $y -Month $month -Day $day
    $goodFriday = $easter.AddDays(-2)

    $holidays = @(
        (Get-Observed (Get-Date -Year $y -Month 1  -Day 1)),    # New Year
        (Get-NthWeekday $y 1  Monday 3),                        # MLK
        (Get-NthWeekday $y 2  Monday 3),                        # Presidents
        $goodFriday,
        (Get-LastWeekday $y 5 Monday),                          # Memorial
        (Get-Observed (Get-Date -Year $y -Month 6  -Day 19)),   # Juneteenth
        (Get-Observed (Get-Date -Year $y -Month 7  -Day 4)),    # Independence
        (Get-NthWeekday $y 9  Monday 1),                        # Labor
        (Get-NthWeekday $y 11 Thursday 4),                      # Thanksgiving
        (Get-Observed (Get-Date -Year $y -Month 12 -Day 25))    # Christmas
    )

    foreach ($h in $holidays) {
        if ($h.Date -eq $Date.Date) { return $true }
    }
    return $false
}

$started = Get-Date

Write-Log "=== Qlib US data rebuild ==="
Write-Log "repo: $RepoRoot"

if (-not (Test-Path $Python)) {
    Write-Log "venv python not found at $Python" "ERROR"
    Write-Log "create it with: py -V:'Astral\CPython3.12.13' -m venv .venv" "ERROR"
    exit 1
}

$today = Get-Date

# This runs in the morning, before the regular session opens, so the newest
# completed bar belongs to the PREVIOUS trading day. The skip test therefore
# asks whether that previous day had a session -- not whether today does.
# Running Saturday would re-fetch Friday's already-captured bar; running the
# morning after a holiday still has new data (the day before the holiday) only
# if that day traded.
if (-not $Force) {
    $previous = $today.AddDays(-1)
    while ($previous.DayOfWeek -in @("Saturday", "Sunday") -or (Test-MarketHoliday $previous)) {
        $previous = $previous.AddDays(-1)
    }

    $marker = Join-Path $LogDir "last_bar.txt"
    $previousStr = $previous.ToString("yyyy-MM-dd")

    if ((Test-Path $marker) -and ((Get-Content $marker -Raw).Trim() -eq $previousStr)) {
        Write-Log "already rebuilt through $previousStr; nothing new. Skipping."
        exit 0
    }

    Write-Log "most recent completed session: $previousStr"
}

Write-Log "starting full rebuild from $Start"

# Full rebuild: fetch, dump, verify. Output goes to the log so a failure days
# later is still diagnosable.
#
# Python's logging writes to stderr. Under Windows PowerShell 5.1, redirecting
# a native command's stderr wraps each line in an ErrorRecord, which
# $ErrorActionPreference = "Stop" then treats as fatal -- so ordinary log
# output would abort the run. Redirecting inside cmd keeps PowerShell out of
# the stream entirely.
$scriptPath = Join-Path $RepoRoot "us_qlib_data.py"
$previousEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"

cmd /c "`"$Python`" `"$scriptPath`" --steps all --start $Start >> `"$LogFile`" 2>&1"
$exitCode = $LASTEXITCODE

$ErrorActionPreference = $previousEap
$elapsed = ((Get-Date) - $started).TotalSeconds

if ($exitCode -ne 0) {
    Write-Log "rebuild FAILED (exit $exitCode) after $([math]::Round($elapsed))s" "ERROR"
    Write-Log "see $LogFile" "ERROR"
    exit $exitCode
}

Write-Log ("rebuild OK in {0:N0}s" -f $elapsed)

# Record the session just captured, so a second run the same day is a no-op
# and a machine that was off simply catches up on next start.
if (-not $Force) {
    Set-Content -Path (Join-Path $LogDir "last_bar.txt") `
                -Value $previous.ToString("yyyy-MM-dd") -Encoding utf8
}

# Keep the log directory from growing without bound.
Get-ChildItem -Path $LogDir -Filter "qlib_rebuild_*.log" |
    Where-Object { $_.LastWriteTime -lt (Get-Date).AddDays(-30) } |
    Remove-Item -Force -ErrorAction SilentlyContinue

exit 0
