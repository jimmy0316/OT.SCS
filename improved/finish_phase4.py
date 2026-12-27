"""One local foreground run from an in-progress History through verified registration."""

import argparse
import ctypes
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "data" / "phase4"
REPORT = ROOT / "phase4_runs" / "full" / "REPORT.md"
KST = dt.timezone(dt.timedelta(hours=9))
LIMIT = "Local KRX daily budget reached. Resume tomorrow."
STATUS = CACHE / "finish-status.txt"
LOG = CACHE / "finish.log"
PS = ["powershell.exe", "-NoProfile", "-NonInteractive"]


class DailyFailure(RuntimeError):
    """A short diagnostic from the sanitized Daily transcript."""


def status(message):
    line = f"{dt.datetime.now(KST):%Y-%m-%d %H:%M:%S} KST  {message}"
    print(line, flush=True)
    STATUS.write_text(line + "\n", encoding="utf-8-sig")
    with LOG.open("a", encoding="utf-8") as f:
        print(line, file=f)


def shell(command):
    subprocess.run(
        PS + ["-Command", "$ErrorActionPreference='Stop'; " + command], check=True
    )


def wait_history():
    status("Waiting for the current local collector to release its lock")
    shell(r"""
    $m=[System.Threading.Mutex]::new($false,'Local\OTSCSPhase4')
    try {
        try { $null=$m.WaitOne() } catch [System.Threading.AbandonedMutexException] {}
        $m.ReleaseMutex()
    } finally { $m.Dispose() }
    """)


def next_window(now):
    return dt.datetime.combine(
        now.astimezone(KST).date() + dt.timedelta(days=1), dt.time(0, 5), tzinfo=KST
    )


def run_mode(mode):
    status("Starting " + mode)
    cmd = PS + [
        "-File",
        str(ROOT / "phase4_windows.ps1"),
        "-Mode",
        mode,
        "-Python",
        sys.executable,
    ]
    env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    quota = None
    daily_error = daily_step = None
    with LOG.open("a", encoding="utf-8") as log:
        with subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf8",
            errors="replace",
            env=env,
        ) as proc:
            for line in proc.stdout:
                if (
                    mode == "Daily"
                    and line.startswith("Daily ")
                    and not line.startswith("Daily exit ")
                ):
                    daily_step = line.strip()[:120]
                if line.startswith(
                    (
                        "KRX HTTP 307 ",
                        "KRX resumed ",
                        "OfficialHistory progress ",
                        "Daily ",
                    )
                ):
                    log.flush()
                    status(line.strip())
                    continue
                print(line, end="", flush=True)
                print(line, end="", file=log, flush=True)
                if LIMIT in line:
                    quota = next_window(dt.datetime.now(KST))
                if mode == "Daily" and line.strip() and not line[0].isspace():
                    daily_error = line.strip()[:240]
            rc = proc.wait()
    if rc:
        if quota and mode in ("History", "OfficialHistory", "Daily"):
            return quota
        if daily_error:
            status("Daily failed: " + daily_error)
        if mode == "Daily":
            detail = "\n".join(s for s in (daily_step, daily_error) if s)
            raise DailyFailure(f"Daily exit {rc}\n{detail}")
        raise RuntimeError(f"{mode} exit {rc}")
    status("Passed " + mode)


def execute(mode):
    while True:
        until = run_mode(mode)
        if until is None:
            return
        status(f"KRX quota reached. Resume {until.isoformat()}")
        while (left := (until - dt.datetime.now(KST)).total_seconds()) > 0:
            time.sleep(min(60, left))


def history_present():
    from phase4_data import CODES, SERIES, valid_pair
    import pandas as pd

    failures = CACHE / "windows_failures.csv"
    if not failures.exists() or not pd.read_csv(failures).empty:
        return False
    return all(
        valid_pair(CACHE / "dart" / f"{s}.csv")
        and (CACHE / "kis" / "20261218" / f"{s}_comparison.csv").is_file()
        for s in CODES
    ) and all(valid_pair(CACHE / "macro" / f"{s}.csv") for s in SERIES)


def audit(all_services):
    import pandas as pd
    from phase4_data import CODES
    from windows_collect import history, checkpoint, zero_trade
    from market_sources import SERVICES, intact, check

    status(
        "Validating history"
        + (" and all seven official services" if all_services else "")
    )
    check(history_present(), "Missing DART, ALFRED, KIS or failure record")
    # Read only cached listing snapshots. Never start an unauthenticated download.
    from features import read

    days = read("KOSPI").index.astype(str).tolist()
    dates = days if all_services else list({d[:4]: d for d in days}.values())
    for number, day in enumerate(dates, 1):
        for name in SERVICES if all_services else list(SERVICES)[:2]:
            base = CACHE / "official" / day / name
            check(
                intact(
                    base.with_suffix(".json"),
                    day,
                    [base.with_suffix(ext) for ext in (".csv", ".parquet")],
                ),
                f"Missing or corrupt {day} {name}",
            )
        if all_services and (number % 250 == 0 or number == len(dates)):
            status(f"Local verification {number}/{len(dates)} days through {day}")
    jobs, _ = history("20261218")
    check(set(CODES) == {j[0] for j in jobs}, "Missing security")
    for code, year, start, end, expected, inactive in jobs:
        root, out, key, files = checkpoint(code, year, start, end, expected, inactive)
        check(intact(root / "complete", key, files), f"Damaged {code} {year}")
        if all_services:
            for d in inactive:
                folder = CACHE / "official" / str(d)
                rows = []
                for name in ("stk_bydd_trd", "ksq_bydd_trd"):
                    f = pd.read_parquet(folder / (name + ".parquet"))
                    rows.extend(f[f.ISU_CD == code].to_dict("records"))
                check(
                    len(rows) == 1 and zero_trade(rows[0]),
                    f"Check official zero volume {code} {d}",
                )
        z = pd.read_parquet(files[-1])
        check(
            not z.date.duplicated().any()
            and not z.isna().any().any()
            and set(expected) == set(z.loc[z.shares > 0, "date"]),
            f"Coverage {code} {year}",
        )
    differences = 0
    for code in CODES:
        both = pd.read_csv(CACHE / "kis" / "20261218" / f"{code}_comparison.csv")
        delta = both[["foreign_delta", "institution_delta"]]
        check(
            not delta.empty
            and not delta.isna().any().any()
            and not both.date.duplicated().any(),
            "Invalid KIS " + code,
        )
        differences += int(delta.ne(0).any(axis=1).sum())
    status(
        f"Checked {len(jobs)} jobs. KIS comparison rows with differences: {differences}"
    )
    return differences


def register():
    status("Registering and verifying OT.SCS Phase4")
    shell(r"""
    $name='OT.SCS Phase4'
    $t=Get-ScheduledTask -TaskPath '\' -ErrorAction Stop | Where-Object TaskName -eq $name
    if (!$t) {
        & powershell.exe -NoProfile -NonInteractive -File .\phase4_windows.ps1 Schedule
        if ($LASTEXITCODE -ne 0) {throw 'Registration failed'}
    }
    $t=Get-ScheduledTask -TaskPath '\' -TaskName $name
    $file=(Resolve-Path .\phase4_windows.ps1).Path
    $expected='-NoProfile -NonInteractive -File "'+$file+'" -Mode Daily -Python "'+$env:USERPROFILE+'\OT.SCS\.venv\Scripts\python.exe"'
    if (!$t.Settings.Enabled -or $t.State -eq 'Disabled' -or $t.Actions.Count -ne 1 -or
        $t.Actions[0].Execute -ne "$PSHOME\powershell.exe" -or $t.Actions[0].Arguments -ne $expected -or
        $t.Triggers.Count -ne 1 -or !$t.Triggers[0].Enabled -or $t.Triggers[0].DaysInterval -ne 1 -or
        ([datetime]$t.Triggers[0].StartBoundary).ToString('HH:mm') -ne '20:30') {
        throw 'Existing task does not match. No existing task was overwritten.'
    }
    """)


def verify_analysis():
    """Accept the original full run after a Daily failure, without refitting."""
    from market_sources import check, digest
    from phase4_data import CODES, SERIES

    status("Checking existing full analysis and input hashes")
    folder = REPORT.parent
    check(REPORT.is_file() and REPORT.stat().st_size, "Missing full report")
    for mode in ("fixed", "shoulder"):
        blocks = json.loads((folder / mode / "blocks.json").read_text(encoding="utf8"))
        check(
            blocks.get("M8") and (folder / mode / "summary.csv").stat().st_size,
            "Incomplete full analysis: " + mode,
        )
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    # Only read known local paths, never paths supplied by the manifest.
    hashes = {Path(name): value for name, value in manifest.items()}
    for name in (
        "phase4.py",
        "phase4_data.py",
        "features.py",
        "engine.py",
        "experiment.py",
        "diagnostics.py",
    ):
        check(
            hashes.get(Path(name)) == digest(ROOT / name),
            "Analysis code changed: " + name,
        )
    inputs = [CACHE.parent / f"{code}.csv" for code in [*CODES, "KOSPI", "KOSDAQ"]]
    inputs.extend(CACHE / "dart" / f"{code}.csv" for code in CODES)
    inputs.extend(CACHE / "macro" / f"{series}.csv" for series in SERIES)
    flows = set((CACHE / "krx").glob("*.csv"))
    check(
        flows
        and flows
        == {p for p in hashes if p.parent == CACHE / "krx" and p.suffix == ".csv"},
        "Flow files changed since analysis",
    )
    inputs.extend(flows)
    sector = CACHE / "sector.csv"
    if sector in hashes or sector.exists():
        inputs.append(sector)
    for path in inputs:
        check(hashes.get(path) == digest(path), "Analysis input changed: " + path.name)


def pipeline(resume_daily=False):
    wait_history()
    execute("Test")
    if resume_daily:
        verify_analysis()
        differences = audit(True)
        status("Reusing verified history and full analysis")
    else:
        if not history_present():
            execute("History")
        audit(False)
        execute("OfficialHistory")
        differences = audit(True)
        execute("Analysis")
    if not REPORT.exists() or not REPORT.stat().st_size:
        raise RuntimeError("No full analysis report")
    execute("Daily")
    register()
    return differences


def alert(message, ok):
    import winsound

    try:
        winsound.MessageBeep(winsound.MB_ICONASTERISK if ok else winsound.MB_ICONHAND)
    finally:
        ctypes.windll.user32.MessageBoxW(
            None, message, "OT.SCS Phase 4", 0x40000 | (64 if ok else 16)
        )


def main():
    import msvcrt

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--resume-daily",
        action="store_true",
        help="Verify and reuse the completed full analysis, then run Daily and register",
    )
    args = parser.parse_args()
    os.chdir(ROOT)
    CACHE.mkdir(exist_ok=True, parents=True)
    with (CACHE / "finish.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit("Another finish_phase4 instance is running")
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            differences = pipeline(args.resume_daily)
        except (Exception, KeyboardInterrupt) as e:
            with LOG.open("a", encoding="utf8") as fh:
                traceback.print_exc(file=fh)
            reason = (
                str(e).replace("\n", " | ")
                if isinstance(e, DailyFailure)
                else type(e).__name__
            )
            status(f"Stopped: {reason}. See {LOG}")
            ok = False
            detail = str(e) if isinstance(e, DailyFailure) else type(e).__name__
            msg = f"자동 진행 중단\n{detail}\n{LOG}\nDaily 오류는 %LOCALAPPDATA%\\OT.SCS\\daily.log 확인"
        else:
            ok = True
            status(f"Step 6 verified. KIS mismatches: {differences}. Report: {REPORT}")
            msg = f"⑥ 완료. 매일 20:30 예약 확인.\n한국투자증권 표본 불일치 {differences}건\n{REPORT}"
        finally:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
    alert(msg, ok)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
