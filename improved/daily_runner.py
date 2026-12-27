"""Capture the Daily child before Windows PowerShell 5.1 processes stderr."""

import datetime as dt
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
KST = dt.timezone(dt.timedelta(hours=9))
KEYS = (
    "KRX_ID",
    "KRX_PW",
    "KRX_API_KEY",
    "KIS_APP_KEY",
    "KIS_APP_SECRET",
    "DART_API_KEY",
    "FRED_API_KEY",
)


def run():
    path = Path(os.environ["LOCALAPPDATA"]) / "OT.SCS" / "daily.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the preceding attempt, including old PowerShell UTF-16 logs.
    if path.is_file():
        path.replace(path.with_name("daily.previous.log"))
    secrets = sorted(
        {os.environ[k] for k in KEYS if os.environ.get(k)}, key=len, reverse=True
    )
    with path.open("w", encoding="utf-8-sig") as log:

        def emit(line):
            if re.search(
                r"(?i)https?://|authorization|bearer\s|access_token|appsecret|auth_key|KRX_PW",
                line,
            ):
                line = "[sensitive line omitted]"
            else:
                for value in secrets:
                    line = line.replace(value, "[redacted]")
            print(line, file=log, flush=True)
            print(line, flush=True)

        emit(f"Daily started {dt.datetime.now(KST):%Y-%m-%d %H:%M:%S} KST")
        try:
            with subprocess.Popen(
                [sys.executable, "-X", "utf8", "-u", "windows_collect.py", "--daily"],
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            ) as child:
                for line in child.stdout:
                    emit(line.rstrip("\r\n"))
                rc = child.wait()
        except OSError as exc:
            emit(f"Daily process error {type(exc).__name__} errno={exc.errno}")
            return 1
        emit(f"Daily exit {rc} at {dt.datetime.now(KST):%Y-%m-%d %H:%M:%S} KST")
        return rc


if __name__ == "__main__":
    sys.exit(run())
