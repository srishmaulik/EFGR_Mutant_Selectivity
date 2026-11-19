#!/usr/bin/env python3
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

info = {
    "python_executable": sys.executable,
    "python_version": sys.version,
    "platform": platform.platform(),
    "machine": platform.machine(),
    "active_virtualenv": os.environ.get("VIRTUAL_ENV", ""),
    "prefix": sys.prefix,
}
try:
    p = subprocess.run([sys.executable, "-m", "pip", "--version"], capture_output=True, text=True, timeout=10)
    info["pip_available"] = p.returncode == 0
    info["pip_version"] = p.stdout.strip() or p.stderr.strip()
except Exception as e:
    info["pip_available"] = False
    info["pip_version"] = str(e)
info["note"] = "No packages were installed. This diagnostic is for choosing the correct official torch build later."
out = Path(__file__).resolve().parent / "environment_diagnostic.json"
out.write_text(json.dumps(info, indent=2))
print(json.dumps(info, indent=2))
