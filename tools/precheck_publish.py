"""Before making the repository public: scan tracked files AND the whole git history for secrets and large data.

    python tools/precheck_publish.py        -> exit 0 if clean, 1 otherwise (prints every finding)
"""
from __future__ import annotations

import re
import subprocess
import sys

PATTERNS = [
    (r"AKIA[0-9A-Z]{16}", "AWS access key"),
    (r"gh[pousr]_[A-Za-z0-9]{30,}", "GitHub token"),
    (r"sk-[A-Za-z0-9]{20,}", "API secret key"),
    (r"sk-ant-[A-Za-z0-9\-_]{20,}", "Anthropic key"),
    (r"AIza[0-9A-Za-z\-_]{35}", "Google API key"),
    (r"-----BEGIN (RSA |EC |OPENSSH |)PRIVATE KEY-----", "private key"),
    (r"xox[baprs]-[A-Za-z0-9-]{10,}", "Slack token"),
    (r"(?i)(password|passwd|secret|api[_-]?key|token)\s*[:=]\s*['\"][^'\"\s]{8,}['\"]", "hard-coded credential"),
]
MAX_MB = 25.0
FORBIDDEN_PATHS = ("secrets/", ".env", "credentials.json", "id_ed25519", "id_rsa", ".pem")


def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout


def main():
    bad = []
    # every blob ever committed
    objs = git("rev-list", "--objects", "--all").splitlines()
    sizes = {}
    for line in git("cat-file", "--batch-check=%(objectname) %(objecttype) %(objectsize)", "--batch-all-objects").splitlines():
        h, t, s = line.split()
        if t == "blob":
            sizes[h] = int(s)
    for line in objs:
        parts = line.split(" ", 1)
        if len(parts) < 2:
            continue
        h, path = parts
        if h in sizes and sizes[h] > MAX_MB * 1e6:
            bad.append(f"LARGE {sizes[h] / 1e6:.1f} MB: {path}")
        if any(f in path for f in FORBIDDEN_PATHS):
            bad.append(f"FORBIDDEN PATH in history: {path}")
    # content of every text blob in history
    seen = set()
    for line in objs:
        parts = line.split(" ", 1)
        if len(parts) < 2 or parts[0] in seen or sizes.get(parts[0], 0) > 2e6:
            continue
        seen.add(parts[0])
        if parts[1].endswith((".png", ".jpg", ".mp4", ".pptx", ".pdf", ".wav", ".ttf", ".pt", ".blend", ".parquet", ".npz", ".gif")):
            continue
        try:
            txt = subprocess.run(["git", "cat-file", "-p", parts[0]], capture_output=True, text=True, errors="ignore").stdout
        except Exception:
            continue
        for pat, name in PATTERNS:
            for m in re.finditer(pat, txt):
                bad.append(f"{name}: {parts[1]}: {m.group(0)[:12]}…")
    for b in bad:
        print(b)
    print("CLEAN" if not bad else f"{len(bad)} finding(s)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
