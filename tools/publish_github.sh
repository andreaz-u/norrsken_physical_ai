#!/usr/bin/env bash
# Publish the repository after the secrets / large-data check.
#   1. A person creates an EMPTY public repository on GitHub (no README), e.g. github.com/<owner>/headstart
#   2. bash tools/publish_github.sh git@github.com:<owner>/headstart.git
set -euo pipefail
cd "$(dirname "$0")/.."
REMOTE=${1:?usage: tools/publish_github.sh git@github.com:<owner>/<repo>.git}
python3 tools/precheck_publish.py
git branch -M main
git remote remove origin 2>/dev/null || true
git remote add origin "$REMOTE"
git push -u origin main
OWNER=$(echo "$REMOTE" | sed -E 's#.*[:/]([^/]+)/([^/.]+)(\.git)?$#\1#')
REPO=$(echo "$REMOTE" | sed -E 's#.*[:/]([^/]+)/([^/.]+)(\.git)?$#\2#')
python3 - "$OWNER" "$REPO" <<'PY'
import json, sys, pathlib
o, r = sys.argv[1], sys.argv[2]
f = pathlib.Path("submission/links.json")
d = json.loads(f.read_text()) if f.exists() else {}
d.update(repo=f"https://github.com/{o}/{r}")
f.parent.mkdir(exist_ok=True)
f.write_text(json.dumps(d, indent=1))
print(d)
PY
echo "Pushed."
