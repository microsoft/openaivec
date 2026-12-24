#!/usr/bin/env bash
set -euo pipefail

revision="$1"
evidence="$2"
[[ "$revision" =~ ^[0-9a-f]{40}$ ]]
test "$(git rev-parse HEAD)" = "$revision"
git diff --quiet HEAD --
mkdir "$evidence"

export GITHUB_SHA="$revision"
export PYTHON_DOTENV_DISABLED=1
export OPENAIVEC_THEOREM_REPORT="$evidence/theorems.json"
export OPENAIVEC_TASK_CONFORMANCE="$evidence/tasks.json"
export OPENAIVEC_INTEGRATIONS_CONFORMANCE="$evidence/integrations.json"
export OPENAIVEC_EXECUTION_CONFORMANCE="$evidence/execution.json"
export OPENAIVEC_CONTRACT_CASES="$evidence/cases.json"

(
  cd formal
  toolchain="$(cat lean-toolchain)"
  actual="$(lean --version)"
  printf '%s\n' "$actual"
  [[ "$toolchain" == leanprover/lean4:v* && "$actual" == "Lean (version ${toolchain#leanprover/lean4:v},"* ]]
  lake build OpenAIVec Verify
  lake env lean -DwarningAsError=true Verify.lean
  lake env leanchecker --fresh -v Verify
) 2>&1 | tee "$evidence/lean.log"

uv run --no-sync python -m formal.check_contracts 2>&1 | tee "$evidence/python.log"

python3 - "$evidence/verified-contracts.json" "$revision" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if report["revision"] != sys.argv[2] or not report["requirements"] or not report["passed"]:
    raise SystemExit("Missing or stale comparison evidence for the checked-out revision")
PY
