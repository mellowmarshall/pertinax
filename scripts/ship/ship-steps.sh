#!/usr/bin/env bash
# Pertinax steps for the host ship queue.
#   ship-steps.sh body BODYFILE   require a Closes #N marker and verify the branch is unmerged
#   ship-steps.sh ci              emit playbook-evidence/v1 receipts (including adaptive CI) and run playbook check
#   ship-steps.sh merge PR        squash-merge the gated head: 0 merged, 75 base moved, 76 transient
set -u

body() { # BODYFILE
  local merged
  grep -qiE '(^|[^[:alnum:]_])(close[sd]?|fix(e[sd])?|resolve[sd]?):?[[:space:]]+(([[:alnum:]_.-]+/[[:alnum:]_.-]+)?#[0-9]+|https://github\.com/[^/[:space:]]+/[^/[:space:]]+/issues/[0-9]+)' "${1:?usage: ship-steps.sh body BODYFILE}" ||
    { echo 'the PR body names no issue: write "Closes #N"'; return 1; }
  merged=$(gh pr list -R "${SHIP_QUEUE_GH_REPO:?the host queue gives the GitHub repo}" \
    --head "${SHIP_QUEUE_BRANCH:?the host queue gives the branch}" --state merged \
    --json number -q '.[0].number // empty') ||
    { echo "cannot ask GitHub whether $SHIP_QUEUE_BRANCH already merged"; return 1; }
  [ -z "$merged" ] || { echo "PR #$merged already merged $SHIP_QUEUE_BRANCH: start a new branch for new work"; return 1; }
}

run_suite_lane() {
  local ship_dir="$1" data_root="$2" base_ref="$3"
  shift 3
  local suite
  for suite in "$@"; do
    [ -n "$suite" ] || continue
    runlog --ci-suite "$suite" -- python3 -B "$ship_dir/../playbook/run.py" \
      --suite "$suite" --data-root "$data_root" --base-ref "$base_ref" || return $?
  done
}

ci() {
  local ship_dir data_root base_ref sel_json sel_suites suite
  local cargo_suites=() py_suites=()
  local contracts_started=0
  local t_start_ms t_end_ms wall_ms
  local body_args=()
  # Script-scoped so EXIT/INT/TERM traps can still read them after ci() returns.
  live_pids=()
  evidence_dir="${PLAYBOOK_EVIDENCE_DIR:-.playbook/evidence}"

  ship_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  data_root="${SHIP_QUEUE_DATA_ROOT:-${TMPDIR:-/tmp}/pertinax-ci}"
  base_ref="${PLAYBOOK_BASE:-${SHIP_QUEUE_ONTO:-${SHIP_QUEUE_BASE_REF:-origin/main}}}"
  local run_ns
  run_ns=$(python3 -B -c 'import time; print(time.time_ns())') || return $?
  export PERTINAX_CI_RUN_ID="run-$$-${run_ns}"
  if [ -n "${SHIP_QUEUE_BODYFILE:-}" ] && [ -f "$SHIP_QUEUE_BODYFILE" ]; then
    body_args=(--pr-body "$SHIP_QUEUE_BODYFILE")
  fi

  t_start_ms=$(python3 -B -c 'import time; print(int(time.monotonic() * 1000))')

  sel_json=$(PLAYBOOK_BASE="$base_ref" python3 -B "$ship_dir/ci_select.py") || return $?
  printf 'ci-select: %s\n' "$sel_json"
  sel_suites=$(python3 -B -c 'import json, sys
for s in json.loads(sys.argv[1]).get("suites", []):
    print(s)' "$sel_json") || return $?

  while IFS= read -r suite; do
    case "$suite" in
      rust-tests|e2e-flows|rsi-tests) cargo_suites+=("$suite") ;;
      voice-tests|panel-tests|picker-tests) py_suites+=("$suite") ;;
    esac
  done <<< "$sel_suites"

  # shellcheck disable=SC2329 # invoked via EXIT trap and fail-fast handler
  kill_pids() {
    local p i
    for p in "${live_pids[@]+"${live_pids[@]}"}"; do
      [ -n "$p" ] || continue
      kill -TERM -- "-$p" 2>/dev/null || kill -TERM "$p" 2>/dev/null || true
    done
    i=0
    while [ "$i" -lt 60 ]; do
      local still=0
      for p in "${live_pids[@]+"${live_pids[@]}"}"; do
        [ -n "$p" ] || continue
        if kill -0 -- "-$p" 2>/dev/null || kill -0 "$p" 2>/dev/null; then
          still=1
          break
        fi
      done
      [ "$still" -eq 0 ] && break
      sleep 0.05
      i=$((i + 1))
    done
    for p in "${live_pids[@]+"${live_pids[@]}"}"; do
      [ -n "$p" ] || continue
      kill -KILL -- "-$p" 2>/dev/null || kill -KILL "$p" 2>/dev/null || true
      wait "$p" 2>/dev/null || true
    done
    live_pids=()
    if [ -n "${PERTINAX_CI_RUN_ID:-}" ] && [ -n "${evidence_dir:-}" ] && [ -d "$evidence_dir" ]; then
      rm -f "${evidence_dir}"/.*"${PERTINAX_CI_RUN_ID}"* 2>/dev/null || true
    fi
  }
  trap 'kill_pids' EXIT
  trap 'kill_pids; exit 130' INT
  trap 'kill_pids; exit 143' TERM

  spawn_bg() {
    if command -v setsid >/dev/null 2>&1; then
      setsid "$@" &
    else
      "$@" &
    fi
    live_pids+=("$!")
  }

  start_contracts() {
    contracts_started=1
    spawn_bg python3 -B "$ship_dir/../playbook/run.py" \
      --contracts-only --data-root "$data_root" --base-ref "$base_ref" "${body_args[@]}"
  }

  # Schedule up to 2 parallel lanes so suite spans overlap and Cargo targets never contend.
  if [ "${#cargo_suites[@]}" -gt 0 ]; then
    spawn_bg bash "${BASH_SOURCE[0]}" _lane "$ship_dir" "$data_root" "$base_ref" "${cargo_suites[@]}"
  fi
  if [ "${#py_suites[@]}" -gt 0 ]; then
    spawn_bg bash "${BASH_SOURCE[0]}" _lane "$ship_dir" "$data_root" "$base_ref" "${py_suites[@]}"
  fi
  if [ "${#live_pids[@]}" -lt 2 ]; then
    start_contracts
  fi

  local done_pid="" done_rc=0 fail_rc=0 p
  while [ "${#live_pids[@]}" -gt 0 ]; do
    done_pid=""
    done_rc=0
    wait -n -p done_pid "${live_pids[@]}" || done_rc=$?
    local next_pids=()
    for p in "${live_pids[@]}"; do
      [ "$p" = "$done_pid" ] || next_pids+=("$p")
    done
    live_pids=("${next_pids[@]}")
    if [ "$done_rc" -ne 0 ]; then
      fail_rc="$done_rc"
      kill_pids
      return "$fail_rc"
    fi
    if [ "$contracts_started" -eq 0 ] && [ "${#live_pids[@]}" -lt 2 ]; then
      start_contracts
    fi
  done

  t_end_ms=$(python3 -B -c 'import time; print(int(time.monotonic() * 1000))')
  wall_ms=$(( t_end_ms - t_start_ms ))
  [ "$wall_ms" -lt 1 ] && wall_ms=1

  python3 -B "$ship_dir/../playbook/run.py" \
    --assemble-ci --data-root "$data_root" --base-ref "$base_ref" \
    --selected-json "$sel_json" --wall-ms "$wall_ms" "${body_args[@]}" || return $?

  runlog --ci-suite playbook -- playbook check "${body_args[@]}"
}

merge() { # PR
  local pr="${1:?usage: ship-steps.sh merge PR}" branch head out state rc=0
  local reason="${SHIP_QUEUE_REASON_FILE:-/dev/null}"
  branch=${SHIP_QUEUE_BASE_REF:?the host queue gives the base ref}
  branch=${branch#*/}
  head=$(git ls-remote origin "refs/heads/$branch" 2>/dev/null | cut -f1)
  [ -n "$head" ] || { echo "cannot read origin $branch" | tee "$reason"; return 76; }
  if [ "$head" != "${SHIP_QUEUE_ONTO:?the host queue gives the rebase base}" ]; then
    echo "$branch moved during the gate" | tee "$reason"
    return 75
  fi
  out=$(cd / && gh pr merge "$pr" -R "${SHIP_QUEUE_GH_REPO:?}" --squash \
    --match-head-commit "${SHIP_QUEUE_TIP:?the host queue gives the pushed head}" 2>&1) || rc=$?
  printf '%s\n' "$out"
  [ "$rc" -eq 0 ] && return 0
  case "$out" in
    *"timed out"*|*timeout*|*"HTTP 50"[0-9]*|*"connection reset"*)
      state=$(cd / && gh pr view "$pr" -R "$SHIP_QUEUE_GH_REPO" --json state -q .state 2>/dev/null)
      [ "$state" = MERGED ] && return 0
      echo "gh pr merge failed transiently (exit $rc)" > "$reason"
      return 76 ;;
  esac
  echo "gh pr merge exited $rc: $(printf '%s\n' "$out" | tail -n 1)" > "$reason"
  return "$rc"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  case "${1:-}" in
    body) body "${2:-}" ;;
    ci) ci ;;
    _lane) shift; run_suite_lane "$@" ;;
    merge) merge "${2:-}" ;;
    *) sed -n '2,/^[^#]/{/^#/p;}' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
  esac
fi
