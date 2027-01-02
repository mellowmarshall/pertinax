#!/usr/bin/env bash
set -euo pipefail

if ! command -v shellcheck >/dev/null 2>&1; then
  echo "shellcheck: not installed on PATH" >&2
  exit 1
fi

files=()
while IFS= read -r -d '' f; do
  [ -f "$f" ] && [ ! -L "$f" ] || continue
  case "$f" in
    *.sh|*.bash)
      files+=("$f")
      ;;
    *.*)
      ;;
    *)
      head_line=$(head -n 1 "$f" 2>/dev/null || true)
      if [[ "$head_line" =~ ^#!.*(/|[[:space:]])(ba|da|k|z)?sh([[:space:]]|$) ]]; then
        files+=("$f")
      fi
      ;;
  esac
done < <(git ls-files -z)

if [ "${#files[@]}" -eq 0 ]; then
  echo "shellcheck: no tracked shell scripts"
  exit 0
fi

shellcheck -x "${files[@]}"
