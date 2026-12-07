#!/usr/bin/env bash
# True 3-way rebuild: for every file the fork edited since the fork point,
# merge upstream(ee4671584) with strix/master using 9048bad8d as ancestor.
set -u
cd "$(git rev-parse --show-toplevel)"
UP=ee4671584; ANC=9048bad8d; FORK=strix/master
TMP=$(mktemp -d)
clean=0; conflicted=0
: > "$TMP/conflicts.txt"
git diff --name-only "$ANC" "$FORK" | while IFS= read -r f; do
  [ -f "$f" ] || continue
  git cat-file -e "$UP:$f" 2>/dev/null || continue
  git cat-file -e "$ANC:$f" 2>/dev/null || continue
  git show "$UP:$f"   > "$TMP/U" 2>/dev/null || continue
  git show "$ANC:$f"  > "$TMP/A" 2>/dev/null || continue
  git show "$FORK:$f" > "$TMP/B" 2>/dev/null || continue
  if cmp -s "$TMP/A" "$TMP/B"; then continue; fi   # no fork edit
  if cmp -s "$TMP/U" "$TMP/A"; then cp "$TMP/B" "$f"; clean=$((clean+1)); continue; fi  # UP untouched by sync
  git merge-file -q -p "$TMP/U" "$TMP/A" "$TMP/B" > "$TMP/M"
  n=$?
  if [ "$n" -eq 0 ]; then cp "$TMP/M" "$f"; clean=$((clean+1));
  else grep -c '^<<<<<<<' "$TMP/M" > /dev/null; echo "$f" >> "$TMP/conflicts.txt"; cp "$TMP/M" "$f"; conflicted=$((conflicted+1)); fi
done
echo "=== files with conflicts ==="
cat "$TMP/conflicts.txt"
echo "CLEAN=$(grep -c . "$TMP/conflicts.txt" | sed 's/^/C=/' ; true)"
rm -rf "$TMP"
