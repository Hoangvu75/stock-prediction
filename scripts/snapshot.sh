#!/usr/bin/env bash
# Keeps the data of this checkout, so that a model trained on it can be rebuilt. Run it after
# `dvc add` and `dvc repro`:
#   scripts/snapshot.sh <file to write the commit to>
#
# The data goes to the DVC remote. Its hashes go into a commit that only a tag points to, so that main
# does not fill up with them. The same code and data always give the same commit, so running this again
# changes nothing.
set -euo pipefail

session=$(python -c '
import pandas as pd
print(pd.read_parquet("data/raw/prices_dnse.parquet", columns=["date"])["date"].max().date())')

git add --update
if ! git diff --cached --quiet; then
  export GIT_AUTHOR_NAME="weekly pipeline" GIT_AUTHOR_EMAIL="pipeline@localhost"
  export GIT_COMMITTER_NAME=$GIT_AUTHOR_NAME GIT_COMMITTER_EMAIL=$GIT_AUTHOR_EMAIL
  # Not the current time, which would give another commit every time
  export GIT_AUTHOR_DATE="$session 00:00 +0000" GIT_COMMITTER_DATE="$session 00:00 +0000"
  git commit --quiet --message "data: prices until $session"
fi
commit=$(git rev-parse HEAD)
tag=data-${session//-/}-${commit:0:7}
git tag --force "$tag" >/dev/null

# In this order: a tag without its data would be of no use. Only what a model is trained on: the news and
# questions in data/moves are not in this checkout
dvc push dvc.yaml data/raw/prices_dnse.parquet.dvc
if [[ -n ${GITHUB_APP_ID:-} ]]; then
  # Only now, because the token lives one hour and a long upload could outlive it
  token_file=$(mktemp)
  trap 'rm -f "$token_file"' EXIT
  stock-prediction push-token --output "$token_file"
  # Git runs the helper, which reads the file: the token is in no argument, URL or configuration
  helper='!f() { if [ "$1" = get ]; then echo username=x-access-token; echo "password=$(cat "$TOKEN_FILE")"; fi; }; f'
  TOKEN_FILE=$token_file GIT_TERMINAL_PROMPT=0 \
    git -c credential.helper= -c credential.helper="$helper" \
    push "${GIT_PUSH_URL:-origin}" "refs/tags/$tag"
else
  git push "${GIT_PUSH_URL:-origin}" "refs/tags/$tag"
fi

printf %s "$commit" >"$1"
echo "$tag is commit $commit"
