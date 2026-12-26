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

# In this order: a tag without its data would be of no use
dvc push
git push "${GIT_PUSH_URL:-origin}" "refs/tags/$tag"

printf %s "$commit" >"$1"
echo "$tag is commit $commit"
