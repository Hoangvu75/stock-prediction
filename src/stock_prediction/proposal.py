"""A pull request that asks a person to put a new model version in staging and prod."""

import base64
import logging
import math
import re
import time
from typing import Any

import httpx
import jwt
import mlflow
import pandas as pd

from stock_prediction import registry
from stock_prediction.gate import MAX_SCORE_DROP

logger = logging.getLogger(__name__)

CODE = "Hoangvu75/stock-prediction"
GITOPS = "Hoangvu75/stock-prediction-gitops"
STAGING = "apps/model/environments/staging.yaml"
PROD = "apps/model/environments/prod.yaml"
COMMIT = "mlflow.source.git.commit"
# GitHub wants these on every call, with or without a token
HEADERS = {
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
    "User-Agent": "stock-prediction",
}
HOW = (
    "[How to read this](https://github.com/Hoangvu75/stock-prediction/blob/main/"
    "docs/notes/weekly-pipeline.md#đọc-pull-request) (Vietnamese)"
)
_VERSION = re.compile(r"^version: \d+$", re.M)
_CANARY = re.compile(r"^canary:", re.M)
_PROPOSAL = re.compile(r"model/version-(\d+)$")
# Data hashes, notes, tests and results do not change what the model learned
_SKIP_START = ("dvc.lock", "docs/", "tests/", ".github/")
_SKIP_END = (".dvc", ".md")
_SKIP_NAME = ("metrics.json", "backtest.json")
_SHOWN = 10
REPO = f"/repos/{GITOPS}"
MERGE = (
    "**Merge** and staging checks the version first. Prod follows by itself a few "
    "minutes later, only if it passed."
)


class ProposalError(Exception):
    """GitHub refused a call, or a file is not what this command knows how to change."""


def _call(
    client: httpx.Client, method: str, path: str, *, json: Any = None, params: Any = None
) -> Any:
    try:
        response = client.request(method, path, json=json, params=params)
    except httpx.HTTPError as error:
        raise ProposalError(f"GitHub did not answer ({type(error).__name__})") from None
    if response.is_success:
        return response.json() if response.content else None
    try:
        message = response.json().get("message", "")
    except (ValueError, AttributeError):
        message = ""
    detail = f": {message}" if isinstance(message, str) and message else ""
    raise ProposalError(f"{method} {path} -> {response.status_code}{detail}")


def _run(version: int) -> mlflow.entities.Run:
    client = mlflow.MlflowClient()
    run_id = client.get_model_version(registry.MODEL_NAME, str(version)).run_id
    if run_id is None:
        raise ProposalError(f"version {version} has no run")
    return client.get_run(run_id)


def _number(value: float | None, spec: str) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return format(value, spec)


def _top(predictions: pd.DataFrame) -> str:
    # Highest first; a tie keeps the order of the symbol, which a reader can check
    ordered = predictions.sort_values(["prediction", "symbol"], ascending=[False, True])
    return ", ".join(ordered["symbol"].head(5).astype(str))


def _changed(files: list[str] | None) -> str:
    if files is None:
        return "Could not compare the code."
    kept = [
        name
        for name in files
        if not name.startswith(_SKIP_START)
        and not name.endswith(_SKIP_END)
        and name not in _SKIP_NAME
    ]
    if not kept:
        return "Only the prices it learned from. The code is the same."
    # uv.lock and params.yaml would otherwise hide behind the files in src/
    kept = [name for name in kept if not name.startswith("src/")] + [
        name for name in kept if name.startswith("src/")
    ]
    lines = [f"- `{name}`" for name in kept[:_SHOWN]]
    if len(kept) > _SHOWN:
        lines.append(f"- and {len(kept) - _SHOWN} more")
    return "\n".join(lines)


def _better(champion: int, version: int, old: float | None, new: float | None) -> str:
    if old is None or new is None or math.isnan(old) or math.isnan(new):
        return "One of the scores is missing, so they do not say which one is better."
    gap = abs(new - old)
    if gap <= MAX_SCORE_DROP:
        return (
            f"The scores differ by {gap:.4f}. Up to {MAX_SCORE_DROP:.3f} is noise, "
            "so they do not say which one is better."
        )
    winner = version if new > old else champion
    return (
        f"Version {winner} ranks the stocks better. "
        "A difference this large should have a reason: look at what changed."
    )


# Of 59 pairs of models a week apart, the median rank correlation is 0.98; about one pair in
# six is under 0.9, and about one in twenty is under 0.8.
_NEARLY = 0.9
_PARTLY = 0.8


def _agree(champion: int, version: int, old: pd.DataFrame, new: pd.DataFrame) -> str:
    left = old.set_index("symbol")["prediction"]
    right = new.set_index("symbol")["prediction"]
    aligned = pd.concat([left, right], axis=1, keys=["champion", "version"]).dropna()
    if aligned["champion"].equals(aligned["version"]):
        return (
            f"Every prediction is the same. This is version {champion} again, "
            "so merging it changes nothing."
        )
    if aligned["champion"].nunique() < 2 or aligned["version"].nunique() < 2:
        same = champion if aligned["champion"].nunique() < 2 else version
        return f"The rankings cannot be compared: every prediction of version {same} is the same."
    corr = float(aligned["champion"].rank().corr(aligned["version"].rank()))
    score, count = f"{corr:.2f}", len(aligned)
    if corr >= _NEARLY:
        return f"They rank the {count} stocks almost alike ({score} of 1)."
    if corr >= _PARTLY:
        return f"They rank the {count} stocks partly alike ({score} of 1)."
    return (
        f"They rank the {count} stocks differently ({score} of 1). Models one week apart "
        "are rarely this far apart, so find out why before you merge."
    )


def review(version: int, latest: pd.DataFrame) -> str:
    """The pull request text, for a reader who is new to machine learning."""
    champion = registry.champion_or_none()
    session = latest["date"].max()
    versions = [version] if champion is None else [champion, version]
    runs = {number: _run(number) for number in versions}
    predicted = {number: registry.predict_with(number, latest) for number in versions}
    opening = f"Version {version} passed the gate."
    if champion is not None:
        opening += f" Version {champion} is the champion now."
    else:
        opening += " There is no champion yet."
    rows = [
        ("Learned until", [runs[n].data.params.get("train_end", "-") for n in versions]),
        (
            "rank_ic: how well it ranks the stocks, higher is better",
            [_number(runs[n].data.metrics.get("rank_ic"), ".4f") for n in versions],
        ),
        (
            "mae: how far off it is on average, lower is better",
            [_number(runs[n].data.metrics.get("mae"), ".2%") for n in versions],
        ),
        (f"Top 5 on {pd.Timestamp(session).date()}", [_top(predicted[n]) for n in versions]),
    ]
    table = "\n".join(
        [
            "| | " + " | ".join(f"Version {n}" for n in versions) + " |",
            "| --- | " + " | ".join("---" for _ in versions) + " |",
            *[f"| {label} | " + " | ".join(cells) + " |" for label, cells in rows],
        ]
    )
    parts = [opening, table]
    if champion is not None:
        old = runs[champion].data.tags.get(COMMIT)
        new = runs[version].data.tags.get(COMMIT)
        same = bool(old and new and old == new)
        if same:
            body = "Nothing. Both versions learned from the same data with the same code."
        else:
            body = _changed(changed_files(old, new) if old and new else None)
        change = "**What changed?**\n" + (f"\n{body}" if body.startswith("- ") else body)
        if old and new and not same:
            change += f"\n\n[See every change](https://github.com/{CODE}/compare/{old}...{new})"
        parts += [
            "**Is it better?** "
            + _better(
                champion,
                version,
                runs[champion].data.metrics.get("rank_ic"),
                runs[version].data.metrics.get("rank_ic"),
            ),
            "**Do they agree?** "
            + _agree(champion, version, predicted[champion], predicted[version]),
            change,
            f"{MERGE} **Close** and version {champion} stays.",
        ]
    else:
        parts.append(MERGE)
    parts.append(HOW)
    return "\n\n".join(parts) + "\n"


def changed_files(
    old: str, new: str, transport: httpx.BaseTransport | None = None
) -> list[str] | None:
    """Names of the files that differ between two commits of the public training repository."""
    names: set[str] = set()
    try:
        with httpx.Client(timeout=10, headers=HEADERS, transport=transport) as client:
            # A...B lists only what B has since the common ancestor, so ask both ways
            for left, right in ((old, new), (new, old)):
                url = f"https://api.github.com/repos/{CODE}/compare/{left}...{right}"
                response = client.get(url)
                response.raise_for_status()
                names.update(item["filename"] for item in response.json()["files"])
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
        logger.warning("could not compare %s...%s (%s)", old, new, type(error).__name__)
        return None
    return sorted(names)


def _installation_token(
    repository: str,
    permissions: dict[str, str],
    app_id: str,
    private_key: str,
    transport: httpx.BaseTransport | None,
) -> str:
    """A token of one hour for this repository only, with exactly these permissions."""
    now = int(time.time())
    try:
        assertion = jwt.encode(
            {"iss": app_id, "iat": now - 60, "exp": now + 540}, private_key, algorithm="RS256"
        )
    except Exception:
        # The key must not appear in the error, and PyJWT sometimes quotes what it was given
        raise ProposalError("the GitHub App key could not sign the request") from None
    headers = {**HEADERS, "Authorization": f"Bearer {assertion}"}
    with httpx.Client(
        base_url="https://api.github.com", timeout=30, headers=headers, transport=transport
    ) as app:
        installation_id = _call(app, "GET", f"/repos/{repository}/installation")["id"]
        grant = {"repositories": [repository.split("/")[1]], "permissions": permissions}
        granted = _call(
            app, "POST", f"/app/installations/{installation_id}/access_tokens", json=grant
        )
    return str(granted["token"])


def sign_in(
    app_id: str, private_key: str, transport: httpx.BaseTransport | None = None
) -> httpx.Client:
    """A GitHub client that acts as the App installed on the GitOps repository."""
    permissions = {"contents": "write", "pull_requests": "write"}
    token = _installation_token(GITOPS, permissions, app_id, private_key, transport)
    return httpx.Client(
        base_url="https://api.github.com",
        timeout=30,
        headers={**HEADERS, "Authorization": f"Bearer {token}"},
        transport=transport,
    )


def push_token(app_id: str, private_key: str, transport: httpx.BaseTransport | None = None) -> str:
    """A token that may push to the training repository, and nothing else."""
    return _installation_token(CODE, {"contents": "write"}, app_id, private_key, transport)


def _file(github: httpx.Client, path: str, ref: str) -> str:
    body = _call(github, "GET", f"{REPO}/contents/{path}", params={"ref": ref})
    return base64.b64decode(body["content"]).decode()


def _replace(text: str, version: int, path: str) -> str:
    matches = _VERSION.findall(text)
    if len(matches) != 1:
        raise ProposalError(f"{path} has {len(matches)} version lines")
    return _VERSION.sub(f"version: {version}", text)


def _open_pulls(github: httpx.Client) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    page = 1
    while True:
        query = {"state": "open", "per_page": "100", "page": str(page)}
        chunk = _call(github, "GET", f"{REPO}/pulls", params=query)
        for pull in chunk:
            repo = pull["head"]["repo"]
            if repo is not None and repo["full_name"] == GITOPS:
                found.append(pull)
        if len(chunk) < 100:
            return found
        page += 1


def _files_with(github: httpx.Client, version: int, main_sha: str) -> tuple[dict[str, str], str]:
    current = {path: _file(github, path, main_sha) for path in (STAGING, PROD)}
    rewritten = {path: _replace(text, version, path) for path, text in current.items()}
    changed = {path: text for path, text in rewritten.items() if text != current[path]}
    return changed, current[PROD]


def _commit(github: httpx.Client, files: dict[str, str], message: str, main_sha: str) -> str:
    tree_sha = _call(github, "GET", f"{REPO}/git/commits/{main_sha}")["tree"]["sha"]
    entries = [
        {"path": path, "mode": "100644", "type": "blob", "content": text}
        for path, text in files.items()
    ]
    tree = _call(github, "POST", f"{REPO}/git/trees", json={"base_tree": tree_sha, "tree": entries})
    payload = {"message": message, "tree": tree["sha"], "parents": [main_sha]}
    created = _call(github, "POST", f"{REPO}/git/commits", json=payload)
    return str(created["sha"])


def _point_branch(github: httpx.Client, branch: str, sha: str) -> None:
    wanted = f"refs/heads/{branch}"
    refs = _call(github, "GET", f"{REPO}/git/matching-refs/heads/{branch}")
    if any(item["ref"] == wanted for item in refs):
        _call(github, "PATCH", f"{REPO}/git/refs/heads/{branch}", json={"sha": sha, "force": True})
    else:
        _call(github, "POST", f"{REPO}/git/refs", json={"ref": wanted, "sha": sha})


def _open_or_update(
    github: httpx.Client, pulls: list[dict[str, Any]], branch: str, title: str, body: str
) -> tuple[int, str]:
    for pull in pulls:
        if pull["head"]["ref"] == branch:
            number = int(pull["number"])
            saved = _call(
                github, "PATCH", f"{REPO}/pulls/{number}", json={"title": title, "body": body}
            )
            return number, str(saved["html_url"])
    pull = {"title": title, "body": body, "head": branch, "base": "main"}
    created = _call(github, "POST", f"{REPO}/pulls", json=pull)
    return int(created["number"]), str(created["html_url"])


def _close_older(
    github: httpx.Client, pulls: list[dict[str, Any]], version: int, keep: int
) -> None:
    for pull in pulls:
        ref, number = pull["head"]["ref"], int(pull["number"])
        match = _PROPOSAL.fullmatch(ref)
        if (
            match is None
            or pull["user"]["type"] != "Bot"
            or int(match.group(1)) >= version
            or number == keep
        ):
            continue
        note = {"body": f"Replaced by #{keep}, which has a newer version."}
        _call(github, "POST", f"{REPO}/issues/{number}/comments", json=note)
        _call(github, "PATCH", f"{REPO}/pulls/{number}", json={"state": "closed"})
        _call(github, "DELETE", f"{REPO}/git/refs/heads/{ref}")


def propose(github: httpx.Client, version: int, body: str) -> str | None:
    """Open or refresh the pull request for this version. None if both files already have it."""
    main_sha = _call(github, "GET", f"{REPO}/git/ref/heads/main")["object"]["sha"]
    files, prod = _files_with(github, version, main_sha)
    if not files:
        return None
    title = f"model: version {version} to staging and prod"
    if _CANARY.search(prod):
        body = body.rstrip() + "\n\nA canary is running in prod. Merging this leaves it there.\n"
    _point_branch(github, f"model/version-{version}", _commit(github, files, title, main_sha))
    pulls = _open_pulls(github)
    number, url = _open_or_update(github, pulls, f"model/version-{version}", title, body)
    _close_older(github, pulls, version, number)
    return url
