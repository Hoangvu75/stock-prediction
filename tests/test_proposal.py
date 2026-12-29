import base64
import json
import logging
import re
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
import jwt
import mlflow
import pandas as pd
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from stock_prediction import cli, proposal, registry
from stock_prediction.features import FEATURES
from stock_prediction.models import LightGbmModel
from tests.conftest import DAYS, pass_gate, register_lightgbm

GITOPS = "Hoangvu75/stock-prediction-gitops"
CODE = "Hoangvu75/stock-prediction"
# One App has one installation, but two numbers show which repository was asked for
INSTALLATIONS = {GITOPS: 99, CODE: 98}
STAGING = "apps/model/environments/staging.yaml"
PROD = "apps/model/environments/prod.yaml"
COMMIT = "mlflow.source.git.commit"
UNIVERSE = """\
index: TEST
size: 3
base:
  effective_from: 2025-01-01
  symbols: [AAA, BBB, CCC]
"""
FORMER = """\
index: TEST
size: 2
base:
  effective_from: 2025-01-01
  symbols: [AAA, BBB]
changes:
  - effective_from: 2026-01-02
    add: [CCC]
    remove: [BBB]
"""

STAGING_YAML = """\
# Staging reads this file.
version: 5
#   version: 9
"""

PROD_YAML = """\
# Prod reads this file.
version: 5
canary:
  version: 7
  traffic: 10
# canary:
#   version: 8
"""

PROD_COMMENTED = """\
# Prod reads this file.
version: 5
# canary:
#   version: 7
#   traffic: 10
"""


class FakeGitHub:
    """Enough of the GitHub API that a test can read the repository afterwards."""

    def __init__(self) -> None:
        self.files = {STAGING: STAGING_YAML, PROD: PROD_YAML, "README.md": "gitops\n"}
        self.trees: dict[str, dict[str, str]] = {}
        self.commits: dict[str, dict[str, Any]] = {}
        self.refs: dict[str, str] = {}
        self.pulls: dict[int, dict[str, Any]] = {}
        self.comments: dict[int, list[str]] = {}
        self.next_pull = 1
        self.next_sha = 1
        self.installation = "installation-token-for-tests"
        self.grants: list[dict[str, Any]] = []
        self.public_key = ""
        self.fail: dict[str, tuple[int, str]] = {}
        main = self._commit(self.files, None, "start")
        self.refs["heads/main"] = main

    def _sha(self) -> str:
        sha = f"{self.next_sha:040x}"
        self.next_sha += 1
        return sha

    def _commit(self, files: dict[str, str], parent: str | None, message: str) -> str:
        tree = self._sha()
        sha = self._sha()
        self.trees[tree] = dict(files)
        self.commits[sha] = {
            "sha": sha,
            "tree": {"sha": tree},
            "parents": [] if parent is None else [{"sha": parent}],
            "message": message,
            "files": dict(files),
        }
        return sha

    def files_on(self, ref: str) -> dict[str, str]:
        return dict(self.commits[self.refs[ref]]["files"])

    def move_main(self, extra: dict[str, str]) -> None:
        files = self.files_on("heads/main") | extra
        self.refs["heads/main"] = self._commit(files, self.refs["heads/main"], "later")

    def add_pull(
        self,
        branch: str,
        *,
        kind: str = "Bot",
        repo: str = GITOPS,
        title: str = "old",
    ) -> int:
        if f"heads/{branch}" not in self.refs:
            self.refs[f"heads/{branch}"] = self.refs["heads/main"]
        number = self.next_pull
        self.next_pull += 1
        self.pulls[number] = {
            "number": number,
            "title": title,
            "body": "",
            "state": "open",
            "html_url": f"https://github.com/{GITOPS}/pull/{number}",
            "user": {"login": "bot" if kind == "Bot" else "person", "type": kind},
            "head": {"ref": branch, "repo": {"full_name": repo}},
            "base": {"ref": "main"},
        }
        self.comments[number] = []
        return number

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        key = f"{request.method} {path}"
        if key in self.fail:
            status, message = self.fail[key]
            return httpx.Response(status, json={"message": message, "documentation_url": "x"})
        for repository, number in INSTALLATIONS.items():
            if path == f"/repos/{repository}/installation" and request.method == "GET":
                return self._installation(request, number)
        if path.startswith("/app/installations/") and request.method == "POST":
            return self._token(request)
        if path.startswith(f"/repos/{CODE}/compare/") and request.method == "GET":
            return httpx.Response(200, json={"files": [{"filename": "src/a.py"}]})
        if not self._authorised(request):
            return httpx.Response(401, json={"message": "Bad credentials"})
        return self._gitops(request)

    def _authorised(self, request: httpx.Request) -> bool:
        header = request.headers.get("Authorization")
        return bool(header == f"Bearer {self.installation}")

    def _installation(self, request: httpx.Request, number: int) -> httpx.Response:
        header = request.headers.get("Authorization", "")
        token = header.removeprefix("Bearer ")
        jwt.decode(token, self.public_key, algorithms=["RS256"])
        return httpx.Response(200, json={"id": number})

    def _token(self, request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        number = int(request.url.path.split("/")[3])
        names = [name.split("/")[1] for name, known in INSTALLATIONS.items() if known == number]
        assert payload["repositories"] == names
        self.grants.append(payload)
        return httpx.Response(201, json={"token": self.installation})

    def _gitops(self, request: httpx.Request) -> httpx.Response:
        path, method = request.url.path, request.method
        query = parse_qs(urlparse(str(request.url)).query)
        if path == f"/repos/{GITOPS}/git/ref/heads/main" and method == "GET":
            return self._ref("heads/main")
        match = re.fullmatch(rf"/repos/{GITOPS}/git/matching-refs/heads/(.+)", path)
        if match and method == "GET":
            prefix = match.group(1)
            found = [
                {"ref": f"refs/{ref}", "object": {"sha": sha}}
                for ref, sha in self.refs.items()
                if ref.startswith("heads/") and ref.removeprefix("heads/").startswith(prefix)
            ]
            return httpx.Response(200, json=found)
        match = re.fullmatch(rf"/repos/{GITOPS}/git/commits/([0-9a-f]+)", path)
        if match and method == "GET":
            commit = self.commits.get(match.group(1))
            if commit is None:
                return httpx.Response(404, json={"message": "Not Found"})
            return httpx.Response(200, json={"sha": commit["sha"], "tree": commit["tree"]})
        match = re.fullmatch(rf"/repos/{GITOPS}/contents/(.+)", path)
        if match and method == "GET":
            ref = query.get("ref", ["main"])[0]
            sha = self.refs.get(f"heads/{ref}", ref)
            files = self.commits[sha]["files"]
            name = match.group(1)
            if name not in files:
                return httpx.Response(404, json={"message": "Not Found"})
            content = base64.b64encode(files[name].encode()).decode()
            return httpx.Response(200, json={"content": content, "encoding": "base64"})
        if path == f"/repos/{GITOPS}/git/trees" and method == "POST":
            payload = json.loads(request.content)
            files = dict(self.trees[payload["base_tree"]])
            for entry in payload["tree"]:
                files[entry["path"]] = entry["content"]
            sha = self._sha()
            self.trees[sha] = files
            return httpx.Response(201, json={"sha": sha})
        if path == f"/repos/{GITOPS}/git/commits" and method == "POST":
            payload = json.loads(request.content)
            sha = self._sha()
            files = dict(self.trees[payload["tree"]])
            self.commits[sha] = {
                "sha": sha,
                "tree": {"sha": payload["tree"]},
                "parents": [{"sha": parent} for parent in payload["parents"]],
                "message": payload["message"],
                "files": files,
            }
            # trees created above are stored; commit reuses that tree sha
            self.trees[payload["tree"]] = files
            return httpx.Response(201, json={"sha": sha, "tree": {"sha": payload["tree"]}})
        if path == f"/repos/{GITOPS}/git/refs" and method == "POST":
            payload = json.loads(request.content)
            ref = payload["ref"].removeprefix("refs/")
            if ref in self.refs:
                return httpx.Response(422, json={"message": "Reference already exists"})
            self.refs[ref] = payload["sha"]
            return httpx.Response(
                201, json={"ref": payload["ref"], "object": {"sha": payload["sha"]}}
            )
        match = re.fullmatch(rf"/repos/{GITOPS}/git/refs/heads/(.+)", path)
        if match and method == "PATCH":
            payload = json.loads(request.content)
            # Every proposal starts from main again, so it is never a fast forward of the one before
            if not payload.get("force"):
                return httpx.Response(422, json={"message": "Update is not a fast forward"})
            self.refs[f"heads/{match.group(1)}"] = payload["sha"]
            return httpx.Response(200, json={"object": {"sha": payload["sha"]}})
        if match and method == "DELETE":
            self.refs.pop(f"heads/{match.group(1)}", None)
            return httpx.Response(204)
        if path == f"/repos/{GITOPS}/pulls" and method == "GET":
            return self._list_pulls(query)
        if path == f"/repos/{GITOPS}/pulls" and method == "POST":
            payload = json.loads(request.content)
            number = self.add_pull(payload["head"], title=payload["title"])
            self.pulls[number]["body"] = payload["body"]
            self.pulls[number]["base"] = {"ref": payload["base"]}
            return httpx.Response(201, json=self.pulls[number])
        match = re.fullmatch(rf"/repos/{GITOPS}/pulls/(\d+)", path)
        if match and method == "PATCH":
            pull = self.pulls[int(match.group(1))]
            payload = json.loads(request.content)
            pull.update({key: payload[key] for key in payload})
            return httpx.Response(200, json=pull)
        match = re.fullmatch(rf"/repos/{GITOPS}/issues/(\d+)/comments", path)
        if match and method == "POST":
            payload = json.loads(request.content)
            self.comments[int(match.group(1))].append(payload["body"])
            return httpx.Response(201, json={"body": payload["body"]})
        return httpx.Response(404, json={"message": f"no route {method} {path}"})

    def _ref(self, ref: str) -> httpx.Response:
        sha = self.refs.get(ref)
        if sha is None:
            return httpx.Response(404, json={"message": "Not Found"})
        return httpx.Response(200, json={"ref": f"refs/{ref}", "object": {"sha": sha}})

    def _list_pulls(self, query: dict[str, list[str]]) -> httpx.Response:
        page = int(query.get("page", ["1"])[0])
        size = int(query.get("per_page", ["30"])[0])
        opened = [pull for pull in self.pulls.values() if pull["state"] == "open"]
        start = (page - 1) * size
        chunk = opened[start : start + size]
        headers = {}
        if start + size < len(opened):
            nxt = (
                f"https://api.github.com/repos/{GITOPS}/pulls"
                f"?state=open&per_page={size}&page={page + 1}"
            )
            headers["Link"] = f'<{nxt}>; rel="next"'
        return httpx.Response(200, json=chunk, headers=headers)


@pytest.fixture
def fake() -> FakeGitHub:
    return FakeGitHub()


@pytest.fixture
def github(fake: FakeGitHub) -> httpx.Client:
    return httpx.Client(
        transport=httpx.MockTransport(fake.handle),
        base_url="https://api.github.com",
        headers={**proposal.HEADERS, "Authorization": f"Bearer {fake.installation}"},
    )


def keys() -> tuple[str, str]:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()
    public = (
        key.public_key()
        .public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
        .decode()
    )
    return private, public


def latest(data: pd.DataFrame) -> pd.DataFrame:
    return data.loc[data["date"] == DAYS[-1]].reset_index(drop=True)


def tag_commit(version: int, commit: str) -> None:
    client = mlflow.MlflowClient()
    run_id = client.get_model_version(registry.MODEL_NAME, str(version)).run_id
    assert run_id is not None
    client.set_tag(run_id, COMMIT, commit)


def set_metric(version: int, name: str, value: float) -> None:
    client = mlflow.MlflowClient()
    run_id = client.get_model_version(registry.MODEL_NAME, str(version)).run_id
    assert run_id is not None
    client.log_metric(run_id, name, value)


def other_lightgbm(data: pd.DataFrame) -> int:
    from functools import partial

    return registry.train_and_register(
        data, [], "lightgbm", partial(LightGbmModel, n_estimators=20, num_leaves=8)
    )


def test_both_files_change_in_one_commit_and_main_stays(
    fake: FakeGitHub, github: httpx.Client
) -> None:
    before_main = fake.refs["heads/main"]
    before = fake.files_on("heads/main")
    fake.refs["heads/model/version-80"] = before_main

    url = proposal.propose(github, 8, "please review")

    assert url == f"https://github.com/{GITOPS}/pull/1"
    assert fake.refs["heads/main"] == before_main
    after = fake.files_on("heads/model/version-8")
    assert after[STAGING] == before[STAGING].replace("version: 5\n", "version: 8\n", 1)
    assert after[PROD] == before[PROD].replace("version: 5\n", "version: 8\n", 1)
    assert "  version: 7\n" in after[PROD]
    assert "#   version: 8\n" in after[PROD]
    assert after["README.md"] == before["README.md"]
    commit = fake.commits[fake.refs["heads/model/version-8"]]
    assert commit["parents"] == [{"sha": before_main}]
    assert commit["message"] == "model: version 8 to staging and prod"
    assert fake.pulls[1]["title"] == "model: version 8 to staging and prod"
    assert "A canary is running in prod. Merging this leaves it there." in fake.pulls[1]["body"]
    assert fake.pulls[1]["base"] == {"ref": "main"}
    assert fake.refs["heads/model/version-80"] == before_main


def test_commented_canary_is_left_alone(fake: FakeGitHub, github: httpx.Client) -> None:
    fake.files_on("heads/main")
    files = fake.commits[fake.refs["heads/main"]]["files"]
    files[PROD] = PROD_COMMENTED
    fake.trees[fake.commits[fake.refs["heads/main"]]["tree"]["sha"]][PROD] = PROD_COMMENTED

    proposal.propose(github, 8, "please review")

    after = fake.files_on("heads/model/version-8")
    assert after[PROD] == PROD_COMMENTED.replace("version: 5\n", "version: 8\n", 1)
    assert "A canary is running" not in fake.pulls[1]["body"]


def test_a_second_run_keeps_one_pull_request(fake: FakeGitHub, github: httpx.Client) -> None:
    proposal.propose(github, 8, "first")
    fake.move_main({"NOTES": "moved\n"})

    url = proposal.propose(github, 8, "second")

    opened = [pull for pull in fake.pulls.values() if pull["state"] == "open"]
    assert len(opened) == 1
    assert url == opened[0]["html_url"]
    assert opened[0]["body"] == (
        "second\n\nA canary is running in prod. Merging this leaves it there.\n"
    )
    commit = fake.commits[fake.refs["heads/model/version-8"]]
    assert commit["parents"] == [{"sha": fake.refs["heads/main"]}]
    assert fake.files_on("heads/model/version-8")["NOTES"] == "moved\n"
    assert fake.files_on("heads/main")[STAGING].startswith("# Staging")
    assert "version: 5\n" in fake.files_on("heads/main")[STAGING]


def test_an_older_bot_pull_request_is_replaced(fake: FakeGitHub, github: httpx.Client) -> None:
    older = fake.add_pull("model/version-6")
    person = fake.add_pull("model/version-4", kind="User")
    newer = fake.add_pull("model/version-9")
    other = fake.add_pull("docs/readme")
    fork = fake.add_pull("model/version-3", repo="someone/fork")

    proposal.propose(github, 8, "please review")

    assert fake.pulls[older]["state"] == "closed"
    assert fake.comments[older] == ["Replaced by #6, which has a newer version."]
    assert "heads/model/version-6" not in fake.refs
    for number in (person, newer, other, fork):
        assert fake.pulls[number]["state"] == "open"
        assert fake.comments[number] == []
    assert "heads/model/version-4" in fake.refs
    assert "heads/model/version-9" in fake.refs
    assert "heads/docs/readme" in fake.refs


def test_already_proposed_versions_open_nothing(fake: FakeGitHub, github: httpx.Client) -> None:
    files = fake.commits[fake.refs["heads/main"]]["files"]
    tree = fake.commits[fake.refs["heads/main"]]["tree"]["sha"]
    files[STAGING] = files[STAGING].replace("version: 5\n", "version: 8\n", 1)
    files[PROD] = files[PROD].replace("version: 5\n", "version: 8\n", 1)
    fake.trees[tree][STAGING] = files[STAGING]
    fake.trees[tree][PROD] = files[PROD]

    assert proposal.propose(github, 8, "please review") is None
    assert fake.pulls == {}
    assert "heads/model/version-8" not in fake.refs


def test_only_prod_changes_when_staging_already_has_the_version(
    fake: FakeGitHub, github: httpx.Client
) -> None:
    files = fake.commits[fake.refs["heads/main"]]["files"]
    tree = fake.commits[fake.refs["heads/main"]]["tree"]["sha"]
    files[STAGING] = files[STAGING].replace("version: 5\n", "version: 8\n", 1)
    fake.trees[tree][STAGING] = files[STAGING]
    before_prod = files[PROD]

    proposal.propose(github, 8, "please review")

    after = fake.files_on("heads/model/version-8")
    main = fake.files_on("heads/main")
    assert after[STAGING] == main[STAGING]
    assert after[PROD] == before_prod.replace("version: 5\n", "version: 8\n", 1)
    assert after[PROD] != main[PROD]


@pytest.mark.parametrize(
    "text",
    ["# no version\n", "version: 5\nversion: 6\n"],
)
def test_a_file_without_exactly_one_version_line_opens_nothing(
    fake: FakeGitHub, github: httpx.Client, text: str
) -> None:
    files = fake.commits[fake.refs["heads/main"]]["files"]
    tree = fake.commits[fake.refs["heads/main"]]["tree"]["sha"]
    files[STAGING] = text
    fake.trees[tree][STAGING] = text

    with pytest.raises(proposal.ProposalError, match=STAGING):
        proposal.propose(github, 8, "please review")

    assert "heads/model/version-8" not in fake.refs
    assert fake.pulls == {}


def test_the_app_token_is_used_and_secrets_stay_out_of_errors(fake: FakeGitHub) -> None:
    private, public = keys()
    fake.public_key = public
    transport = httpx.MockTransport(fake.handle)

    client = proposal.sign_in("123", private, transport)
    try:
        assert client.headers["Authorization"] == f"Bearer {fake.installation}"
        assert client.headers["User-Agent"] == "stock-prediction"
        proposal.propose(client, 8, "please review")
    finally:
        client.close()
    assert fake.files_on("heads/model/version-8")[STAGING].count("version: 8") == 1

    fake.fail[f"GET /repos/{GITOPS}/installation"] = (401, "Bad credentials")
    with pytest.raises(proposal.ProposalError, match="401") as denied:
        proposal.sign_in("123", private, transport)
    message = str(denied.value)
    assert private not in message
    assert fake.installation not in message
    assert "BEGIN" not in message

    fake.fail.clear()
    fake.fail["POST /app/installations/99/access_tokens"] = (404, "Not Found")
    with pytest.raises(proposal.ProposalError, match="404") as missing:
        proposal.sign_in("123", private, transport)
    message = str(missing.value)
    assert private not in message
    assert fake.installation not in message

    with pytest.raises(proposal.ProposalError) as broken:
        proposal.sign_in("123", "a broken key", transport)
    assert "a broken key" not in str(broken.value)


def test_each_token_is_for_one_repository_with_only_its_permissions(fake: FakeGitHub) -> None:
    private, fake.public_key = keys()
    transport = httpx.MockTransport(fake.handle)

    assert proposal.push_token("123", private, transport) == fake.installation
    proposal.sign_in("123", private, transport).close()

    assert fake.grants == [
        {"repositories": ["stock-prediction"], "permissions": {"contents": "write"}},
        {
            "repositories": ["stock-prediction-gitops"],
            "permissions": {"contents": "write", "pull_requests": "write"},
        },
    ]


@pytest.mark.parametrize(
    "call", [f"GET /repos/{CODE}/installation", "POST /app/installations/98/access_tokens"]
)
def test_a_refused_push_token_keeps_secrets_out_of_the_error(fake: FakeGitHub, call: str) -> None:
    private, fake.public_key = keys()
    fake.fail[call] = (403, "Forbidden")
    signed: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        signed.append(request.headers["Authorization"].removeprefix("Bearer "))
        return fake.handle(request)

    with pytest.raises(proposal.ProposalError, match="403: Forbidden") as refused:
        proposal.push_token("123", private, httpx.MockTransport(handle))

    message = str(refused.value)
    assert signed
    for secret in (private, "BEGIN", fake.installation, *signed):
        assert secret not in message


def test_a_broken_key_stays_out_of_the_push_token_error() -> None:
    with pytest.raises(proposal.ProposalError) as broken:
        proposal.push_token("123", "a broken key")
    assert "a broken key" not in str(broken.value)


def test_changed_files_returns_names_or_none_on_trouble(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def ok(request: httpx.Request) -> httpx.Response:
        assert "Authorization" not in request.headers
        return httpx.Response(
            200, json={"files": [{"filename": "src/a.py"}, {"filename": "dvc.lock"}]}
        )

    names = proposal.changed_files("aaa", "bbb", httpx.MockTransport(ok))
    assert names == ["dvc.lock", "src/a.py"]

    def refuse(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"message": "no"})

    caplog.set_level(logging.WARNING)
    assert proposal.changed_files("aaa", "bbb", httpx.MockTransport(refuse)) is None
    assert "could not compare" in caplog.text

    def odd(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"files": "nope"})

    assert proposal.changed_files("aaa", "bbb", httpx.MockTransport(odd)) is None

    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("slow", request=request)

    assert proposal.changed_files("aaa", "bbb", httpx.MockTransport(slow)) is None


def test_changed_files_unions_both_directions() -> None:
    def differ(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/compare/aaa...bbb"):
            files = [{"filename": "src/new.py"}, {"filename": "shared.py"}]
        elif path.endswith("/compare/bbb...aaa"):
            files = [{"filename": "src/old.py"}, {"filename": "shared.py"}]
        else:
            return httpx.Response(404, json={"message": "Not Found"})
        return httpx.Response(200, json={"files": files})

    names = proposal.changed_files("aaa", "bbb", httpx.MockTransport(differ))
    assert names == ["shared.py", "src/new.py", "src/old.py"]

    def one_way(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/compare/aaa...bbb"):
            return httpx.Response(200, json={"files": [{"filename": "src/new.py"}]})
        return httpx.Response(500, json={"message": "no"})

    assert proposal.changed_files("aaa", "bbb", httpx.MockTransport(one_way)) is None


@pytest.mark.usefixtures("code_state")
def test_review_compares_the_champion_with_the_new_version(
    data: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    champion = register_lightgbm(data)
    version = other_lightgbm(data)
    registry.promote(champion, skip_gate=True)
    tag_commit(champion, "aaa111")
    tag_commit(version, "bbb222")
    set_metric(champion, "rank_ic", 0.0417)
    set_metric(version, "rank_ic", 0.0398)
    set_metric(champion, "mae", 0.021)
    set_metric(version, "mae", 0.0195)
    monkeypatch.setattr(
        proposal,
        "changed_files",
        lambda *_args, **_kwargs: [
            "dvc.lock",
            "data/prices.dvc",
            "docs/a.md",
            "metrics.json",
            "backtest.json",
        ],
    )

    text = proposal.review(version, latest(data))

    opening = f"Version {version} passed the gate. Version {champion} is the champion now."
    assert opening in text
    assert f"| | Version {champion} | Version {version} |" in text
    assert "rank_ic: how well it ranks the stocks, higher is better" in text
    assert "mae: how far off it is on average, lower is better" in text
    assert "0.0417" in text and "0.0398" in text
    assert "2.10%" in text and "1.95%" in text
    assert f"Top 5 on {DAYS[-1].date()}" in text
    assert "The scores differ by 0.0019. Up to 0.005 is noise" in text
    assert "They rank the 3 stocks" in text
    assert "Only the prices it learned from. The code is the same." in text
    assert f"[See every change](https://github.com/{CODE}/compare/aaa111...bbb222)" in text
    assert f"**Close** and version {champion} stays." in text
    assert text.rstrip().endswith(
        "[How to read this](https://github.com/Hoangvu75/stock-prediction/blob/main/"
        "docs/notes/weekly-pipeline.md#đọc-pull-request) (Vietnamese)"
    )


@pytest.mark.usefixtures("code_state")
def test_review_says_when_the_scores_are_not_noise(
    data: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    champion = register_lightgbm(data)
    version = other_lightgbm(data)
    registry.promote(champion, skip_gate=True)
    tag_commit(champion, "aaa111")
    tag_commit(version, "bbb222")
    set_metric(champion, "rank_ic", 0.0417)
    set_metric(version, "rank_ic", 0.0500)
    monkeypatch.setattr(
        proposal, "changed_files", lambda *_args, **_kwargs: ["src/stock_prediction/models.py"]
    )

    text = proposal.review(version, latest(data))

    assert f"Version {version} ranks the stocks better." in text
    assert "look at what changed" in text
    assert "`src/stock_prediction/models.py`" in text
    assert "**What changed?**\n\n- `src/stock_prediction/models.py`" in text
    assert "Only the prices" not in text


@pytest.mark.usefixtures("code_state")
def test_review_agreement_for_equal_and_different_models(
    data: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    champion = register_lightgbm(data)
    same = register_lightgbm(data)
    other = other_lightgbm(data)
    registry.promote(champion, skip_gate=True)
    tag_commit(champion, "aaa111")
    tag_commit(same, "bbb222")
    tag_commit(other, "ccc333")

    monkeypatch.setattr(proposal, "changed_files", lambda *_args, **_kwargs: [])
    equal = proposal.review(same, latest(data))
    assert f"This is version {champion} again" in equal
    assert "almost alike" not in equal

    predict = registry.predict_with

    def higher(version: int, features: pd.DataFrame) -> pd.DataFrame:
        predicted = predict(version, features)
        return predicted.assign(prediction=predicted["prediction"] + 0.002 * (version == same))

    monkeypatch.setattr(registry, "predict_with", higher)
    assert "almost alike (1.00 of 1)" in proposal.review(same, latest(data))

    def flipped(version: int, features: pd.DataFrame) -> pd.DataFrame:
        predicted = predict(champion if version == champion else other, features)
        if version == other:
            predicted = predicted.assign(prediction=-predicted["prediction"])
        return predicted

    monkeypatch.setattr(registry, "predict_with", flipped)
    different = proposal.review(other, latest(data))
    assert "They rank the 3 stocks differently" in different
    assert (
        "Models one week apart are rarely this far apart, so find out why before you merge."
        in different
    )
    assert latest(data)["symbol"].nunique() == 3


@pytest.mark.usefixtures("code_state")
def test_review_lists_at_most_ten_changed_files(
    data: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    champion = register_lightgbm(data)
    version = other_lightgbm(data)
    registry.promote(champion, skip_gate=True)
    tag_commit(champion, "aaa111")
    tag_commit(version, "bbb222")
    files = [f"src/file_{index}.py" for index in range(13)]
    monkeypatch.setattr(proposal, "changed_files", lambda *_args, **_kwargs: files)

    text = proposal.review(version, latest(data))

    for name in files[:10]:
        assert f"`{name}`" in text
    assert files[10] not in text
    assert "and 3 more" in text

    monkeypatch.setattr(proposal, "changed_files", lambda *_args, **_kwargs: None)
    missing = proposal.review(version, latest(data))
    assert "Could not compare the code." in missing


@pytest.mark.usefixtures("code_state")
def test_review_shows_uv_lock_when_src_has_many_files(
    data: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    champion = register_lightgbm(data)
    version = other_lightgbm(data)
    registry.promote(champion, skip_gate=True)
    tag_commit(champion, "aaa111")
    tag_commit(version, "bbb222")
    files = ["uv.lock", *[f"src/file_{index}.py" for index in range(13)]]
    monkeypatch.setattr(proposal, "changed_files", lambda *_args, **_kwargs: files)

    text = proposal.review(version, latest(data))

    assert "`uv.lock`" in text
    assert "`src/file_0.py`" in text
    assert "`src/file_8.py`" in text
    assert "src/file_9.py" not in text
    assert "and 4 more" in text


def test_agree_of_0_7_says_differently() -> None:
    old = pd.DataFrame({"symbol": list("ABCDE"), "prediction": [1.0, 2.0, 3.0, 4.0, 5.0]})
    new = pd.DataFrame({"symbol": list("ABCDE"), "prediction": [2.0, 3.0, 1.0, 4.0, 5.0]})

    text = proposal._agree(1, 2, old, new)

    assert text == (
        "They rank the 5 stocks differently (0.70 of 1). Models one week apart "
        "are rarely this far apart, so find out why before you merge."
    )


@pytest.mark.usefixtures("code_state")
def test_review_without_a_champion_has_one_column(data: pd.DataFrame) -> None:
    version = register_lightgbm(data)
    tag_commit(version, "bbb222")

    text = proposal.review(version, latest(data))

    assert f"Version {version} passed the gate. There is no champion yet." in text
    assert "champion now" not in text
    assert f"| | Version {version} |" in text
    assert "Is it better?" not in text
    assert "Do they agree?" not in text
    assert "What changed?" not in text
    assert text.rstrip().endswith("(Vietnamese)")


@pytest.mark.usefixtures("code_state")
def test_review_without_the_champion_commit_has_no_link(data: pd.DataFrame) -> None:
    champion = register_lightgbm(data)
    version = other_lightgbm(data)
    registry.promote(champion, skip_gate=True)
    tag_commit(version, "bbb222")

    text = proposal.review(version, latest(data))

    assert "compare/" not in text
    assert "What changed?" in text
    assert "Could not compare the code." in text


def write_features(folder: Any, data: pd.DataFrame) -> None:
    data[["symbol", "date", *FEATURES]].to_parquet(folder / "features.parquet")


def write_universe(folder: Any, text: str = UNIVERSE) -> Any:
    path = folder / "universe.yaml"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.usefixtures("code_state")
def test_cli_dry_run_needs_no_app(
    data: pd.DataFrame,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    version = register_lightgbm(data)
    pass_gate(version)
    write_features(tmp_path, data)
    universe = write_universe(tmp_path)
    monkeypatch.delenv("GITHUB_APP_ID", raising=False)
    monkeypatch.delenv("GITHUB_APP_PRIVATE_KEY", raising=False)

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("called GitHub")

    monkeypatch.setattr(proposal, "sign_in", refuse)
    monkeypatch.setattr(
        "sys.argv",
        [
            "prog",
            "propose",
            "--version",
            str(version),
            "--features-dir",
            str(tmp_path),
            "--universe",
            str(universe),
            "--dry-run",
        ],
    )

    cli.main()

    assert f"Version {version} passed the gate." in caplog.text


@pytest.mark.usefixtures("code_state")
def test_cli_refuses_a_version_that_failed_the_gate(
    data: pd.DataFrame,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    version = register_lightgbm(data)
    write_features(tmp_path, data)
    universe = write_universe(tmp_path)
    monkeypatch.setattr(
        "sys.argv",
        [
            "prog",
            "propose",
            "--version",
            str(version),
            "--features-dir",
            str(tmp_path),
            "--universe",
            str(universe),
            "--dry-run",
        ],
    )

    with pytest.raises(SystemExit) as exit_info:
        cli.main()

    assert exit_info.value.code == 1
    assert f"version {version} has not passed the gate" in caplog.text


@pytest.mark.usefixtures("code_state")
def test_cli_names_the_missing_app_variables(
    data: pd.DataFrame,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    version = register_lightgbm(data)
    pass_gate(version)
    write_features(tmp_path, data)
    universe = write_universe(tmp_path)
    monkeypatch.delenv("GITHUB_APP_ID", raising=False)
    monkeypatch.delenv("GITHUB_APP_PRIVATE_KEY", raising=False)

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("reviewed before the App variables")

    monkeypatch.setattr(proposal, "review", refuse)
    monkeypatch.setattr(
        "sys.argv",
        [
            "prog",
            "propose",
            "--version",
            str(version),
            "--features-dir",
            str(tmp_path),
            "--universe",
            str(universe),
        ],
    )

    with pytest.raises(SystemExit) as exit_info:
        cli.main()

    assert exit_info.value.code == 1
    assert "GITHUB_APP_ID" in caplog.text
    assert "GITHUB_APP_PRIVATE_KEY" in caplog.text


@pytest.mark.usefixtures("code_state")
def test_review_calls_predict_with_once_per_version(
    data: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    champion = register_lightgbm(data)
    version = other_lightgbm(data)
    registry.promote(champion, skip_gate=True)
    tag_commit(champion, "aaa111")
    tag_commit(version, "bbb222")
    monkeypatch.setattr(proposal, "changed_files", lambda *_args, **_kwargs: [])
    seen: list[int] = []
    predict = registry.predict_with

    def counted(number: int, features: pd.DataFrame) -> pd.DataFrame:
        seen.append(number)
        return predict(number, features)

    monkeypatch.setattr(registry, "predict_with", counted)

    proposal.review(version, latest(data))

    assert seen == [champion, version]


@pytest.mark.usefixtures("code_state")
def test_cli_dry_run_prints_the_changed_files(
    data: pd.DataFrame,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    champion = register_lightgbm(data)
    version = other_lightgbm(data)
    registry.promote(champion, skip_gate=True)
    pass_gate(version)
    tag_commit(champion, "aaa111")
    tag_commit(version, "bbb222")
    write_features(tmp_path, data)
    universe = write_universe(tmp_path)
    monkeypatch.delenv("GITHUB_APP_ID", raising=False)
    monkeypatch.delenv("GITHUB_APP_PRIVATE_KEY", raising=False)
    monkeypatch.setattr(
        proposal, "changed_files", lambda *_args, **_kwargs: ["src/stock_prediction/cli.py"]
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "prog",
            "propose",
            "--version",
            str(version),
            "--features-dir",
            str(tmp_path),
            "--universe",
            str(universe),
            "--dry-run",
        ],
    )

    cli.main()

    assert "`src/stock_prediction/cli.py`" in caplog.text
    assert "Could not compare the code." not in caplog.text
    assert "[See every change](https://github.com/" in caplog.text


@pytest.mark.usefixtures("code_state")
def test_cli_stops_when_the_version_is_the_champion(
    data: pd.DataFrame,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    version = register_lightgbm(data)
    pass_gate(version)
    registry.promote(version, skip_gate=True)
    write_features(tmp_path, data)
    universe = write_universe(tmp_path)

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("reviewed the champion")

    monkeypatch.setattr(proposal, "review", refuse)
    monkeypatch.setattr(
        "sys.argv",
        [
            "prog",
            "propose",
            "--version",
            str(version),
            "--features-dir",
            str(tmp_path),
            "--universe",
            str(universe),
            "--dry-run",
        ],
    )

    cli.main()

    assert f"version {version} is the champion already" in caplog.text


@pytest.mark.usefixtures("code_state")
def test_cli_dry_run_ranks_only_current_members(
    data: pd.DataFrame,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    champion = register_lightgbm(data)
    version = other_lightgbm(data)
    registry.promote(champion, skip_gate=True)
    pass_gate(version)
    tag_commit(champion, "aaa111")
    tag_commit(version, "bbb222")
    write_features(tmp_path, data)
    universe = write_universe(tmp_path, FORMER)
    monkeypatch.delenv("GITHUB_APP_ID", raising=False)
    monkeypatch.delenv("GITHUB_APP_PRIVATE_KEY", raising=False)
    monkeypatch.setattr(proposal, "changed_files", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(
        "sys.argv",
        [
            "prog",
            "propose",
            "--version",
            str(version),
            "--features-dir",
            str(tmp_path),
            "--universe",
            str(universe),
            "--dry-run",
        ],
    )

    cli.main()

    top = next(line for line in caplog.text.splitlines() if line.startswith("| Top 5"))
    assert "BBB" not in top
    assert "AAA" in top and "CCC" in top
    assert "They rank the 2 stocks" in caplog.text


@pytest.mark.usefixtures("code_state")
def test_review_says_nothing_when_both_versions_share_a_commit(
    data: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    champion = register_lightgbm(data)
    version = other_lightgbm(data)
    registry.promote(champion, skip_gate=True)
    tag_commit(champion, "aaa111")
    tag_commit(version, "aaa111")

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("compared the same commit")

    monkeypatch.setattr(proposal, "changed_files", refuse)

    text = proposal.review(version, latest(data))

    assert "Nothing. Both versions learned from the same data with the same code." in text
    assert "compare/" not in text
    assert "See every change" not in text


@pytest.mark.usefixtures("code_state")
def test_review_leaves_a_blank_line_before_the_change_link(
    data: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    champion = register_lightgbm(data)
    version = other_lightgbm(data)
    registry.promote(champion, skip_gate=True)
    tag_commit(champion, "aaa111")
    tag_commit(version, "bbb222")
    monkeypatch.setattr(
        proposal, "changed_files", lambda *_args, **_kwargs: ["src/stock_prediction/models.py"]
    )

    listed = proposal.review(version, latest(data))
    assert "- `src/stock_prediction/models.py`\n\n[See every change]" in listed

    monkeypatch.setattr(proposal, "changed_files", lambda *_args, **_kwargs: [])
    same_code = proposal.review(version, latest(data))
    assert (
        "Only the prices it learned from. The code is the same.\n\n[See every change]" in same_code
    )


def test_a_pull_request_whose_fork_was_deleted_is_ignored(
    fake: FakeGitHub, github: httpx.Client
) -> None:
    gone = fake.add_pull("model/version-3")
    fake.pulls[gone]["head"]["repo"] = None

    url = proposal.propose(github, 8, "please review")

    assert url == f"https://github.com/{GITOPS}/pull/2"
    assert fake.pulls[gone]["state"] == "open"
    assert fake.comments[gone] == []
    assert fake.pulls[2]["head"]["ref"] == "model/version-8"
