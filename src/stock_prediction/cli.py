"""Command line entry point. Each subcommand is one pipeline step."""

import argparse
import json
import logging
import os
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime, time
from itertools import takewhile
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import yaml

from stock_prediction.backtest import backtest as trade
from stock_prediction.backtest import summarise, yearly
from stock_prediction.comparison import comment, seed_scores
from stock_prediction.comparison import compare as compare_tables
from stock_prediction.data.calendar import trading_sessions
from stock_prediction.data.compare import compare_sources
from stock_prediction.data.dnse_auth import DnseAuth, MissingCredentialsError
from stock_prediction.data.foreign import InvalidForeignError
from stock_prediction.data.foreign import save as save_foreign_sessions
from stock_prediction.data.ingest import fetch_all, write_atomically
from stock_prediction.data.news import NewsError, load_feeds
from stock_prediction.data.news import save as save_news_items
from stock_prediction.data.sources import (
    VN_TZ,
    DnseSource,
    PriceSource,
    YahooSource,
    dnse_sessions,
    latest_complete_day,
)
from stock_prediction.data.validate import InvalidPricesError, repair_ohlc, validate_prices
from stock_prediction.evaluation import (
    FIRST_TEST,
    HOLDOUT_END,
    HOLDOUT_START,
    score,
    walk_forward,
)
from stock_prediction.features import build_features
from stock_prediction.listings import load_listings
from stock_prediction.models import load_models
from stock_prediction.target import build_target
from stock_prediction.universe import Universe

logger = logging.getLogger(__name__)

# The models with hyperparameters, which are the ones worth tuning and registering
TUNABLE = ("ridge", "lightgbm")

SOURCES: dict[str, Callable[[httpx.Client], PriceSource]] = {
    "dnse": lambda client: DnseSource(client, DnseAuth.load()),
    "yahoo": YahooSource,
}
# When the daily pipeline predicts
PREDICTION_TIME = time(19, tzinfo=VN_TZ)
# A source that needs more repairs than this is broken and should not be patched silently.
MAX_REPAIRED_SHARE = 0.005
# uvicorn closes an idle connection after 5 seconds; the gateway keeps one for 60
_KEEP_ALIVE = 75


def _prices_path(raw_dir: Path, source: str) -> Path:
    return raw_dir / f"prices_{source}.parquet"


def trading_day(args: argparse.Namespace) -> None:
    today = datetime.now(VN_TZ).date()
    day = args.date or today
    try:
        auth = DnseAuth.load()
    except MissingCredentialsError as error:
        logger.error("%s", error)
        raise SystemExit(1) from None
    with httpx.Client(timeout=30) as client:
        sessions = dnse_sessions(client, auth)
    if not sessions:
        logger.error("DNSE returned no sessions")
        raise SystemExit(1)
    # A wrong "false" would make the pipeline skip the day without a trace
    if not today <= day <= sessions[-1]:
        logger.error("DNSE only knows the sessions from %s to %s, not %s", today, sessions[-1], day)
        raise SystemExit(1)
    if args.next_file is not None:
        later = [session.isoformat() for session in sessions if session > day]
        if not later:
            # Not worth losing the predictions of today
            logger.warning("DNSE knows no session after %s", day)
        # stdout is what the pipeline reads; the next session goes only to the file
        args.next_file.write_text("".join(later[:1]), encoding="utf-8")
    print("true" if day in sessions else "false")


def ingest(args: argparse.Namespace) -> None:
    symbols = Universe.load(args.universe).all_symbols()
    end = args.session or args.end or latest_complete_day(datetime.now(UTC))
    # Yahoo rejects the default httpx user agent
    with httpx.Client(timeout=30, headers={"User-Agent": "Mozilla/5.0"}) as client:
        try:
            source = SOURCES[args.source](client)
        except MissingCredentialsError as error:
            logger.error("%s", error)
            raise SystemExit(1) from None
        prices = fetch_all(source, symbols, args.start, end)
    if args.session:
        present = set(prices.loc[prices["date"] == pd.Timestamp(args.session), "symbol"])
        if missing := sorted(set(symbols) - present):
            more = f" and {len(missing) - 5} more" if len(missing) > 5 else ""
            logger.error("no prices for %s yet: %s%s", args.session, ", ".join(missing[:5]), more)
            raise SystemExit(1)
    write_atomically(prices, _prices_path(args.raw_dir, args.source))


def compare(args: argparse.Namespace) -> None:
    primary, other = (
        pd.read_parquet(_prices_path(args.raw_dir, source)) for source in ("dnse", "yahoo")
    )
    print(compare_sources(primary, other).to_string())


def validate(args: argparse.Namespace) -> None:
    symbols = Universe.load(args.universe).all_symbols()
    listings = load_listings(args.listings)
    prices, repaired = repair_ohlc(pd.read_parquet(_prices_path(args.raw_dir, "dnse")))
    count = int(repaired.sum())
    level = logging.WARNING if count else logging.INFO
    logger.log(level, "widened high/low to include open/close on %d of %d rows", count, len(prices))
    try:
        if count > MAX_REPAIRED_SHARE * len(prices):
            raise InvalidPricesError(
                f"{count} of {len(prices)} rows needed repair, more than {MAX_REPAIRED_SHARE:.1%}"
            )
        validated = validate_prices(prices, symbols, listings)
    except InvalidPricesError as error:
        logger.error("%s", error)
        raise SystemExit(1) from None
    write_atomically(validated, args.output)


def features(args: argparse.Namespace) -> None:
    prices = pd.read_parquet(args.prices)
    outputs = {"features": build_features(prices), "target": build_target(prices)}
    for name, frame in outputs.items():
        write_atomically(frame, args.output_dir / f"{name}.parquet")
        logger.info(
            "%s: %d rows, %s to %s",
            name,
            len(frame),
            frame["date"].min().date(),
            frame["date"].max().date(),
        )


def _training_data(features_dir: Path) -> tuple[pd.DataFrame, list[Path]]:
    files = [features_dir / "features.parquet", features_dir / "target.parquet"]
    data = pd.read_parquet(files[0]).merge(
        pd.read_parquet(files[1]), on=["symbol", "date"], validate="one_to_one"
    )
    return data, files


def _write_params(path: Path, name: str, params: Mapping[str, float]) -> None:
    """Replace one model's section, keeping the comment at the top and the order of sections."""
    text = path.read_text(encoding="utf-8")
    comment = "".join(takewhile(lambda line: line.startswith("#"), text.splitlines(keepends=True)))
    sections = yaml.safe_load(text)
    sections[name] = dict(params)
    path.write_text(comment + yaml.safe_dump(sections, sort_keys=False), encoding="utf-8")


def tune(args: argparse.Namespace) -> None:
    from stock_prediction.tracking import version_tags
    from stock_prediction.tuning import tune as search

    data, files = _training_data(args.features_dir)
    best = search(data, args.model, args.trials, version_tags(files))
    _write_params(args.params, args.model, best)


def _lightgbm_params(path: Path) -> dict[str, Any]:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict) or "lightgbm" not in loaded:
        raise ValueError(f"{path} has no lightgbm section")
    params = loaded["lightgbm"]
    if not isinstance(params, dict):
        raise ValueError(f"{path} has no lightgbm section")
    # Keep integers as integers: LightGBM refuses n_estimators 10.0
    return params


def write_seed_scores(args: argparse.Namespace) -> None:
    if args.seeds < 1:
        logger.error("need at least one seed")
        raise SystemExit(1)
    try:
        data, _files = _training_data(args.features_dir)
        scores = seed_scores(data, _lightgbm_params(args.params), args.seeds)
    except (OSError, ValueError, KeyError, yaml.YAMLError) as error:
        logger.error("%s", error)
        raise SystemExit(1) from None
    write_atomically(scores, args.output)
    logger.info(
        "scored %d seeds on %d sessions",
        scores["seed"].nunique(),
        scores["date"].nunique(),
    )


def compare_seed_scores(args: argparse.Namespace) -> None:
    try:
        result = compare_tables(pd.read_parquet(args.old), pd.read_parquet(args.new))
    except (OSError, ValueError, KeyError) as error:
        logger.error("%s", error)
        raise SystemExit(1) from None
    text = comment(result)
    if args.output is None:
        print(text, end="")
        return
    args.output.write_text(text, encoding="utf-8")


def evaluate(args: argparse.Namespace) -> None:
    # MLflow takes seconds to import, which the other commands should not pay for
    from stock_prediction.tracking import log_evaluation

    data, files = _training_data(args.features_dir)
    models = load_models(args.params)
    predictions = walk_forward(data, models, args.start, args.end)
    write_atomically(predictions, args.output_dir / "predictions.parquet")
    logger.info(
        "evaluated %d folds, test sessions %s to %s",
        predictions["fold"].nunique(),
        predictions["date"].min().date(),
        predictions["date"].max().date(),
    )
    by_model = score(predictions, ["model"]).set_index("model")
    per_fold = pd.DataFrame(
        {
            str(model): scores.set_index("fold")["rank_ic"]
            for model, scores in score(predictions, ["model", "fold"]).groupby("model", sort=False)
        }
    )
    for title, table in {"score by model": by_model, "rank_ic per fold": per_fold}.items():
        logger.info("%s:\n%s", title, table.to_string(float_format="{:.4f}".format))
    metrics = {
        str(model): {str(metric): round(value, 6) for metric, value in scores.dropna().items()}
        for model, scores in by_model.iterrows()
    }
    args.metrics.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    log_evaluation(predictions, models, files)


def backtest(args: argparse.Namespace) -> None:
    predictions, prices = pd.read_parquet(args.predictions), pd.read_parquet(args.prices)
    if predictions["date"].max() < HOLDOUT_START:
        # The last holding periods would otherwise end at prices of the holdout
        prices = prices[prices["date"] < HOLDOUT_START]
    # Before the first known membership, stocks that joined the index later are traded too. They
    # are the ones that did well, so compare with the zero model, which holds the same stocks.
    universe = Universe.load(args.universe)
    known = pd.Timestamp(universe.periods[0].effective_from)
    tradable = [
        date < known or symbol in universe.members(date.date())
        for date, symbol in zip(predictions["date"], predictions["symbol"], strict=True)
    ]
    periods = trade(predictions[tradable], prices)
    summary = summarise(periods)
    tables = {"per year of the period": summary, "after costs, by year": yearly(periods)}
    for title, table in tables.items():
        logger.info("%s:\n%s", title, table.to_string(float_format="{:.3f}".format))
    metrics = summary.round(6).to_dict("index")
    args.metrics.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


def train(args: argparse.Namespace) -> None:
    from stock_prediction.card import CardError, check, write
    from stock_prediction.registry import MODEL_NAME, UncommittedCodeError, train_and_register

    # Training takes minutes, so a broken card must fail first
    try:
        check(args.card)
    except CardError as error:
        logger.error("%s", error)
        raise SystemExit(1) from None
    data, files = _training_data(args.features_dir)
    make_model = load_models(args.params)[args.model]
    try:
        version = train_and_register(data, files, args.model, make_model)
    except UncommittedCodeError as error:
        logger.error("%s", error)
        raise SystemExit(1) from None
    logger.info("registered %s version %d", MODEL_NAME, version)
    write(version, args.card)
    if args.version_file:
        # Not on stdout, where MLflow prints links of its own
        args.version_file.write_text(str(version), encoding="utf-8")


def gate(args: argparse.Namespace) -> None:
    from stock_prediction.gate import run_gate

    data, files = _training_data(args.features_dir)
    checks = run_gate(args.version, pd.read_parquet(files[0]), data)
    width = max(len(check.name) for check in checks)
    lines = [
        f"{'PASS' if check.passed else 'FAIL'}  {check.name:<{width}}  {check.detail}"
        for check in checks
    ]
    logger.info("gate of version %d:\n%s", args.version, "\n".join(lines))
    failed = [check.name for check in checks if not check.passed]
    if failed:
        logger.error("version %d failed the gate: %s", args.version, ", ".join(failed))
        raise SystemExit(1)
    logger.info("version %d passed the gate", args.version)


def card(args: argparse.Namespace) -> None:
    from stock_prediction.card import CardError, check, fill, write

    try:
        if args.dry_run:
            print(fill(check(args.card), args.version), end="")
            return
        write(args.version, args.card)
    except CardError as error:
        logger.error("%s", error)
        raise SystemExit(1) from None
    logger.info("stored the model card of version %d", args.version)


def _model_client(url: str, host: str | None) -> httpx.Client:
    headers = {"Host": host} if host else None
    return httpx.Client(
        base_url=url,
        timeout=2,
        transport=httpx.HTTPTransport(retries=1),
        headers=headers,
    )


def _latest(args: argparse.Namespace, day: date | None = None) -> pd.DataFrame:
    """Features of a session, the last one by default, members of the index only."""
    features = pd.read_parquet(args.features_dir / "features.parquet")
    dates = features["date"]
    session = dates.max() if day is None else pd.Timestamp(day)
    if day is not None and not (dates == session).any():
        logger.error(
            "no features for %s; the features file has the sessions from %s to %s",
            day,
            dates.min().date(),
            dates.max().date(),
        )
        raise SystemExit(1)
    try:
        members = Universe.load(args.universe).members(session.date())
    except ValueError as error:
        logger.error("%s", error)
        raise SystemExit(1) from None
    on_day = (features["date"] == session) & features["symbol"].isin(members)
    latest: pd.DataFrame = features[on_day]
    return latest


def _app_credentials() -> tuple[str, str]:
    app_id = os.environ.get("GITHUB_APP_ID", "")
    private_key = os.environ.get("GITHUB_APP_PRIVATE_KEY", "")
    missing = [
        name
        for name, value in (
            ("GITHUB_APP_ID", app_id),
            ("GITHUB_APP_PRIVATE_KEY", private_key),
        )
        if not value
    ]
    if missing:
        logger.error("missing %s", " and ".join(missing))
        raise SystemExit(1)
    return app_id, private_key


def push_token(args: argparse.Namespace) -> None:
    from stock_prediction.proposal import ProposalError
    from stock_prediction.proposal import push_token as ask_token

    app_id, private_key = _app_credentials()
    try:
        token = ask_token(app_id, private_key)
    except (ProposalError, httpx.HTTPError) as error:
        logger.error("%s", error)
        raise SystemExit(1) from None
    # An existing file would keep its mode, and whoever has it open could read the token
    args.output.unlink(missing_ok=True)
    descriptor = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with open(descriptor, "w", encoding="utf-8") as file:
        file.write(token)


def propose(args: argparse.Namespace) -> None:
    from stock_prediction.proposal import ProposalError, review, sign_in
    from stock_prediction.proposal import propose as open_pull
    from stock_prediction.registry import GateNotPassedError, champion_or_none, check_gate

    try:
        check_gate(args.version)
    except GateNotPassedError as error:
        logger.error("%s", error)
        raise SystemExit(1) from None
    if champion_or_none() == args.version:
        logger.info("version %d is the champion already", args.version)
        return
    credentials = None if args.dry_run else _app_credentials()
    text = review(args.version, _latest(args))
    if credentials is None:
        logger.info("%s", text)
        return
    try:
        with sign_in(*credentials) as github:
            url = open_pull(github, args.version, text)
    except (ProposalError, httpx.HTTPError) as error:
        logger.error("%s", error)
        raise SystemExit(1) from None
    if url is None:
        logger.info("version %d is in staging and prod already", args.version)
    else:
        logger.info("%s", url)


def smoke_test(args: argparse.Namespace) -> None:
    from stock_prediction.online import MaterializeError, latest_features
    from stock_prediction.registry import pass_staging, set_staging
    from stock_prediction.rollout import (
        NotServedError,
        SmokeTestError,
        compare,
        wait_until_served,
    )
    from stock_prediction.tracking import image_commit

    # If this process dies, the version must not count as passed
    set_staging(args.version, "checking")
    try:
        with _model_client(args.model_url, args.model_host) as model:
            # The old pod can still answer with this version after the image changed
            wait_until_served(model, args.version, args.timeout, commit=image_commit())
            session, features = latest_features(args.source)
            compare(model, args.version, features)
    except (NotServedError, SmokeTestError, MaterializeError) as error:
        set_staging(args.version, "failed")
        logger.error("%s", error)
        raise SystemExit(1) from None
    else:
        pass_staging(args.version)
        logger.info("version %d passed in staging on %s", args.version, session)


def check_staging(args: argparse.Namespace) -> None:
    from stock_prediction.registry import GateNotPassedError, StagingNotPassedError
    from stock_prediction.registry import check_staging as ready

    failed = False
    for version in args.version:
        try:
            ready(version)
        except (GateNotPassedError, StagingNotPassedError) as error:
            logger.error("%s", error)
            failed = True
        else:
            logger.info("version %d passed in staging", version)
    if failed:
        raise SystemExit(1)


def promote(args: argparse.Namespace) -> None:
    from stock_prediction.registry import GateNotPassedError, champion_or_none, check_gate
    from stock_prediction.registry import promote as set_champion
    from stock_prediction.rollout import NotServedError, wait_until_served

    if not args.model_url and not args.unserved:
        logger.error(
            "production follows Git: change the version in "
            "apps/model/environments/prod.yaml of stock-prediction-gitops, "
            "or add --unserved if no server runs the model"
        )
        raise SystemExit(1)
    try:
        if not args.skip_gate:
            check_gate(args.version)
        if args.model_url:
            # During a canary the server answers with two versions, and there is nothing to move
            if champion_or_none() == args.version:
                logger.info("version %d is the champion already", args.version)
                return
            with _model_client(args.model_url, args.model_host) as model:
                wait_until_served(model, args.version, args.timeout)
        previous = set_champion(args.version, skip_gate=args.skip_gate)
    except GateNotPassedError as error:
        logger.error("%s. Use --skip-gate only for a rollback", error)
        raise SystemExit(1) from None
    except NotServedError as error:
        logger.error("%s", error)
        raise SystemExit(1) from None
    if args.skip_gate:
        logger.warning("skipped the gate for version %d", args.version)
    logger.info("champion: version %s -> %d", previous or "none", args.version)


def predict(args: argparse.Namespace) -> None:
    from stock_prediction.registry import MissingFeaturesError, champion, predict_with

    version = champion()
    # Anybody who reaches MLflow can move the alias, without a review and without a trace
    if args.approved_version not in (None, version):
        logger.error(
            "predicted nothing: the champion is version %d, but the approved version is %d",
            version,
            args.approved_version,
        )
        raise SystemExit(1)
    latest = _latest(args)
    session = latest["date"].max()
    try:
        predictions = predict_with(version, latest).sort_values("prediction", ascending=False)
    except MissingFeaturesError as error:
        logger.error("%s", error)
        raise SystemExit(1) from None
    write_atomically(predictions, args.output_dir / f"{session.date()}.parquet")
    logger.info(
        "predicted 5-session returns after %s:\n%s",
        session.date(),
        predictions.drop(columns="date").to_string(
            index=False, formatters={"prediction": "{:+.2%}".format}
        ),
    )


def explain(args: argparse.Namespace) -> None:
    from stock_prediction.explain import contributions, report
    from stock_prediction.registry import MissingFeaturesError, champion

    session = _latest(args, args.session)
    symbol = args.symbol.upper()
    if symbol not in set(session["symbol"]):
        logger.error(
            "%s is not a member of the index on %s; the members are %s",
            symbol,
            session["date"].max().date(),
            ", ".join(sorted(session["symbol"])),
        )
        raise SystemExit(1)
    version = champion() if args.version is None else args.version
    try:
        print(report(symbol, session, contributions(version, session), version, args.top))
    except MissingFeaturesError as error:
        logger.error("%s", error)
        raise SystemExit(1) from None


def fetch_model(args: argparse.Namespace) -> None:
    from stock_prediction.registry import GateNotPassedError
    from stock_prediction.serving import InvalidUriError
    from stock_prediction.serving import fetch_model as download

    try:
        download(args.uri, args.directory)
    except (InvalidUriError, GateNotPassedError) as error:
        logger.error("%s", error)
        raise SystemExit(1) from None


def serve(args: argparse.Namespace) -> None:
    import uvicorn
    from prometheus_client import start_http_server

    from stock_prediction.serving import create_app

    # Load before listening: a model without a signature must fail here, not on the first request
    app = create_app(args.name, args.model_dir)
    # The gateway sends everything on the first port to the public
    start_http_server(args.metrics_port, registry=app.state.metrics)
    # The probe and the gateway reach the pod, not only localhost
    uvicorn.run(app, host="0.0.0.0", port=args.port, timeout_keep_alive=_KEEP_ALIVE)  # noqa: S104


def api(args: argparse.Namespace) -> None:
    import uvicorn
    from prometheus_client import start_http_server

    from stock_prediction.api import connection_pool, create_app

    pool = connection_pool()
    with _model_client(args.model_url, args.model_host) as model:
        app = create_app(pool, model, args.model_name)
        # The gateway sends everything on the first port to the public
        start_http_server(args.metrics_port, registry=app.state.metrics)
        # The probe and the gateway reach the pod, not only localhost
        uvicorn.run(
            app,
            host="0.0.0.0",  # noqa: S104
            port=args.port,
            access_log=False,
            timeout_keep_alive=_KEEP_ALIVE,
        )


def backfill(args: argparse.Namespace) -> None:
    """Predict the sessions that the daily pipeline missed, as it would have done then.

    One download and one table of features are enough for all of them, because the features of a
    session use nothing that came later. The model needs more care: see champion_at.
    """
    from stock_prediction.registry import (
        MissingFeaturesError,
        NoChampionError,
        champion_at,
        predict_with,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    published = {
        date.fromisoformat(line[:10])
        for line in args.published.read_text(encoding="utf-8").splitlines()
    }
    prices = pd.read_parquet(args.prices)
    features = pd.read_parquet(args.features_dir / "features.parquet")
    # Not before the first one, when there was no pipeline, and not today, which is its own task
    today = datetime.now(VN_TZ).date()
    missing = [
        session
        for session in trading_sessions(prices)
        if published and min(published) < session.date() < today and session.date() not in published
    ]
    logger.info(
        "%d sessions to predict: %s",
        len(missing),
        ", ".join(str(session.date()) for session in missing) or "none",
    )
    universe = Universe.load(args.universe)
    for session in missing:
        try:
            version = champion_at(datetime.combine(session, PREDICTION_TIME))
        except NoChampionError as error:
            logger.error("%s", error)
            raise SystemExit(1) from None
        members = universe.members(session.date())
        rows = features[(features["date"] == session) & features["symbol"].isin(members)]
        try:
            predictions = predict_with(version, rows).sort_values("prediction", ascending=False)
        except MissingFeaturesError as error:
            logger.error("%s", error)
            raise SystemExit(1) from None
        folder = args.output_dir / str(session.date())
        # What the daily pipeline keeps: all that the model could know, and what it said
        write_atomically(prices[prices["date"] <= session], folder / "prices.parquet")
        write_atomically(features[features["date"] <= session], folder / "features.parquet")
        write_atomically(predictions, folder / "predictions.parquet")
        logger.info("%s: %d symbols, version %d", session.date(), len(predictions), version)
        if without := sorted(set(members) - set(predictions["symbol"])):
            logger.warning("%s: no prediction for %s", session.date(), ", ".join(without))


def materialize(args: argparse.Namespace) -> None:
    import psycopg

    from stock_prediction.online import MaterializeError
    from stock_prediction.online import materialize as load

    try:
        with psycopg.connect(autocommit=True) as connection:
            load(args.source, connection, args.session, args.next_session)
    except MaterializeError as error:
        logger.error("%s", error)
        raise SystemExit(1) from None


def score_predictions(args: argparse.Namespace) -> None:
    import psycopg

    from stock_prediction.scoring import score_store

    with psycopg.connect(autocommit=True) as connection:
        score_store(args.features_dir, connection)


def save_foreign(args: argparse.Namespace) -> None:
    from stock_prediction.online import MaterializeError

    symbols = Universe.load(args.universe).all_symbols()
    prices = pd.read_parquet(_prices_path(args.raw_dir, "dnse"))
    days = sorted({pd.Timestamp(day).date() for day in prices["date"]})
    end = args.session or days[-1]
    sessions = [day for day in days if args.since <= day <= end]
    try:
        auth = DnseAuth.load()
    except MissingCredentialsError as error:
        logger.error("%s", error)
        raise SystemExit(1) from None
    try:
        with httpx.Client(timeout=30) as client:
            save_foreign_sessions(args.to, symbols, sessions, client, auth, datetime.now(UTC))
    except (InvalidForeignError, MaterializeError) as error:
        logger.error("%s", error)
        raise SystemExit(1) from None


def save_news(args: argparse.Namespace) -> None:
    from stock_prediction.online import MaterializeError

    try:
        feeds = load_feeds(args.feeds)
        with httpx.Client() as client:
            save_news_items(args.to, feeds, client, datetime.now(UTC))
    except (NewsError, MaterializeError) as error:
        logger.error("%s", error)
        raise SystemExit(1) from None


def save_answers(args: argparse.Namespace) -> None:
    import psycopg

    from stock_prediction.answers import save
    from stock_prediction.online import MaterializeError

    try:
        with psycopg.connect(autocommit=True) as connection:
            save(args.to, connection)
    except MaterializeError as error:
        logger.error("%s", error)
        raise SystemExit(1) from None


def check_answers(args: argparse.Namespace) -> None:
    import psycopg

    from stock_prediction.answers import check
    from stock_prediction.online import MaterializeError

    try:
        with psycopg.connect(autocommit=True) as connection:
            check(args.source, connection)
    except MaterializeError as error:
        logger.error("%s", error)
        raise SystemExit(1) from None


def check_drift(args: argparse.Namespace) -> None:
    import psycopg

    from stock_prediction.drift import DriftError, Normal, as_table, check, export_session, report
    from stock_prediction.online import MaterializeError
    from stock_prediction.registry import NoReferenceError, champion, learned_from

    try:
        if args.source:
            with psycopg.connect(autocommit=True) as connection:
                check(args.source, connection, args.export)
            return
        version = champion()
        session = _latest(args)
        reference = learned_from(version)
        compared = Normal.of(reference).compare(session)
        day = pd.Timestamp(session["date"].max()).date()
        report(day, version, compared)
        logger.info("farthest from usual first:\n%s", as_table(compared))
        if args.export:
            export_session(args.export, day, version, session, compared, reference)
    except (MaterializeError, NoReferenceError, DriftError) as error:
        logger.error("%s", error)
        raise SystemExit(1) from None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stock-prediction")
    commands = parser.add_subparsers(required=True)

    command = commands.add_parser("ingest", help="download daily prices")
    command.add_argument("--source", choices=SOURCES, default="dnse")
    command.add_argument("--universe", type=Path, default=Path("config/universe.yaml"))
    command.add_argument("--start", type=date.fromisoformat, default=date(2016, 1, 1))
    last = command.add_mutually_exclusive_group()
    last.add_argument("--end", type=date.fromisoformat, help="default: last completed day")
    last.add_argument(
        "--session", type=date.fromisoformat, help="the end, and every symbol must have it"
    )
    command.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    command.set_defaults(run=ingest)

    command = commands.add_parser("trading-day", help="print whether a day is a trading session")
    command.add_argument("--date", type=date.fromisoformat, help="default: today in Vietnam")
    command.add_argument(
        "--next-file",
        type=Path,
        help="write the first session after this day here; empty if DNSE does not know it",
    )
    command.set_defaults(run=trading_day)

    command = commands.add_parser("compare", help="cross-check DNSE against Yahoo")
    command.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    command.set_defaults(run=compare)

    command = commands.add_parser("validate", help="repair and validate DNSE prices")
    command.add_argument("--universe", type=Path, default=Path("config/universe.yaml"))
    command.add_argument("--listings", type=Path, default=Path("config/listings.yaml"))
    command.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    command.add_argument("--output", type=Path, default=Path("data/validated/prices.parquet"))
    command.set_defaults(run=validate)

    command = commands.add_parser("features", help="build features and the prediction target")
    command.add_argument("--prices", type=Path, default=Path("data/validated/prices.parquet"))
    command.add_argument("--output-dir", type=Path, default=Path("data/features"))
    command.set_defaults(run=features)

    command = commands.add_parser("tune", help="choose a model's hyperparameters")
    command.add_argument("--model", choices=TUNABLE, default="lightgbm")
    command.add_argument("--trials", type=int, default=50)
    command.add_argument("--features-dir", type=Path, default=Path("data/features"))
    command.add_argument("--params", type=Path, default=Path("params.yaml"))
    command.set_defaults(run=tune)

    command = commands.add_parser(
        "seed-scores", help="walk-forward rank_ic of LightGBM, once per random seed"
    )
    command.add_argument("--features-dir", type=Path, default=Path("data/features"))
    command.add_argument("--params", type=Path, default=Path("params.yaml"))
    command.add_argument("--seeds", type=int, default=10)
    command.add_argument("--output", type=Path, required=True)
    command.set_defaults(run=write_seed_scores)

    command = commands.add_parser(
        "compare-scores", help="say whether a pull request's scores beat main"
    )
    command.add_argument("old", type=Path)
    command.add_argument("new", type=Path)
    command.add_argument("--output", type=Path, help="write the comment here instead of stdout")
    command.set_defaults(run=compare_seed_scores)

    command = commands.add_parser("evaluate", help="walk-forward evaluation of every model")
    command.add_argument("--features-dir", type=Path, default=Path("data/features"))
    command.add_argument("--output-dir", type=Path, default=Path("data/evaluation"))
    command.add_argument("--metrics", type=Path, default=Path("metrics.json"))
    command.add_argument("--params", type=Path, default=Path("params.yaml"))
    command.set_defaults(run=evaluate, start=FIRST_TEST, end=HOLDOUT_START)

    command = commands.add_parser(
        "holdout", help="the final check of the chosen model on 2026; not for choosing a model"
    )
    command.add_argument("--features-dir", type=Path, default=Path("data/features"))
    command.add_argument("--output-dir", type=Path, default=Path("data/holdout"))
    command.add_argument("--metrics", type=Path, default=Path("data/holdout/metrics.json"))
    command.add_argument("--params", type=Path, default=Path("params.yaml"))
    command.set_defaults(run=evaluate, start=HOLDOUT_START, end=HOLDOUT_END)

    command = commands.add_parser("backtest", help="what trading the predictions would have earned")
    command.add_argument(
        "--predictions", type=Path, default=Path("data/evaluation/predictions.parquet")
    )
    command.add_argument("--prices", type=Path, default=Path("data/validated/prices.parquet"))
    command.add_argument("--universe", type=Path, default=Path("config/universe.yaml"))
    command.add_argument("--metrics", type=Path, default=Path("backtest.json"))
    command.set_defaults(run=backtest)

    command = commands.add_parser("train", help="train a model and register a new version")
    command.add_argument("--features-dir", type=Path, default=Path("data/features"))
    command.add_argument("--model", choices=TUNABLE, default="lightgbm")
    command.add_argument("--params", type=Path, default=Path("params.yaml"))
    command.add_argument("--version-file", type=Path, help="write the version's number here")
    command.add_argument("--card", type=Path, default=Path("config/model-card.md"))
    command.set_defaults(run=train)

    command = commands.add_parser("gate", help="check a version before it may become the champion")
    command.add_argument("--version", type=int, required=True)
    command.add_argument("--features-dir", type=Path, default=Path("data/features"))
    command.set_defaults(run=gate)

    command = commands.add_parser(
        "card", help="describe a version: what it is for, its limits, its scores"
    )
    command.add_argument("--version", type=int, required=True)
    command.add_argument("--card", type=Path, default=Path("config/model-card.md"))
    command.add_argument("--dry-run", action="store_true", help="print the card and store nothing")
    command.set_defaults(run=card)

    command = commands.add_parser(
        "propose", help="open a pull request that puts a version in staging and prod"
    )
    command.add_argument("--version", type=int, required=True)
    command.add_argument("--features-dir", type=Path, default=Path("data/features"))
    command.add_argument("--universe", type=Path, default=Path("config/universe.yaml"))
    command.add_argument("--dry-run", action="store_true", help="log the review and stop")
    command.set_defaults(run=propose)

    command = commands.add_parser(
        "push-token", help="a token of one hour that may push to this repository"
    )
    command.add_argument("--output", type=Path, required=True, metavar="FILE")
    command.set_defaults(run=push_token)

    command = commands.add_parser("smoke-test", help="check a version that staging just deployed")
    command.add_argument("--version", type=int, required=True)
    command.add_argument("--source", required=True, help="s3:// or a folder of sessions")
    command.add_argument("--model-url", required=True, help="base URL of the model server")
    command.add_argument("--model-host", help="Host header, so that the gateway can pick the route")
    command.add_argument("--timeout", type=float, default=300)
    command.set_defaults(run=smoke_test)

    command = commands.add_parser(
        "check-staging", help="refuse a version that staging has not passed"
    )
    command.add_argument("--version", type=int, nargs="+", required=True)
    command.set_defaults(run=check_staging)

    command = commands.add_parser("promote", help="choose the model version that predicts")
    command.add_argument("--version", type=int, required=True)
    command.add_argument(
        "--skip-gate",
        action="store_true",
        help="only for a rollback to a version without a passed gate",
    )
    served = command.add_mutually_exclusive_group()
    served.add_argument("--model-url", help="base URL of the model server")
    served.add_argument(
        "--unserved",
        action="store_true",
        help="move the alias even if no server runs the model",
    )
    command.add_argument("--model-host", help="Host header, so that the gateway can pick the route")
    command.add_argument("--timeout", type=float, default=300)
    command.set_defaults(run=promote)

    command = commands.add_parser("predict", help="predict the next 5 sessions with the champion")
    command.add_argument("--features-dir", type=Path, default=Path("data/features"))
    command.add_argument("--universe", type=Path, default=Path("config/universe.yaml"))
    command.add_argument("--output-dir", type=Path, default=Path("data/predictions"))
    command.add_argument(
        "--approved-version", type=int, help="fail if the champion is another version than this one"
    )
    command.set_defaults(run=predict)

    command = commands.add_parser("explain", help="say how much each feature moved a prediction")
    command.add_argument("--symbol", required=True)
    command.add_argument("--session", type=date.fromisoformat, help="default: the last one")
    command.add_argument("--version", type=int, help="default: the champion")
    command.add_argument("--top", type=int, default=6, help="features with a line of their own")
    command.add_argument("--features-dir", type=Path, default=Path("data/features"))
    command.add_argument("--universe", type=Path, default=Path("config/universe.yaml"))
    command.set_defaults(run=explain)

    command = commands.add_parser("fetch-model", help="download a gated model version")
    command.add_argument("uri", help="mlflow://name/version")
    command.add_argument("directory", type=Path)
    command.set_defaults(run=fetch_model)

    command = commands.add_parser("serve", help="serve a downloaded model")
    command.add_argument(
        "--name", required=True, help="name in the URLs, as in the InferenceService"
    )
    command.add_argument("--model-dir", type=Path, default=Path("/mnt/models"))
    command.add_argument("--port", type=int, default=8080)
    command.add_argument("--metrics-port", type=int, default=9090)
    command.set_defaults(run=serve)

    command = commands.add_parser("api", help="answer the prediction for one symbol")
    command.add_argument("--model-url", required=True, help="base URL of the model server")
    command.add_argument("--model-host", help="Host header, so that the gateway can pick the route")
    command.add_argument("--model-name", required=True, help="name in the model server URLs")
    command.add_argument("--port", type=int, default=8080)
    command.add_argument("--metrics-port", type=int, default=9090)
    command.set_defaults(run=api)

    command = commands.add_parser(
        "backfill", help="predict the sessions of the past that have no predictions"
    )
    command.add_argument(
        "--published", type=Path, required=True, help="file with the sessions that have, one a line"
    )
    command.add_argument("--prices", type=Path, default=Path("data/validated/prices.parquet"))
    command.add_argument("--features-dir", type=Path, default=Path("data/features"))
    command.add_argument("--universe", type=Path, default=Path("config/universe.yaml"))
    command.add_argument("--output-dir", type=Path, default=Path("data/backfill"))
    command.set_defaults(run=backfill)

    command = commands.add_parser(
        "materialize", help="copy finished sessions from object storage into PostgreSQL"
    )
    command.add_argument("--source", required=True, help="s3:// or a folder of sessions")
    command.add_argument(
        "--session", type=date.fromisoformat, help="load this session again, even if it is stored"
    )
    command.add_argument(
        "--next-session",
        type=date.fromisoformat,
        help="the session after --session, stored with its features",
    )
    command.set_defaults(run=materialize)

    command = commands.add_parser(
        "score", help="compare past predictions with the returns that followed"
    )
    command.add_argument("--features-dir", type=Path, default=Path("data/features"))
    command.set_defaults(run=score_predictions)

    command = commands.add_parser(
        "save-foreign", help="store what foreign investors bought and sold, one file per session"
    )
    command.add_argument("--to", required=True, help="s3:// or a folder")
    command.add_argument("--since", type=date.fromisoformat, default=date(2026, 4, 8))
    command.add_argument(
        "--session", type=date.fromisoformat, help="default: the newest date in the DNSE prices"
    )
    command.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    command.add_argument("--universe", type=Path, default=Path("config/universe.yaml"))
    command.set_defaults(run=save_foreign)

    command = commands.add_parser(
        "save-news", help="store the items of public RSS feeds, one file per day of publication"
    )
    command.add_argument("--to", required=True, help="s3:// or a folder")
    command.add_argument("--feeds", type=Path, default=Path("config/news.yaml"))
    command.set_defaults(run=save_news)

    command = commands.add_parser(
        "save-answers", help="copy what the API answered from PostgreSQL to object storage"
    )
    command.add_argument("--to", required=True, help="s3:// or a folder")
    command.set_defaults(run=save_answers)

    command = commands.add_parser(
        "check-answers", help="compute every answer of the API again and compare"
    )
    command.add_argument("--source", required=True, help="s3:// or a folder of sessions")
    command.set_defaults(run=check_answers)

    command = commands.add_parser(
        "check-drift", help="compare the features of a session with what the model learned from"
    )
    source = command.add_mutually_exclusive_group(required=True)
    source.add_argument("--source", help="s3:// or a folder of sessions")
    source.add_argument(
        "--features-dir",
        type=Path,
        help="compare the latest session here with the champion, and only print",
    )
    command.add_argument("--universe", type=Path, default=Path("config/universe.yaml"))
    command.add_argument(
        "--export", type=Path, help="write the compared features of each session here"
    )
    command.set_defaults(run=check_drift)
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = build_parser()
    args = parser.parse_args()
    if args.run is materialize and args.next_session is not None and args.session is None:
        parser.error("--next-session requires --session")
    args.run(args)
