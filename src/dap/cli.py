"""Command line entry point: `dap health|sentiment|anomalies|vuln ...`."""

import argparse
import json
import logging
import sys
from pathlib import Path

from dap.common import paths
from dap.common.manifest import ManifestMismatch, load_manifest


def _health_fetch(args: argparse.Namespace) -> int:
    from dap.health.fetch import fetch_all

    manifest = load_manifest(args.manifest or paths.manifest_path())
    raw = Path(args.raw_dir) if args.raw_dir else paths.raw_dir()
    try:
        done = fetch_all(manifest, raw, only=args.only, force=args.force)
    except ManifestMismatch as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for sid, path in done.items():
        print(f"ok  {sid:32} {path}")
    return 0


def _health_build(args: argparse.Namespace) -> int:
    from dap.health.build import build

    try:
        out = build(raw_dir=Path(args.raw_dir) if args.raw_dir else paths.raw_dir())
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {out['table']}")
    print(f"wrote {out['summary']}")
    s = out["stats"]
    print(f"{s['sa3_count']} SA3s, {s['sa3_with_target']} with a {s['target_year']} target")
    return 0


def _health_train(args: argparse.Namespace) -> int:
    from dap.health.train import train

    try:
        out = train()
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {out['results']}")
    print(f"wrote {out['residuals']}")
    for f in out["figures"]:
        print(f"wrote {f}")
    models = out["stats"]["models"]
    for m in models.values():
        sp, rd = m["spatial"]["r2"]["mean"], m["random"]["r2"]["mean"]
        print(f"{m['label']:26} R2 grouped by SA4 {sp:6.3f}   random {rd:6.3f}")
    return 0


def _health_report(args: argparse.Namespace) -> int:
    from dap.health.report import report

    try:
        out = report()
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


def _sentiment_fetch(args: argparse.Namespace) -> int:
    from dap.health.fetch import fetch_all

    manifest = load_manifest(paths.sentiment_manifest_path())
    try:
        done = fetch_all(manifest, paths.raw_dir(), force=args.force)
    except ManifestMismatch as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for sid, path in done.items():
        print(f"ok  {sid:32} {path}")
    return 0


def _sentiment_transformer(args: argparse.Namespace) -> int:
    from dap.sentiment.data import load_reviews
    from dap.sentiment.transformer import predict, tuning_sample, validation_cache_path

    try:
        reviews, _ = load_reviews()
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if args.split == "validation":
        todo, out = tuning_sample(reviews), validation_cache_path()
    else:
        todo, out = reviews[reviews.in_eval], None
    out = predict(todo[["review_id", "text"]], out=out, limit=args.limit)
    print(f"wrote {out}")
    return 0


def _sentiment_finetune(args: argparse.Namespace) -> int:
    from dap.sentiment.data import load_reviews
    from dap.sentiment.finetune import run

    try:
        reviews, _ = load_reviews()
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    out = run(reviews, limit=args.limit)
    print(f"wrote {out}")
    return 0


def _sentiment_train(args: argparse.Namespace) -> int:
    from dap.sentiment.train import train

    try:
        out = train()
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {out['results']}")
    for f in out["figures"]:
        print(f"wrote {f}")
    for m in out["stats"]["models"].values():
        f1 = m["macro_f1"]
        ci = f"{f1['ci_low']:.3f} to {f1['ci_high']:.3f}"
        print(f"{m['label']:34} macro-F1 {f1['estimate']:.3f} ({ci})")
    return 0


def _anomalies_fetch(args: argparse.Namespace) -> int:
    from dap.health.fetch import fetch_all

    manifest = load_manifest(args.manifest or paths.anomalies_manifest_path())
    raw = Path(args.raw_dir) if args.raw_dir else paths.raw_dir()
    try:
        done = fetch_all(manifest, raw, force=args.force)
    except ManifestMismatch as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for sid, path in done.items():
        print(f"ok  {sid:32} {path}")
    return 0


def _anomalies_train(args: argparse.Namespace) -> int:
    from dap.anomalies.train import train

    try:
        out = train()
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for key in ("results", "signals"):
        print(f"wrote {out[key]}")
    for f in out["figures"]:
        print(f"wrote {f}")
    d = out["stats"]["decay"]["scaled"]
    for x in ("post_sample", "post_pub"):
        c = d[x]
        print(f"{x:12} {c['coef']:+.3f}  t (month cluster) {c['t_month_cluster']:.2f}")
    return 0


def _vuln_fetch(args: argparse.Namespace) -> int:
    from dap.vuln.fetch import fetch_all

    manifest = load_manifest(args.manifest or paths.vuln_manifest_path())
    raw = Path(args.raw_dir) if args.raw_dir else paths.raw_dir()
    interim = Path(args.interim_dir) if args.interim_dir else None
    try:
        done = fetch_all(
            manifest,
            raw,
            only=args.only,
            force=args.force,
            record_checksums=args.write_checksums,
            interim=interim,
        )
    except ManifestMismatch as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for sid, path in done.items():
        print(f"ok  {sid:32} {path}")
    return 0


def _vuln_build(args: argparse.Namespace) -> int:
    from dap.vuln.build import build

    try:
        out = build(
            manifest_path=args.manifest,
            raw_dir=Path(args.raw_dir) if args.raw_dir else None,
            interim=Path(args.interim_dir) if args.interim_dir else None,
            processed=Path(args.processed_dir) if args.processed_dir else None,
            reports=Path(args.reports_dir) if args.reports_dir else None,
        )
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {out['table']}")
    print(f"wrote {out['epss']}")
    print(f"wrote {out['summary']}")
    s = out["stats"]
    print(f"{s['cves_as_published']} CVEs as first published; EPSS {s['epss']['rows']:,} rows")
    for split, x in sorted(s["by_split"].items()):
        print(
            f"{split:9} KEV {x['kev_365']:5} of {x['kev_eligible']:7}   Exploit-DB {x['edb_365']:5}"
        )
    return 0


def _vuln_train(args: argparse.Namespace) -> int:
    from dap.vuln.train import train

    try:
        out = train()
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {out['results']}")
    for f in out["figures"]:
        print(f"wrote {f}")
    for key, r in out["stats"]["labels"].items():
        for slice_name in ("all", "after_7d"):
            m = r["test"][slice_name]["models"]["main"]["recall_top_1pct"]
            print(f"{key:4} {slice_name:9} main model recall in the top 1%: {m['estimate']:.3f}")
    return 0


def _vuln_bench(args: argparse.Namespace) -> int:
    from dap.vuln import bench

    if args.render_only:
        r = json.loads(bench.results_path().read_text(encoding="utf-8"))
    else:
        try:
            r = bench.bench(
                engines=tuple(args.engines),
                queries=tuple(args.queries),
                scopes=tuple(args.scopes),
                repeats=args.repeats,
                threads=args.threads,
                cap_gb=args.memory_cap_gb,
            )
        except FileNotFoundError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        print(f"wrote {bench.write(r, Path(args.out) if args.out else None)}")
        if args.out:
            return 0
    if bench.update(r):
        print(f"updated {bench.doc_path()}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dap", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true", help="log progress")
    projects = parser.add_subparsers(dest="project", required=True)

    health = projects.add_parser("health", help="avoidable hospital admissions project")
    hcmd = health.add_subparsers(dest="command", required=True)
    fetch = hcmd.add_parser("fetch", help="download raw data and check it against the manifest")
    fetch.add_argument("--manifest", type=Path, help="manifest file (default: data/manifest.yaml)")
    fetch.add_argument("--raw-dir", help="where raw files go (default: data/raw)")
    fetch.add_argument("--only", nargs="+", metavar="ID", help="fetch only these source ids")
    fetch.add_argument("--force", action="store_true", help="download again even if verified")
    fetch.set_defaults(func=_health_fetch)
    build = hcmd.add_parser("build", help="clean and join the raw data into one SA3 table")
    build.add_argument("--raw-dir", help="where raw files are (default: data/raw)")
    build.set_defaults(func=_health_build)
    train = hcmd.add_parser("train", help="spatial statistics, models and reports/results.json")
    train.set_defaults(func=_health_train)
    report = hcmd.add_parser("report", help="the interactive map, reports/map/index.html")
    report.set_defaults(func=_health_report)

    sentiment = projects.add_parser("sentiment", help="sentiment evaluation project")
    scmd = sentiment.add_subparsers(dest="command", required=True)
    sfetch = scmd.add_parser(
        "fetch", help="download the reviews and check them against the manifest"
    )
    sfetch.add_argument("--force", action="store_true", help="download again even if verified")
    sfetch.set_defaults(func=_sentiment_fetch)
    trans = scmd.add_parser(
        "transformer", help="run RoBERTa on the evaluation sample and cache it (needs --group nlp)"
    )
    trans.add_argument("--limit", type=int, help="only score this many more reviews")
    trans.add_argument(
        "--split",
        choices=["test", "validation"],
        default="test",
        help="the evaluation sample (default), or the validation sample used to tune the rule",
    )
    trans.set_defaults(func=_sentiment_transformer)
    tune = scmd.add_parser(
        "finetune",
        help="fine-tune DistilRoBERTa on training reviews and cache its predictions (--group nlp)",
    )
    tune.add_argument(
        "--limit", type=int, help="fine-tune on only this many reviews (a quick check)"
    )
    tune.set_defaults(func=_sentiment_finetune)
    strain = scmd.add_parser("train", help="fit the baselines, evaluate everything, write results")
    strain.set_defaults(func=_sentiment_train)

    anomalies = projects.add_parser("anomalies", help="anomaly decay project")
    acmd = anomalies.add_subparsers(dest="command", required=True)
    afetch = acmd.add_parser(
        "fetch", help="download the Open Source Asset Pricing files and check them"
    )
    afetch.add_argument(
        "--manifest", type=Path, help="manifest file (default: data/anomalies_manifest.yaml)"
    )
    afetch.add_argument("--raw-dir", help="where raw files go (default: data/raw)")
    afetch.add_argument("--force", action="store_true", help="download again even if verified")
    afetch.set_defaults(func=_anomalies_fetch)
    atrain = acmd.add_parser("train", help="run every analysis and write the results and figures")
    atrain.set_defaults(func=_anomalies_train)

    vuln = projects.add_parser("vuln", help="vulnerability exploitation project")
    vcmd = vuln.add_subparsers(dest="command", required=True)
    vfetch = vcmd.add_parser(
        "fetch", help="download and check the CVE, KEV, Exploit-DB and EPSS data"
    )
    vfetch.add_argument("--manifest", type=Path, help="default: data/vuln_manifest.yaml")
    vfetch.add_argument("--raw-dir", help="where raw files go (default: data/raw)")
    vfetch.add_argument(
        "--interim-dir", help="where record histories go (default: data/interim/vuln)"
    )
    vfetch.add_argument("--only", nargs="+", metavar="ID", help="fetch only these source ids")
    vfetch.add_argument("--force", action="store_true", help="download again even if verified")
    vfetch.add_argument(
        "--write-checksums",
        action="store_true",
        help="maintainer only: try every EPSS day and rewrite the checksum list",
    )
    vfetch.set_defaults(func=_vuln_fetch)
    vbuild = vcmd.add_parser("build", help="build the CVE table and the EPSS Parquet dataset")
    vbuild.add_argument("--manifest", type=Path, help="default: data/vuln_manifest.yaml")
    vbuild.add_argument("--raw-dir", help="default: data/raw")
    vbuild.add_argument("--interim-dir", help="default: data/interim/vuln")
    vbuild.add_argument("--processed-dir", help="default: data/processed/vuln")
    vbuild.add_argument("--reports-dir", help="default: reports/vuln")
    vbuild.set_defaults(func=_vuln_build)
    vtrain = vcmd.add_parser("train", help="fit the models, score the test year, write results")
    vtrain.set_defaults(func=_vuln_train)
    vbench = vcmd.add_parser(
        "bench", help="time pandas, Polars and DuckDB on the same EPSS queries"
    )
    vbench.add_argument("--engines", nargs="+", default=["pandas", "polars", "duckdb"])
    vbench.add_argument("--queries", nargs="+", default=["monthly", "first", "asof"])
    vbench.add_argument("--scopes", nargs="+", default=["month", "quarter", "year", "all"])
    vbench.add_argument("--repeats", type=int, default=3, help="timed runs per cell (default 3)")
    vbench.add_argument("--threads", type=int, default=4, help="threads per engine (default 4)")
    vbench.add_argument(
        "--memory-cap-gb", type=float, default=5.0, help="stop any run past this (default 5)"
    )
    vbench.add_argument(
        "--out", help="write the results here instead, and leave benchmarks.md alone"
    )
    vbench.add_argument(
        "--render-only",
        action="store_true",
        help="rewrite benchmarks.md from the saved results without running anything",
    )
    vbench.set_defaults(func=_vuln_bench)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s"
    )
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
