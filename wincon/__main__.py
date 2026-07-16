import argparse

from .config import DEFAULT_RIOT_ID


def main():
    parser = argparse.ArgumentParser(prog="wincon")
    sub = parser.add_subparsers(dest="command", required=True)

    p_pull = sub.add_parser("pull", help="fetch ranked match history + timelines")
    p_pull.add_argument("--riot-id", default=DEFAULT_RIOT_ID)
    p_pull.add_argument("--count", type=int, default=200)

    p_stats = sub.add_parser("stats", help="summarize stored matches (sanity check)")
    p_stats.add_argument("--riot-id", default=DEFAULT_RIOT_ID)

    p_deaths = sub.add_parser("deaths", help="death-context report over your games")
    p_deaths.add_argument("--riot-id", default=DEFAULT_RIOT_ID)

    p_feat = sub.add_parser("features", help="extract training states from the corpus")
    p_feat.add_argument("--out", default="data/features.csv")
    p_feat.add_argument(
        "--all-frames", action="store_true", help="every frame instead of 5-min sampling"
    )
    p_feat.add_argument(
        "--patches", help="comma-separated gameVersion prefixes to keep, e.g. 16.13,16.12"
    )
    p_feat.add_argument("--corpus", help="corpus db path (default: data/corpus.db)")

    p_train = sub.add_parser("train", help="train the win-probability model")
    p_train.add_argument("--features", default="data/features.csv")
    p_train.add_argument("--out", default="data/winprob.json")

    p_swings = sub.add_parser("swings", help="biggest win-prob swings in your games")
    p_swings.add_argument("--riot-id", default=DEFAULT_RIOT_ID)
    p_swings.add_argument("--last", type=int, default=10)
    p_swings.add_argument("--model", default="data/winprob-current.json")
    p_swings.add_argument(
        "--journal",
        nargs="?",
        const="docs/journal.md",
        help="append new games to a markdown review journal (default: docs/journal.md)",
    )

    p_tax = sub.add_parser("tax", help="build the death-tax table from the corpus")
    p_tax.add_argument("--model", default="data/winprob-current.json")
    p_tax.add_argument("--out", default="data/deathtax.json")
    p_tax.add_argument("--patches", help="comma-separated gameVersion prefixes")
    p_tax.add_argument("--corpus", help="corpus db path (default: data/corpus.db)")

    p_judge = sub.add_parser("judge", help="net WP ledger: your deaths and kills priced against the corpus")
    p_judge.add_argument("--riot-id", default=DEFAULT_RIOT_ID)
    p_judge.add_argument("--model", default="data/winprob-current.json")
    p_judge.add_argument("--tax", default="data/deathtax-current.json")

    p_prices = sub.add_parser("prices", help="print the corpus price list (death/kill/trade per state)")
    p_prices.add_argument("--tax", default="data/deathtax-current.json")
    p_prices.add_argument("--role", help="role-specific prices: TOP/JUNGLE/MIDDLE/BOTTOM/UTILITY")

    p_retrain = sub.add_parser(
        "retrain",
        help="features + train + tax for the newest patch with enough corpus games",
    )
    p_retrain.add_argument(
        "--min-matches", type=int, default=5000,
        help="corpus games a patch needs before it becomes the current model",
    )
    p_retrain.add_argument("--patch", help="skip detection and retrain this patch, e.g. 16.14")
    p_retrain.add_argument("--force", action="store_true", help="redo steps whose outputs exist")
    p_retrain.add_argument("--corpus", help="corpus db path (default: data/corpus.db)")
    p_retrain.add_argument(
        "--label", default="",
        help="artifact name tag, e.g. master -> winprob-master-current.json",
    )

    args = parser.parse_args()
    if args.command == "tax":
        from .judge import build_tax

        patches = args.patches.split(",") if args.patches else None
        build_tax(args.model, args.out, patches=patches, corpus_db=args.corpus)
    elif args.command == "judge":
        from .judge import judge

        judge(args.riot_id, args.model, args.tax)
    elif args.command == "prices":
        from .judge import prices

        prices(args.tax, role=args.role)
    elif args.command == "retrain":
        from .retrain import retrain

        retrain(
            args.min_matches,
            patch=args.patch,
            force=args.force,
            corpus_db=args.corpus,
            label=args.label,
        )
    elif args.command == "swings":
        from .swings import report

        report(args.riot_id, args.last, args.model, journal=args.journal)
    elif args.command == "train":
        from .model import train

        train(args.features, args.out)
    elif args.command == "pull":
        from .pull import pull

        pull(args.riot_id, args.count)
    elif args.command == "stats":
        from .stats import stats

        stats(args.riot_id)
    elif args.command == "deaths":
        from .deaths import report

        report(args.riot_id)
    elif args.command == "features":
        from .features import extract

        patches = args.patches.split(",") if args.patches else None
        extract(args.out, all_frames=args.all_frames, patches=patches, corpus_db=args.corpus)


if __name__ == "__main__":
    main()
