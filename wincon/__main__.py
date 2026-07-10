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

    p_train = sub.add_parser("train", help="train the win-probability model")
    p_train.add_argument("--features", default="data/features.csv")
    p_train.add_argument("--out", default="data/winprob.json")

    p_swings = sub.add_parser("swings", help="biggest win-prob swings in your games")
    p_swings.add_argument("--riot-id", default=DEFAULT_RIOT_ID)
    p_swings.add_argument("--last", type=int, default=10)
    p_swings.add_argument("--model", default="data/winprob.json")

    args = parser.parse_args()
    if args.command == "swings":
        from .swings import report

        report(args.riot_id, args.last, args.model)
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
        extract(args.out, all_frames=args.all_frames, patches=patches)


if __name__ == "__main__":
    main()
