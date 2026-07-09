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

    args = parser.parse_args()
    if args.command == "pull":
        from .pull import pull

        pull(args.riot_id, args.count)
    elif args.command == "stats":
        from .stats import stats

        stats(args.riot_id)


if __name__ == "__main__":
    main()
