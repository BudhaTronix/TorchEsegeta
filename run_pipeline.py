import argparse
import sys
from datetime import datetime

from runner import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run TorchEsegeta pipeline with a JSON config.")
    parser.add_argument(
        "--config",
        default="cfg_Misc_Seg_2d.json",
        help="Path to configuration JSON file. Default: cfg_Misc_Seg_2d.json",
    )
    parser.add_argument(
        "--tag",
        default=f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        help="Output tag used by pipeline.",
    )
    parser.add_argument(
        "--target",
        default=None,
        help="Comma separated target ids, e.g. '0' or '0,1'.",
    )
    parser.add_argument(
        "--output-path",
        default=None,
        help="Override output path from config.",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Optional model checkpoint path.",
    )
    parser.add_argument(
        "--multi-process",
        action="store_true",
        help="Use Pipeline_multi_process instead of Pipeline.",
    )
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        run_pipeline(
            config_path=args.config,
            tag=args.tag,
            target=args.target,
            output_path=args.output_path,
            checkpoint=args.checkpoint,
            multi_process=args.multi_process,
        )
    except Exception as exc:
        print(f"Pipeline run failed: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
