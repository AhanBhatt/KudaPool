"""Download or verify the pinned model and prompt assets."""

import argparse
import sys


def main():
    if sys.argv[1:2] == ["assets"]:
        from . import assets

        return assets.main(sys.argv[2:])
    parser = argparse.ArgumentParser(prog="python -m kudapool", description=__doc__)
    parser.add_argument("command", choices=["assets"])
    parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
