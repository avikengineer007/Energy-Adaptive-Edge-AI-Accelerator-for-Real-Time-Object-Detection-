"""One-command Urja-Edge end-to-end demo script."""

from urja_edge.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["demo", "--config", "configs/default.yaml", "--out", "results"]))
