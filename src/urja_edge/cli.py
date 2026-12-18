"""CLI entrypoint for Urja-Edge benchmark, one-command demo, and config signing."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Sequence

from urja_edge.controllers import ALL_CONTROLLERS, create_controller
from urja_edge.datasets import SyntheticSceneDataset
from urja_edge.eval import EpisodeMetrics, evaluate_controller, plot_pareto_frontiers
from urja_edge.hal import create_backend
from urja_edge.pipeline import SimulatedDetector
from urja_edge.security import load_config, write_signed_config


def run_benchmark(
    config_path: str | Path = "configs/default.yaml",
    output_dir: str | Path = "results",
    controllers: Sequence[str] = ALL_CONTROLLERS,
    require_signature: bool | None = None,
) -> tuple[list[EpisodeMetrics], Path]:
    """Run all selected controllers/baselines, save JSON, Pareto plot, and Markdown report."""
    cfg = load_config(config_path, require_signature=require_signature)
    seed = int(cfg.get("seed", 42))
    ds_cfg = cfg.get("dataset", {})
    sla_cfg = cfg.get("sla", {})

    dataset = list(
        SyntheticSceneDataset(
            num_frames=int(ds_cfg.get("num_frames", 180)),
            width=int(ds_cfg.get("width", 640)),
            height=int(ds_cfg.get("height", 480)),
            scenarios=ds_cfg.get("scenarios", ["empty", "sparse", "crowded"]),
            seed=seed,
        )
    )
    hal = create_backend(cfg)
    detector = SimulatedDetector(seed=seed)

    results: list[EpisodeMetrics] = []
    for name in controllers:
        ctrl = create_controller(name, cfg)
        metrics = evaluate_controller(ctrl, dataset, hal, detector, cfg)
        results.append(metrics)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(
        json.dumps([m.to_dict() for m in results], indent=2), encoding="utf-8"
    )

    max_q = next((m.ap50 for m in results if m.controller == "always_max_quality"), None)
    min_ap50 = (max_q - float(sla_cfg.get("max_ap50_drop", 0.05))) if max_q is not None else None
    deadline_ms = float(sla_cfg.get("latency_deadline_ms", 33.0))
    plot_path = plot_pareto_frontiers(
        results, out / "pareto_frontiers.png", deadline_ms=deadline_ms, min_ap50=min_ap50
    )
    _write_markdown_report(results, out / "results_report.md", deadline_ms=deadline_ms, min_ap50=min_ap50)
    return results, plot_path


def _write_markdown_report(
    results: Sequence[EpisodeMetrics],
    report_path: Path,
    deadline_ms: float,
    min_ap50: float | None,
) -> None:
    lines = [
        "# Urja-Edge Benchmark Report",
        "",
        f"- **Latency SLA (p95)**: <= {deadline_ms:.1f} ms",
        f"- **Accuracy Floor (AP@50)**: >= {min_ap50:.3f}" if min_ap50 is not None else "- **Accuracy Floor**: N/A",
        "",
        "| Controller | Energy/Frame (mJ) | Avg Power (W) | p50 (ms) | p95 (ms) | Miss Rate | AP@50 | mAP | EDP (mJ*s) | Battery (h) | Fallbacks |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in results:
        lines.append(
            f"| `{m.controller}` | {m.energy_per_frame_mj:.1f} | {m.avg_power_w:.2f} | "
            f"{m.p50_latency_ms:.2f} | {m.p95_latency_ms:.2f} | {m.deadline_miss_rate:.1%} | "
            f"{m.ap50:.3f} | {m.map_50_95:.3f} | {m.energy_delay_product_mjs:.2f} | "
            f"{m.projected_battery_hours:.2f} | {m.safety_fallbacks} |"
        )
    lines.extend(["", "![Pareto Frontiers](pareto_frontiers.png)", ""])
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="urja-edge", description="Urja-Edge CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    demo_p = sub.add_parser("demo", help="Run one-command end-to-end simulated demo")
    demo_p.add_argument("--config", default="configs/default.yaml")
    demo_p.add_argument("--out", default="results")

    sign_p = sub.add_parser("sign-config", help="Sign a YAML config with HMAC-SHA256")
    sign_p.add_argument("--config", required=True)
    sign_p.add_argument("--out", required=True)
    sign_p.add_argument("--key-env", default="URJA_CONFIG_SIGNING_KEY")

    args = parser.parse_args(argv)
    if args.cmd == "demo":
        results, plot_path = run_benchmark(args.config, args.out)
        print(f"Urja-Edge demo complete. Results saved to {args.out}/ (plot: {plot_path})")
        for m in results:
            print(
                f"  {m.controller:22s} | E={m.energy_per_frame_mj:6.1f} mJ | "
                f"p95={m.p95_latency_ms:5.2f} ms | AP@50={m.ap50:.3f} | EDP={m.energy_delay_product_mjs:5.2f}"
            )
        return 0

    if args.cmd == "sign-config":
        key = os.environ.get(args.key_env, "")
        if not key:
            raise SystemExit(f"Environment variable `{args.key_env}` must be set.")
        cfg = load_config(args.config, require_signature=False)
        out = write_signed_config(cfg, args.out, key)
        print(f"Signed config written to {out}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
