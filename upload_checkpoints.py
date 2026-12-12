"""Attach finished Transformer checkpoints to their original W&B runs as model artifacts.

Training does not upload checkpoints; this script is run afterwards for the runs worth keeping.
Each artifact `model-<run id>` (alias `best`) holds best.pt and the files needed to restore it:
config.json, summary.json, tokenizer/, and encoder_config/. The run folder is found through the
W&B run ID in its summary.json. No GPU is needed.

Usage:
    uv run python upload_checkpoints.py <run id> [<run id> ...]
"""

import argparse
import json
from pathlib import Path

import wandb

from src.art_reasoning.tracking import DEFAULT_ENTITY, DEFAULT_PROJECT


def find_run_dirs(outputs: Path, run_ids: set[str]) -> dict[str, Path]:
    run_dirs = {}
    for summary_path in outputs.glob("*/summary.json"):
        run_id = json.loads(summary_path.read_text()).get("wandb_run_id")
        if run_id in run_ids:
            run_dirs[run_id] = summary_path.parent
    return run_dirs


def upload(run_id: str, run_dir: Path, entity: str, project: str) -> None:
    summary = json.loads((run_dir / "summary.json").read_text())
    # Reopening the finished run attaches the artifact to it; metrics and config stay unchanged.
    run = wandb.init(entity=entity, project=project, id=run_id, resume="must")
    artifact = wandb.Artifact(f"model-{run_id}", type="model", metadata={
        "run_dir": run_dir.name,
        "best_epoch": summary["best_epoch"],
        "best_validation_accuracy": summary["best_validation_accuracy"],
        "best_validation_loss": summary["best_validation_loss"],
    })
    for name in ("best.pt", "config.json", "summary.json"):
        artifact.add_file(str(run_dir / name))
    artifact.add_dir(str(run_dir / "tokenizer"), name="tokenizer")
    artifact.add_dir(str(run_dir / "encoder_config"), name="encoder_config")
    run.log_artifact(artifact, aliases=["best"])
    run.finish()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_ids", nargs="+", help="W&B run IDs of finished training runs")
    parser.add_argument("--outputs", type=Path, default=Path("outputs/project2"),
                        help="Folder containing the run folders (default: outputs/project2)")
    parser.add_argument("--entity", default=DEFAULT_ENTITY)
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    args = parser.parse_args()
    run_dirs = find_run_dirs(args.outputs, set(args.run_ids))
    missing = set(args.run_ids) - run_dirs.keys()
    if missing:
        parser.error(f"no run folder with summary.json in {args.outputs} for: {sorted(missing)}")
    # Only checkpoints that passed the restore check at the end of training are uploaded.
    unverified = [run_id for run_id, run_dir in run_dirs.items()
                  if not json.loads((run_dir / "summary.json").read_text()).get("checkpoint_verified")]
    if unverified:
        parser.error(f"checkpoint not verified for: {sorted(unverified)}")
    for run_id, run_dir in sorted(run_dirs.items()):
        upload(run_id, run_dir, args.entity, args.project)
        print(f"Uploaded {run_dir.name} -> {run_id}", flush=True)


if __name__ == "__main__":
    main()
