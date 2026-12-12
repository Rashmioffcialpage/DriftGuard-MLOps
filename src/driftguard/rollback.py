"""Checkpoint and restore a local champion pointer.

This does not restart containers or change MLflow aliases.
"""

from pathlib import Path
import hashlib
import json
import os
import tempfile


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, delete=False, encoding="utf-8"
    ) as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")
        temporary = handle.name
    os.replace(temporary, path)


def checkpoint(models, destination):
    models = Path(models)
    pointer = json.loads((models / "champion.json").read_text())
    artifact = models / pointer["artifact"]
    atomic_json(destination, {
        "pointer": pointer,
        "model_sha256": digest(artifact),
    })


def restore(models, checkpoint_path):
    models = Path(models)
    saved = json.loads(Path(checkpoint_path).read_text())
    pointer = saved["pointer"]

    filename = pointer["artifact"]
    if Path(filename).name != filename:
        raise ValueError("Artifact must be a filename.")

    if digest(models / filename) != saved["model_sha256"]:
        raise ValueError("Checkpoint artifact checksum mismatch.")

    atomic_json(models / "champion.json", pointer)


def main():
    import argparse
    import fcntl

    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["checkpoint", "restore"])
    args = parser.parse_args()

    storage = root / "storage"
    storage.mkdir(exist_ok=True)
    saved = storage / "champion_checkpoint.json"

    with (storage / "retraining.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "checkpoint":
            checkpoint(root / "models", saved)
            print("Saved local champion checkpoint.")
        else:
            restore(root / "models", saved)
            print("Restored local champion pointer.")
            print("Containers and MLflow aliases were not changed.")


if __name__ == "__main__":
    main()
