"""Refuse staging when it would interrupt an existing workload."""

import json
import sys


def check(data):
    for deployment in data["items"]:
        if deployment.get("spec", {}).get("replicas", 1) > 0 or any(
            deployment.get("status", {}).get(key, 0) > 0
            for key in ("replicas", "readyReplicas", "availableReplicas")
        ):
            raise ValueError(
                f"Active deployment {deployment['metadata']['name']}: "
                "refusing to stage or stop running work."
            )


if __name__ == "__main__":
    try:
        check(json.load(sys.stdin))
    except (ValueError, KeyError, TypeError) as exc:
        sys.exit(str(exc))
