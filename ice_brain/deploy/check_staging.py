"""Refuse staging when it would interrupt an existing workload."""

import json
import sys


def check(data, names):
    for deployment in data["items"]:
        if deployment["metadata"]["name"] not in names:
            continue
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
        if not sys.argv[1:]:
            raise ValueError("At least one target deployment is required.")
        check(json.load(sys.stdin), set(sys.argv[1:]))
    except (ValueError, KeyError, TypeError) as exc:
        sys.exit(str(exc))
