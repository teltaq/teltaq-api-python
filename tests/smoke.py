"""Live smoke check against a real Teltaq workspace (read-only, no messages spent).

    TELTAQ_API_KEY=tq_sk_... python tests/smoke.py

Lists models, tools, agents, workflows, apps and suites. Exits non-zero on the
first failure. Used by the manual "Smoke (live API)" workflow.
"""
from __future__ import annotations

import os
import sys

from openai import OpenAI


def main() -> int:
    key = os.environ.get("TELTAQ_API_KEY")
    if not key:
        print("Set TELTAQ_API_KEY.", file=sys.stderr)
        return 2
    base = os.environ.get("TELTAQ_BASE_URL", "https://api.teltaq.com/v1")
    client = OpenAI(base_url=base, api_key=key, max_retries=1)
    print(f"models: {len(client.models.list().data)}")
    for path in ("/tools", "/agents", "/workflows", "/apps", "/suites"):
        data = client.get(path, cast_to=object)["data"]
        print(f"{path.strip('/')}: {len(data)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
