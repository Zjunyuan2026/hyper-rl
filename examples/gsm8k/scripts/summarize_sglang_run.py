# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Extract bounded failure context from one local run without copying checkpoints or environment variables."""

import argparse
from collections import deque
import json
from pathlib import Path
import re


_ERROR = re.compile(r"Traceback \(most recent call last\)|\b(?:ERROR|FATAL)\b|\w+(?:Error|Exception):|out of memory",
                    re.I)
_SECRET = re.compile(r"(?i)((?:authorization|password|api[_-]?key|access[_-]?token)\s*[:=]\s*).*")


def _excerpt(path: Path, limit: int) -> list[str]:
    """Keep the first error context and final lines even when shutdown messages repeat."""
    previous = deque(maxlen=6)
    tail = deque(maxlen=limit)
    context = {}
    remaining = 0
    with path.open(encoding="utf-8", errors="replace") as stream:
        for number, line in enumerate(stream, 1):
            if "override=" in line:
                continue
            value = _SECRET.sub(r"\1[redacted]", line.rstrip())[:900]
            if not context and _ERROR.search(value):
                context.update(previous)
                remaining = 22
            if remaining:
                context[number] = value
                remaining -= 1
            previous.append((number, value))
            tail.append((number, value))
    context.update(tail)
    return [f"{i}: {line}" for i, line in sorted(context.items())]


def summarize(folder: Path) -> str:
    """Read only known diagnostic files under one result directory."""
    sections = []
    files = [(folder / name, 24) for name in (
        "exit_code", "run-info.txt", "launcher.log", "train.log", "probe.log", "two-step-evidence.json",
    )]
    for path in sorted(folder.glob("failure-rank-*.json")):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            trace = _SECRET.sub(r"\1[redacted]", record["traceback"][-4500:])
            details = {key: record.get(key) for key in ("time", "rank", "pid", "stage", "step")}
            sections.append(f"\n[{path.name}] {details}\n{trace}")
        except (ValueError, KeyError, TypeError):
            files.append((path, 3))
    servers = folder / "sglang"
    if not servers.is_symlink():
        files.extend((path, 6) for path in sorted(servers.glob("replica-*-v*.log")))
    for path, limit in files:
        if path.is_file() and not path.is_symlink():
            sections.append(f"\n[{path.relative_to(folder)}]")
            sections.extend(_excerpt(path, limit))
    return "\n".join(sections)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(summarize(args.folder))
