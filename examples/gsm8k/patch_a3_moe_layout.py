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
"""Repair the Transformers MoE flatten operation inside the disposable container."""
import ast
import hashlib
import json
from importlib.metadata import distribution
from pathlib import Path


def main() -> None:
    """Patch the known MoE view expression and retain a reproducible record."""
    package = distribution("transformers")
    if package.version != "5.14.1":
        raise RuntimeError(f"Expected Transformers 5.14.1, got {package.version}")
    path = Path(package.locate_file("transformers/models/qwen3_moe/modeling_qwen3_moe.py"))
    before = path.read_text(encoding="utf-8")
    tree = ast.parse(before)
    blocks = [node for node in tree.body if isinstance(node, ast.ClassDef)
              and node.name == "Qwen3MoeSparseMoeBlock"]
    if len(blocks) != 1:
        raise RuntimeError("Expected exactly one Qwen3MoeSparseMoeBlock")
    block = blocks[0]
    lines = before.splitlines(keepends=True)
    source = "".join(lines[block.lineno - 1:block.end_lineno])
    old = "hidden_states_reshaped = hidden_states.view(-1, hidden_dim)"
    new = "hidden_states_reshaped = hidden_states.reshape(-1, hidden_dim)"
    if source.count(old) == 1 and new not in source:
        updated = source.replace(old, new)
        after = "".join(lines[:block.lineno - 1]) + updated + "".join(lines[block.end_lineno:])
        ast.parse(after)
        path.write_text(after, encoding="utf-8")
        status = "patched"
    elif source.count(new) == 1 and old not in source:
        after = before
        status = "already_patched"
    else:
        raise RuntimeError("Unexpected MoE source; refusing to apply compatibility patch")
    output = Path("/results")
    output.mkdir(parents=True, exist_ok=True)
    record = {
        "transformers": package.version, "file": str(path), "status": status,
        "before_sha256": hashlib.sha256(before.encode()).hexdigest(),
        "after_sha256": hashlib.sha256(after.encode()).hexdigest(),
        "change": "Qwen3MoeSparseMoeBlock flatten view -> reshape",
    }
    (output / "moe-layout-compatibility.json").write_text(json.dumps(record, indent=2) + "\n")
    print("A3_MOE_LAYOUT_COMPATIBILITY", json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
