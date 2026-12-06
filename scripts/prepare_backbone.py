# Copyright 2026 Q3DPress Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Materialize a clean Video-3D-LLM runtime from its pinned Git revision."""

import argparse
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

REVISION = "3ff70e8885a9c1de10dc719858a3fa63977ce9e3"
ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--upstream",
        type=Path,
        required=True,
        help="Path to a local clone of https://github.com/LaVi-Lab/Video-3D-LLM",
    )
    parser.add_argument(
        "--runtime",
        type=Path,
        required=True,
        help="Destination directory for the prepared Video-3D-LLM runtime.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace --runtime if it already exists.",
    )
    args = parser.parse_args()
    target = args.runtime.resolve()
    if target.exists():
        if not args.overwrite:
            parser.error(
                f"Runtime directory already exists: {target} (pass --overwrite to replace it)."
            )
        shutil.rmtree(target)
    target.parent.mkdir(exist_ok=True, parents=True)

    extract_kwargs = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "runtime"
        stage.mkdir()
        with tempfile.TemporaryFile() as stream:
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(args.upstream),
                    "archive",
                    REVISION,
                    "llava",
                    "LICENSE",
                ],
                stdout=stream,
                check=True,
            )
            stream.seek(0)
            with tarfile.open(fileobj=stream) as archive:
                archive.extractall(stage, **extract_kwargs)
        shutil.copytree(
            ROOT / "backends/video3d/llava", stage / "llava", dirs_exist_ok=True
        )
        stage.rename(target)
    print(f"Prepared Video-3D-LLM ({REVISION[:10]}) in {target}")


if __name__ == "__main__":
    main()
