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
"""Score one complete validation split with Video-3D-LLM's native metrics."""

import argparse
import json
from pathlib import Path
import sys


def score(task, annotations, predictions, keep, runtime, intermediate_keep=0.25):
    runtime_str = str(runtime.resolve())
    if runtime_str not in sys.path:
        sys.path.insert(0, runtime_str)
    from llava.eval.caption_eval.bleu.bleu import Bleu
    from llava.eval.caption_eval.cider.cider import Cider

    questions = json.loads(annotations.read_text(encoding="utf-8"))
    records = [
        json.loads(line)
        for line in predictions.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_id = {r["sample_id"]: r for r in records}
    if (
        len(by_id) != len(records)
        or len(records) != len(questions)
        or set(by_id) != {q["id"] for q in questions}
    ):
        raise ValueError(
            "Evaluation requires one prediction per validation sample, including empty proposals."
        )

    rec = {}
    refs = {}
    correct = 0
    no_proposal = 0
    target = max(1, min(6272, round(6272 * keep)))
    intermediate = max(target, min(6272, round(6272 * intermediate_keep)))
    budget = [6272, intermediate, target, 448, 448]

    def caption(text):
        return "sos " + text.replace(".", " . ").replace(",", " , ").lower() + " eos"

    for question in questions:
        key = question["id"]
        row = by_id[key]
        pred = row["pred_response"]
        if row["scene"] != question["video"]:
            raise ValueError(f"Scene mismatch for {key}")
        if task == "scan2cap" and question["box_input"] is None:
            if pred != "" or row["token_counts"] is not None:
                raise ValueError(f"Unexpected prediction for empty proposal {key}")
            no_proposal += 1
        elif row["token_counts"] != budget:
            raise ValueError(
                f"Unexpected compression budget for {key}: {row['token_counts']} (expected {budget})"
            )
        if task == "scanqa":
            refs[key] = question["metadata"]["answers"]
            rec[key] = [pred.rstrip(".")]
            correct += int(pred in refs[key])
        else:
            references = question.get(
                "annotations", [question["conversations"][1]["value"]]
            )
            refs[key] = [caption(text) for text in references]
            rec[key] = [caption(pred)]

    metrics = {"CIDEr": float(Cider().compute_score(refs, rec)[0]) * 100}
    if task == "scanqa":
        metrics["EM"] = 100 * correct / len(questions)
    else:
        metrics["BLEU-4"] = float(Bleu().compute_score(refs, rec)[0][-1]) * 100
    return {
        "task": task,
        "samples": len(records),
        "empty_proposals": no_proposal,
        "keep": keep,
        "token_flow": budget,
        "metrics": metrics,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["scanqa", "scan2cap"], required=True)
    for flag in ("runtime", "questions", "predictions", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--keep", type=float, default=0.10)
    parser.add_argument("--intermediate-keep", type=float, default=0.25)
    args = parser.parse_args()
    result = score(
        args.task,
        args.questions,
        args.predictions,
        args.keep,
        args.runtime,
        intermediate_keep=args.intermediate_keep,
    )
    text = json.dumps(result, indent=2) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(text, end="")
