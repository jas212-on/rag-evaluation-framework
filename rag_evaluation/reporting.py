from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

from .types import EvalResult


@dataclass
class EvalReport:
    results: list[EvalResult]
    metrics: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, float]:
        summary = {}
        for name in self.metrics:
            values = [
                result.scores[name]
                for result in self.results
                if result.scores.get(name) is not None
            ]
            summary[name] = sum(values) / len(values) if values else float("nan")
        return summary

    def rows(self) -> list[dict]:
        rows = []
        for result in self.results:
            row = {
                "question": result.question,
                "answer": result.answer,
                "num_contexts": len(result.contexts),
            }
            for name in self.metrics:
                score = result.scores.get(name)
                row[name] = "" if score is None else score
            if result.errors:
                row["errors"] = json.dumps(result.errors, ensure_ascii=False)
            rows.append(row)
        return rows

    def to_csv(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = self.rows()
        fieldnames = ["question", "answer", "num_contexts", *self.metrics]
        if any("errors" in row for row in rows):
            fieldnames.append("errors")
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def to_json(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "summary": self.summary(),
            "results": self.rows(),
        }
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return path

    def to_markdown(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = ["# Evaluation Report", "", "## Averages"]
        for name, value in self.summary().items():
            lines.append(f"- **{name}**: {value:.3f}")
        lines += ["", "## Per question", ""]
        lines.append("| Question | " + " | ".join(self.metrics) + " |")
        lines.append("| --- | " + " | ".join("---" for _ in self.metrics) + " |")
        for result in self.results:
            cells = []
            for name in self.metrics:
                score = result.scores.get(name)
                cells.append("" if score is None else f"{score:.3f}")
            lines.append(f"| {result.question} | " + " | ".join(cells) + " |")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def print_summary(self) -> None:
        print("Average scores:")
        for name, value in self.summary().items():
            print(f"  {name}: {value:.3f}")
