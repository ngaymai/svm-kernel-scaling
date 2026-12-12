"""Config validation errors and warnings, formatted for people who did not write the runner."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Issue:
    level: Literal["error", "warning"]
    where: str  # location in the config, e.g. "model.steps[1] (sklearn.svm.LinearSVC)"
    message: str
    hint: str = ""

    def __str__(self) -> str:
        tag = "ERROR" if self.level == "error" else "WARNING"
        text = f"[{tag}] {self.where}: {self.message}"
        return f"{text}\n         → {self.hint}" if self.hint else text


class ConfigError(ValueError):
    """The config has at least one error; the message lists every error and warning."""

    def __init__(self, issues: Iterable[Issue]) -> None:
        self.issues = list(issues)
        super().__init__("Invalid config:\n" + "\n".join(str(i) for i in self.issues))


def errors(issues: Iterable[Issue]) -> list[Issue]:
    return [i for i in issues if i.level == "error"]


def warnings_(issues: Iterable[Issue]) -> list[Issue]:
    return [i for i in issues if i.level == "warning"]
