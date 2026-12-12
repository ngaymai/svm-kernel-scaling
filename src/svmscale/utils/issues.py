"""Lỗi và cảnh báo khi kiểm tra config, trình bày dễ đọc cho người không viết runner."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Issue:
    level: Literal["error", "warning"]
    where: str  # vị trí trong config, ví dụ "model.steps[1] (sklearn.svm.LinearSVC)"
    message: str
    hint: str = ""

    def __str__(self) -> str:
        tag = "LỖI" if self.level == "error" else "CẢNH BÁO"
        text = f"[{tag}] {self.where}: {self.message}"
        return f"{text}\n         → {self.hint}" if self.hint else text


class ConfigError(ValueError):
    """Config có ít nhất một lỗi; thông điệp liệt kê mọi lỗi và cảnh báo."""

    def __init__(self, issues: Iterable[Issue]) -> None:
        self.issues = list(issues)
        super().__init__("Config không hợp lệ:\n" + "\n".join(str(i) for i in self.issues))


def errors(issues: Iterable[Issue]) -> list[Issue]:
    return [i for i in issues if i.level == "error"]


def warnings_(issues: Iterable[Issue]) -> list[Issue]:
    return [i for i in issues if i.level == "warning"]
