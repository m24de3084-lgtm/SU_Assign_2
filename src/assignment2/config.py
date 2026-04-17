from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class PipelineConfig:
    raw: dict[str, Any]
    root: Path

    @classmethod
    def from_file(cls, path: str | Path) -> "PipelineConfig":
        config_path = Path(path).resolve()
        with config_path.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
        return cls(raw=raw, root=config_path.parent.parent.resolve())

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)

    def section(self, key: str) -> dict[str, Any]:
        return self.raw.get(key, {})

    def resolve_path(self, key: str) -> Path:
        path_value = self.section("paths")[key]
        return (self.root / path_value).resolve()

