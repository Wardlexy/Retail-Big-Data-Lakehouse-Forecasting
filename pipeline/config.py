from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class PipelineConfig:
    source_dir: Path
    bronze_dir: Path
    silver_dir: Path
    gold_dir: Path
    reports_dir: Path


def load_config() -> PipelineConfig:
    return PipelineConfig(
        source_dir=PROJECT_ROOT / "data" / "source",
        bronze_dir=PROJECT_ROOT / "data" / "bronze",
        silver_dir=PROJECT_ROOT / "data" / "silver",
        gold_dir=PROJECT_ROOT / "data" / "gold",
        reports_dir=PROJECT_ROOT / "reports",
    )

