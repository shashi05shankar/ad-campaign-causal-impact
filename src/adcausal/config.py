from pathlib import Path

import yaml
from pydantic import BaseModel

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "base.yaml"
DEFAULT_DATA_PATH = REPO_ROOT / "data" / "raw" / "marketing_AB.csv"
DEFAULT_RESULTS_PATH = REPO_ROOT / "results" / "results.json"


class BusinessConfig(BaseModel):
    aov_values: list[float]
    aov_reference: float


class DaypartConfig(BaseModel):
    night: tuple[int, int]
    morning: tuple[int, int]
    afternoon: tuple[int, int]
    evening: tuple[int, int]


class SegmentConfig(BaseModel):
    total_ads_buckets: int
    daypart_bins: DaypartConfig


class Config(BaseModel):
    alpha: float = 0.05
    power_target: float = 0.80
    correction_method: str = "fdr_bh"
    business: BusinessConfig
    segments: SegmentConfig


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> Config:
    with open(path) as f:
        raw = yaml.safe_load(f)
    return Config.model_validate(raw)
