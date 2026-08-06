from pydantic import BaseModel


class PrimaryTestResponse(BaseModel):
    n_ad: int
    n_psa: int
    p_ad: float
    p_psa: float
    diff: float
    ci_low: float
    ci_high: float
    z_stat: float
    p_value: float
    cohens_h: float


class SegmentResponse(BaseModel):
    dimension: str
    segment: str
    n_ad: int
    n_psa: int
    p_ad: float
    p_psa: float
    diff: float
    p_value: float
    naive_significant: bool
    bonferroni_significant: bool
    fdr_bh_significant: bool


class SegmentsResponse(BaseModel):
    segments: list[SegmentResponse]
    correction_summary: dict


class RecommendationResponse(BaseModel):
    top_segments: list[dict]
    rationale: str


class HealthResponse(BaseModel):
    status: str
    results_loaded: bool
