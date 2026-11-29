from dataclasses import dataclass, field

from ..settings import METER_STATUS_ORIGINAL, ORIGINAL_METER


@dataclass(frozen=True)
class Observation:
    case_id: str
    group: str
    day: int
    arrived: int
    revision: int
    clock: int
    reported: dict[str, float | None]
    meter: str = ORIGINAL_METER
    source_current: float | None = None
    meter_status: str = METER_STATUS_ORIGINAL
    meter_hops: int = 0
    meter_offset: float = 0.0
    meter_spread: float | None = 0.0
    meter_paths: tuple[tuple[str, ...], ...] = ()
    meter_reason: str = ""


@dataclass(frozen=True)
class Comparison:
    case_id: str
    day: int
    arrived: int
    readings: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class Outcome:
    case_id: str
    available: int
    value: float
    occurred: bool


@dataclass(frozen=True)
class Rejection:
    code: str
    stream: str
    case_id: str
    detail: str
    occurrences: int = 1


@dataclass(frozen=True)
class Intake:
    observations: tuple[Observation, ...]
    outcomes: tuple[Outcome, ...]
    rejections: tuple[Rejection, ...]
    source_counts: dict[str, int]
    meters: dict = field(default_factory=dict)
