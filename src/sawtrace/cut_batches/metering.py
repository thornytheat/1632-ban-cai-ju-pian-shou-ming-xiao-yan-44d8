from dataclasses import dataclass, field
from math import isfinite
from statistics import median

from ..settings import (
    METER_STATUS_AMBIGUOUS,
    METER_STATUS_CONVERTED,
    METER_STATUS_ORIGINAL,
    METER_STATUS_UNTRACEABLE,
    METER_TOLERANCE_AMPS,
    ORIGINAL_METER,
)

# 图规模上限只防病态输入；正常换代表远小于此。
MAX_PATHS = 256
MAX_VISITS = 200_000


@dataclass(frozen=True)
class Conversion:
    status: str
    value: float | None
    hops: int
    shift_amps: float
    spread_amps: float | None
    paths: tuple[tuple[str, ...], ...]
    reason: str


@dataclass
class MeterChain:
    original: str
    edges: dict
    readings: dict
    paths: dict = field(default_factory=dict)

    def factor_paths(self, meter):
        """返回换回原表的所有简单路径及各自倍率，按路径长度与字典序稳定排序。"""
        if meter not in self.paths:
            self.paths[meter] = _enumerate(self.edges, meter, self.original)
        return self.paths[meter]


def _enumerate(adjacency, start, target):
    if start == target:
        return [((start,), 1.0)]
    results = []
    stack = [(start, (start,), 1.0)]
    visits = 0
    exhausted = True
    while stack:
        if len(results) >= MAX_PATHS or visits >= MAX_VISITS:
            exhausted = False
            break
        node, path, factor = stack.pop()
        visits += 1
        for neighbour in sorted(adjacency.get(node, {}), reverse=True):
            if neighbour in path:
                continue
            step = factor * adjacency[node][neighbour]
            next_path = path + (neighbour,)
            if neighbour == target:
                results.append((next_path, step))
            else:
                stack.append((neighbour, next_path, step))
    ordered = sorted(results, key=lambda item: (len(item[0]), item[0]))
    if ordered:
        ordered[0] = ordered[0] + (not exhausted,)
    return ordered


def build_chain(edges):
    """由同场双表读数建图。边 (a, va, b, vb) 表示同一读数在两表上分别为 va、vb。

    adjacency[a][b] 为把 a 表读数换成 b 表读数的倍率，即 vb / va。
    """
    buckets = {}
    for meter_a, value_a, meter_b, value_b in edges:
        if meter_a == meter_b:
            continue
        if not (
            isfinite(value_a)
            and isfinite(value_b)
            and value_a > 0
            and value_b > 0
        ):
            continue
        low, high = sorted((meter_a, meter_b))
        multiplier = value_b / value_a if meter_a == low else value_a / value_b
        buckets.setdefault((low, high), []).append(multiplier)
    adjacency = {}
    readings = {}
    for (low, high), multipliers in sorted(buckets.items()):
        ordered = sorted(multipliers)
        ratio = median(ordered)
        readings[low, high] = {
            "ratio": ratio,
            "low": ordered[0],
            "high": ordered[-1],
            "readings": len(ordered),
        }
        adjacency.setdefault(low, {})[high] = ratio
        adjacency.setdefault(high, {})[low] = 1.0 / ratio
    return MeterChain(ORIGINAL_METER, adjacency, readings)


def convert(chain: MeterChain, meter: str, current: float | None) -> Conversion:
    """把某块表的电流直接换回原表尺度；绝不二次换算已换算值。"""
    if current is None:
        # 电流缺测不涉及换算，沿用既有缺测插补流程；无需按表门控。
        return Conversion(METER_STATUS_ORIGINAL, None, 0, 0.0, None, (), "")
    if meter == chain.original:
        return Conversion(
            METER_STATUS_ORIGINAL, current, 0, 0.0, 0.0, ((meter,),), ""
        )
    found = chain.factor_paths(meter)
    if not found:
        return Conversion(
            METER_STATUS_UNTRACEABLE, None, 0, 0.0, None, (), METER_STATUS_UNTRACEABLE
        )
    truncated = bool(found[0][2])
    candidates = [current * factor for _, factor, *_ in found]
    spread = max(candidates) - min(candidates)
    best_path, best_factor = found[0][0], found[0][1]
    value = current * best_factor
    ambiguous = truncated or (len(found) > 1 and spread > METER_TOLERANCE_AMPS)
    status = METER_STATUS_AMBIGUOUS if ambiguous else METER_STATUS_CONVERTED
    return Conversion(
        status,
        value,
        len(best_path) - 1,
        value - current,
        spread,
        tuple(path for path, *_ in found),
        status if ambiguous else "",
    )


def describe(chain: MeterChain, observed=()):
    """按实际观测到的该表电流判定换回状态；没有观测时以 1 A 作示意量。"""
    samples = {}
    for meter, current in observed:
        if current is not None:
            samples.setdefault(meter, []).append(current)
    meters = {}
    known = sorted(
        {meter for pair in chain.readings for meter in pair} | set(samples)
    )
    for meter in known:
        probe = median(samples[meter]) if samples.get(meter) else 1.0
        reading = convert(chain, meter, probe)
        if meter == chain.original:
            meters[meter] = {
                "status": METER_STATUS_ORIGINAL,
                "hops": 0,
                "paths": [[chain.original]],
                "factors": [1.0],
            }
            continue
        found = chain.factor_paths(meter)
        meters[meter] = {
            "status": reading.status,
            "hops": reading.hops if found else None,
            "paths": [list(path) for path, *_ in found],
            "factors": [factor for _, factor, *_ in found],
        }
    return {
        "original": chain.original,
        "tolerance_amps": METER_TOLERANCE_AMPS,
        "meters": meters,
        "pairs": [
            {
                "left": low,
                "right": high,
                "ratio": data["ratio"],
                "low": data["low"],
                "high": data["high"],
                "readings": data["readings"],
            }
            for (low, high), data in sorted(chain.readings.items())
        ],
    }
