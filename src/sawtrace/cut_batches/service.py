from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from ..settings import (
    METER_STATUS_CONVERTED,
    METER_STATUS_ORIGINAL,
)
from .book import (
    MAX_RECORDS,
    arrival_reason,
    comparison,
    observation,
    outcome,
    read_stream,
)
from .contracts import Intake, Observation, Outcome, Rejection
from .metering import build_chain, convert, describe

PACKET_KEYS = {"observations", "outcomes", "comparisons"}


def sample(root: Path) -> dict:
    return {
        "observations": read_stream(root / "sample_data" / "cut_batches_archive.jsonl"),
        "outcomes": read_stream(root / "sample_data" / "mill_replay_outcomes.jsonl"),
        "comparisons": read_stream(root / "sample_data" / "meter_comparisons.jsonl"),
    }


def _packet(packet: dict) -> dict:
    if not isinstance(packet, dict):
        raise ValueError("批次应包含 observations 和 outcomes 两份记录")
    missing = {"observations", "outcomes"} - set(packet)
    extra = set(packet) - PACKET_KEYS
    if missing or extra:
        raise ValueError(
            "批次应包含 observations 和 outcomes 两份记录，可选 comparisons"
        )
    if packet.get("comparisons") is None:
        packet = {**packet, "comparisons": []}
    return packet


def stage(packet: dict, as_of: int) -> Intake:
    packet = _packet(packet)
    if type(as_of) is not int or not 2 <= as_of <= 36_500:
        raise ValueError("批次日超出接受范围")
    for stream in packet.values():
        if not isinstance(stream, list) or len(stream) > MAX_RECORDS:
            raise ValueError(f"每份记录须为列表，最多 {MAX_RECORDS} 条")
    rejection_counts = Counter()

    def reject(code, stream, case_id, detail, count=1):
        rejection_counts[code, stream, case_id, detail] += count

    revisions: dict[str, list[Observation]] = defaultdict(list)
    for row in packet["observations"]:
        try:
            entry = observation(row)
        except ValueError as exc:
            label = row.get("case_id", "—") if isinstance(row, dict) else "—"
            reject("INVALID", "observation", str(label)[:44], str(exc))
            continue
        reason = arrival_reason(entry, as_of)
        if reason:
            reject(reason, "observation", entry.case_id, "这笔记录在本次裁决时不可见")
        else:
            revisions[entry.case_id].append(entry)

    accepted = {}
    paired_edges = []
    for case_id, entries in sorted(revisions.items()):
        latest = max(item.revision for item in entries)
        top = [item for item in entries if item.revision == latest]
        older = len(entries) - len(top)
        if older:
            reject("SUPERSEDED", "observation", case_id, "已有较新修订", older)
        merged, conflict, repeats = _merge_cut(top)
        if conflict:
            reject(
                "REVISION_CONFLICT",
                "observation",
                case_id,
                "同一修订写入不同测量值",
                len(top),
            )
            continue
        if repeats:
            reject("EXACT_REPLAY", "observation", case_id, "相同单据重送", repeats)
        # 同一锯切的另一块表读数只作对照建链，训练仍按一笔计。
        # 选择读数优先用能直接接回原表的那块表，避免无谓的多代换算。
        accepted[case_id] = _primary_reading(merged)
        if len(merged) == 2:
            reject(
                "PAIRED_READING",
                "observation",
                case_id,
                "同一锯切的另一块表读数只作对照",
                1,
            )
            paired_edges.append(
                (
                    merged[0].meter,
                    merged[0].source_current,
                    merged[1].meter,
                    merged[1].source_current,
                )
            )

    history: dict[str, list[Outcome]] = defaultdict(list)
    for row in packet["outcomes"]:
        try:
            result = outcome(row)
        except ValueError as exc:
            label = row.get("case_id", "—") if isinstance(row, dict) else "—"
            reject("INVALID", "outcome", str(label)[:44], str(exc))
            continue
        obs = accepted.get(result.case_id)
        if result.available > as_of:
            reject("LABEL_NOT_VISIBLE", "outcome", result.case_id, "结案在快照日之后")
        elif obs is None or result.available <= obs.day:
            reject(
                "LABEL_NOT_LINKED",
                "outcome",
                result.case_id,
                "对应单据不可用或结案早于/等于发生日",
            )
        else:
            history[result.case_id].append(result)
    # 保存历次已知结果供每个回放折独立回读，纠正结果不会回填旧训练集。
    outcomes = []
    for case_id, entries in sorted(history.items()):
        by_day = defaultdict(list)
        for result in entries:
            by_day[result.available].append(result)
        for available, same_day in sorted(by_day.items()):
            if any(other != same_day[0] for other in same_day[1:]):
                reject(
                    "LABEL_CONFLICT",
                    "outcome",
                    case_id,
                    f"确认日 {available} 收到相互矛盾的结果",
                    len(same_day),
                )
                # invalidation prevents a previously corrected label from resurrecting.
                outcomes.append(Outcome(case_id, available, -1.0, False))
            else:
                outcomes.append(same_day[0])
                if len(same_day) > 1:
                    reject(
                        "EXACT_REPLAY",
                        "outcome",
                        case_id,
                        "重复结案回执",
                        len(same_day) - 1,
                    )
    chain = _meter_chain(packet["comparisons"], paired_edges, as_of, reject)
    entries = tuple(
        sorted(
            (_apply_meter(entry, chain) for entry in accepted.values()),
            key=lambda item: (item.day, item.case_id),
        )
    )
    rejections = tuple(
        Rejection(*key, occurrences=count)
        for key, count in sorted(rejection_counts.items())
    )
    observed = tuple((entry.meter, entry.source_current) for entry in entries)
    return Intake(
        entries,
        tuple(outcomes),
        rejections,
        {k: len(v) for k, v in packet.items()},
        describe(chain, observed),
    )


def _primary_reading(merged):
    """一笔单据只保留一份读数；原表直读优先，其次按表号稳定取值。"""
    for entry in merged:
        if entry.meter == "原表":
            return entry
    return min(merged, key=lambda item: item.meter)


def _merge_cut(top):
    """同一 case 同修订的多行：同表重复只算一笔；双表各一读数合并成一笔并留作对照。"""
    distinct = []
    repeats = 0
    conflict = 0
    for entry in top:
        same_meter = [item for item in distinct if item.meter == entry.meter]
        if not same_meter:
            distinct.append(entry)
        elif entry != same_meter[0]:
            conflict += 1
        else:
            repeats += 1
    if conflict:
        return (), conflict, repeats
    if len(distinct) > 2:
        return (), len(distinct), repeats
    distinct.sort(key=lambda item: item.meter)
    if len(distinct) == 2:
        first, second = distinct
        same_cut = (
            first.group == second.group
            and first.day == second.day
            and first.clock == second.clock
        )
        shared = {
            field: value
            for field, value in first.reported.items()
            if field != "current"
        }
        for field, value in shared.items():
            if second.reported[field] != value:
                same_cut = False
                break
        if not same_cut:
            return (), 2, repeats
    return distinct, 0, repeats


def _meter_chain(explicit_rows, paired_edges, as_of, reject):
    """只用快照日已入账的同场对照记录建链；晚到的对照不改变更早的试算。"""
    edges = list(paired_edges)
    for row in explicit_rows:
        try:
            pair = comparison(row)
        except ValueError as exc:
            label = row.get("case_id", "—") if isinstance(row, dict) else "—"
            reject("INVALID", "comparison", str(label)[:44], str(exc))
            continue
        if pair.arrived > as_of or pair.day > as_of:
            reject(
                "COMPARISON_NOT_VISIBLE",
                "comparison",
                pair.case_id or "—",
                "对照记录在本次裁决时不可见",
            )
            continue
        (left_meter, left_value), (right_meter, right_value) = pair.readings
        edges.append((left_meter, left_value, right_meter, right_value))
    return build_chain(edges)


def _apply_meter(entry: Observation, chain) -> Observation:
    reading = convert(chain, entry.meter, entry.source_current)
    converted = dict(entry.reported)
    if reading.status in (METER_STATUS_ORIGINAL, METER_STATUS_CONVERTED):
        converted["current"] = reading.value
    else:
        # 接不上原表的电流不参与磨损估计，交由人工复核。
        converted["current"] = None
    status = reading.status
    reason = reading.reason
    if status == METER_STATUS_ORIGINAL:
        reason = ""
    return replace(
        entry,
        reported=converted,
        meter_status=status,
        meter_hops=reading.hops,
        meter_offset=reading.shift_amps,
        meter_spread=reading.spread_amps,
        meter_paths=reading.paths,
        meter_reason=reason,
    )


def known_labels(intake: Intake, day: int) -> dict[str, Outcome]:
    visible = {item.case_id: item for item in intake.outcomes if item.available <= day}
    return {case_id: label for case_id, label in visible.items() if label.value >= 0}


def trainable(observations):
    """只有能接回原表、且两条换算路径相差不超过一安培的电流才参与磨损估计。"""
    return tuple(
        item
        for item in observations
        if item.meter_status in (METER_STATUS_ORIGINAL, METER_STATUS_CONVERTED)
    )
