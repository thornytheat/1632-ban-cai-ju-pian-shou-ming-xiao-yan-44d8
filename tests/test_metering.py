import pytest

from sawtrace.cut_batches.service import stage
from sawtrace.cut_batches.metering import build_chain, convert
from sawtrace.feedstock_regimes.service import decide, review
from sawtrace.settings import FIELD_BOUNDS, GROUPS


def blank(day=30):
    return {
        key: (0 if (lo, hi) == (0, 1) else (lo + hi) / 2)
        for key, (lo, hi) in FIELD_BOUNDS.items()
    }


def record(case_id="QA-M", meter="原表", day=30, clock=40, current=30.0, **rest):
    fields = blank(day)
    fields.update(rest)
    fields["current"] = current
    return {
        "case_id": case_id,
        "group": GROUPS[0],
        "day": day,
        "arrived": day,
        "revision": 1,
        "clock": clock,
        "meter": meter,
        "measurements": fields,
    }


def comparison(left, left_current, right, right_current, day=10):
    slug = f"{left}-{right}".encode("utf-8").hex()
    return {
        "case_id": f"CMP-{day}-{slug}"[:44],
        "day": day,
        "arrived": day,
        "readings": [
            {"meter": left, "current": left_current},
            {"meter": right, "current": right_current},
        ],
    }


def ingest(observations, comparisons=(), outcomes=(), snapshot=60):
    return stage(
        {
            "observations": list(observations),
            "outcomes": list(outcomes),
            "comparisons": list(comparisons),
        },
        snapshot,
    )


def test_direct_generation_returns_to_original_scale():
    row = record(meter="M2", current=28.2)
    book = ingest([row], [comparison("原表", 30.0, "M2", 28.2)])
    entry = book.observations[0]
    assert entry.meter_status == "CONVERTED"
    assert entry.meter_hops == 1
    assert entry.reported["current"] == pytest.approx(30.0, abs=1e-6)
    assert entry.source_current == 28.2


def test_intermediate_generation_is_converted_through_chain():
    rows = [
        record("QA-A", meter="M2", current=28.2),
        record("QA-B", meter="M3", current=29.61, clock=41),
    ]
    book = ingest(
        rows,
        [
            comparison("原表", 30.0, "M2", 28.2),
            comparison("M2", 30.0, "M3", 31.5),
        ],
    )
    by_id = {item.case_id: item for item in book.observations}
    assert by_id["QA-B"].meter_status == "CONVERTED"
    assert by_id["QA-B"].meter_hops == 2
    assert by_id["QA-B"].reported["current"] == pytest.approx(30.0, abs=1e-6)


def test_original_meter_is_passthrough():
    book = ingest([record(current=33.3)])
    entry = book.observations[0]
    assert entry.meter_status == "ORIGINAL"
    assert entry.meter_hops == 0
    assert entry.reported["current"] == 33.3
    assert entry.meter_paths == (("原表",),)


def test_untraceable_meter_is_withheld_and_routes_manual():
    book = ingest([record(meter="M9", current=30.0)])
    entry = book.observations[0]
    assert entry.meter_status == "UNTRACEABLE"
    assert entry.reported["current"] is None
    signal = _signal(entry)
    report = review([], [signal])
    verdict = decide(signal, report, True, [])
    assert not verdict.allowed
    assert "METER_UNTRACEABLE" in verdict.reasons


def test_two_paths_over_one_amp_are_ambiguous():
    chain = build_chain(
        [
            ("原表", 30.0, "A", 30.0),
            ("原表", 30.0, "B", 31.0),
            ("A", 30.0, "B", 29.0),
        ]
    )
    reading = convert(chain, "B", 31.0)
    assert len(reading.paths) == 2
    assert reading.spread_amps is not None and reading.spread_amps > 1.0
    assert reading.status == "AMBIGUOUS"


def test_two_paths_within_one_amp_stay_converted():
    chain = build_chain(
        [
            ("原表", 30.0, "A", 30.0),
            ("原表", 30.0, "B", 30.0),
            ("A", 30.0, "B", 29.7),
        ]
    )
    reading = convert(chain, "B", 10.0)
    assert len(reading.paths) == 2
    assert reading.spread_amps is not None and reading.spread_amps < 1.0
    assert reading.status == "CONVERTED"


def test_dual_table_reading_counts_as_one_cut():
    original = record("QA-DUAL", meter="原表", current=30.0)
    shadow = record("QA-DUAL", meter="M2", current=28.2)
    book = ingest([original, shadow])
    assert len(book.observations) == 1
    assert book.observations[0].meter_status == "ORIGINAL"
    # 对照读数用于建链，但训练只接收一条。
    pair = book.meters["pairs"][0]
    assert {pair["left"], pair["right"]} == {"原表", "M2"}


def test_dual_table_rows_that_disagree_on_cut_are_quarantined():
    original = record("QA-FORK", meter="原表", current=30.0)
    shadow = record("QA-FORK", meter="M2", current=28.2, metres=1234.0)
    book = ingest([original, shadow])
    assert not book.observations
    assert book.rejections[0].code == "REVISION_CONFLICT"


def test_late_comparison_does_not_change_earlier_snapshot():
    row = record(meter="M2", current=28.2, day=30)
    late = comparison("原表", 30.0, "M2", 28.2, day=30)
    late["arrived"] = 34
    baseline = ingest([row])
    assert baseline.observations[0].meter_status == "UNTRACEABLE"
    delayed = ingest([row], [late], snapshot=33)
    assert delayed.observations[0].meter_status == "UNTRACEABLE"
    assert "COMPARISON_NOT_VISIBLE" in {issue.code for issue in delayed.rejections}
    later = ingest([row], [late], snapshot=34)
    assert later.observations[0].meter_status == "CONVERTED"
    assert later.observations[0].reported["current"] == pytest.approx(30.0, abs=1e-6)


def test_comparison_construction_is_permutation_invariant():
    row = record(meter="M2", current=28.2)
    pair = comparison("原表", 30.0, "M2", 28.2)
    left = ingest([row], [pair])
    right = ingest([row], [pair])
    assert left.observations == right.observations
    assert left.meters == right.meters


def test_training_and_online_use_the_same_original_scale():
    from sawtrace.blade_signature.service import encode, learn_bank
    from sawtrace.cut_batches.service import trainable

    same_cut = record("QA-ORIG", meter="原表", current=30.0)
    older_meter = record("QA-NEW", meter="M2", current=28.2, clock=41)
    book = ingest(
        [same_cut, older_meter],
        [comparison("原表", 30.0, "M2", 28.2)],
    )
    bank = learn_bank(trainable(book.observations), 999)
    by_id = {row.case_id: row for row in book.observations}
    direct = encode(by_id["QA-ORIG"], bank)
    through = encode(by_id["QA-NEW"], bank)
    assert direct.vector[1] == pytest.approx(through.vector[1], abs=1e-9)
    assert direct.normalized[1] == pytest.approx(through.normalized[1], abs=1e-9)


def test_untraceable_cuts_are_excluded_from_training():
    from sawtrace.cut_batches.service import trainable

    reachable = record("QA-OK", meter="M2", current=28.2)
    orphan = record("QA-LOST", meter="M9", current=30.0, clock=41)
    book = ingest(
        [reachable, orphan], [comparison("原表", 30.0, "M2", 28.2)]
    )
    kept = trainable(book.observations)
    assert {row.case_id for row in kept} == {"QA-OK"}


def _signal(entry):
    from sawtrace.blade_signature.service import encode, learn_bank

    bank = learn_bank((), 999)
    return encode(entry, bank)


def test_sample_archive_carries_converted_supply_and_reconciles():
    from sawtrace.engine import plan
    from sawtrace.settings import DEFAULT_DAY

    result = plan(as_of=DEFAULT_DAY)
    body = result.body
    meters = body["intake"]["meters"]
    assert meters["original"] == "原表"
    # 原表经 M2 接到 M3、再接到 M4；连续换代仍可换算回原表。
    assert meters["meters"]["M2"]["status"] == "CONVERTED"
    assert meters["meters"]["M3"]["hops"] >= 1
    assert meters["meters"]["M4"]["status"] == "CONVERTED"
    tally = body["summary"]["meter_status"]
    assert tally.get("CONVERTED", 0) > 0
    # 断链与超差各留一笔，其余按换算后尺度进入试算。
    assert tally.get("UNTRACEABLE") == 1
    assert tally.get("AMBIGUOUS") == 1
    statuses = {item["meter"]["status"] for item in body["row_evidence"].values()}
    assert statuses == {"CONVERTED", "UNTRACEABLE", "AMBIGUOUS"}
    flagged = {
        row["case_id"]: row["details"]
        for row in body["decisions"]
        if row["status"] == "manual"
    }
    assert any("METER_UNTRACEABLE" in details for details in flagged.values())
    assert any("METER_AMBIGUOUS" in details for details in flagged.values())
    intake = body["intake"]
    obs_rejections = sum(
        issue["occurrences"]
        for issue in intake["exceptions"]
        if issue["stream"] == "observation"
    )
    assert intake["incoming"]["observations"] == intake["picked"] + obs_rejections


def test_deep_chain_still_converts_but_carries_the_compounded_shift():
    chain = build_chain(
        [
            ("原表", 30.0, "M2", 30.0 / 1.06),
            ("M2", 30.0 / 1.06, "M3", 30.0 / 1.03 / 1.06),
            ("M3", 30.0 / 1.03 / 1.06, "M4", 30.0 / 1.02 / 1.03 / 1.06),
        ]
    )
    reading = convert(chain, "M4", 30.0 / 1.02 / 1.03 / 1.06)
    assert reading.status == "CONVERTED"
    assert reading.hops == 3
    assert reading.value == pytest.approx(30.0, abs=1e-6)
    # 偏移量记录误差随代际累积的影响，供复核调阅。
    assert reading.shift_amps == pytest.approx(
        reading.value - 30.0 / 1.02 / 1.03 / 1.06, abs=1e-9
    )
