"""EXP-20261118-009-R2 v2: the ensemble selector must be honest before it is believed.

Synthetic episode records only -- no simulation, no held-out seed -- because what is under
test is the arithmetic and the refusal behaviour the contract pre-registers:

  1. the three candidate scores are the closed forms of section 4, and an illegal or
     non-landing episode scores 0 while staying in the denominator;
  2. ties stay ties, safety excludes before score ranks, and the stream class that decides
     paired vs independent sampling is derived from release state, not from arm names;
  3. the near-zero / clear-degradation / accuracy / recall thresholds behave exactly as
     written, including their boundary values;
  4. the true null merges then relabels, so an archived gap between two zero-policy arms
     cannot be baked into it;
  5. truth labels come from frozen Hit@15 / mean error / SAFETY only;
  6. layers A/B never substitute for a layer-C gate, and the section 9 branches fire in order;
  7. held-out seeds, half records, non-finite or non-boolean fields and a moved target are
     refused rather than quietly aggregated.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/mujoco_rl"))

import offline_evaluator_refit as tool  # noqa: E402

EPISODES = 40
RELEASE_A = (0.10, 0.20, 1.00)
RELEASE_B = (0.11, 0.21, 1.01)


def _ep(error, *, legal=True, contact=True, net=False, release=RELEASE_A,
        target=(2.47, 0.0)) -> dict:
    landed = error is not None
    return {
        "contact": contact,
        "legal_serve": legal,
        "net_contact": net,
        "landed": landed,
        "failure_reason": None if (landed and legal) else "illegal",
        "landing_error": float(error) if landed else None,
        "landing_xy": [target[0] + float(error), target[1]] if landed else [None, None],
        "target_xy": [float(target[0]), float(target[1])],
        "release_position": list(release),
        "release_velocity": [0.3, 0.0, -0.4],
        "release_time": 1.234,
    }


def _ramp(*, offset=0.0, step=0.004, base=0.06) -> list:
    return [base + step * i + offset for i in range(EPISODES)]


def _mk(arm, seed, errors, *, release=RELEASE_A, layer="C", integrity=False, **kw) -> tool.Bucket:
    return tool.build_bucket(
        arm=arm, seed=seed, run="unit_test", layer=layer, integrity_only=integrity,
        records=[_ep(e, release=release, **kw) for e in errors], expect_n=None,
    )


def _panel_two_class(arm_b_offset=0.02, **kw):
    """Two seeds; ``good``/``better`` share one stream, ``other`` is the independent stream."""
    tables = {}
    for seed in (64101, 64102):
        tables[("good", seed)] = _mk("good", seed, _ramp(), **kw)
        tables[("better", seed)] = _mk("better", seed, _ramp(offset=-arm_b_offset), **kw)
        tables[("other", seed)] = _mk("other", seed, _ramp(offset=0.05), release=RELEASE_B, **kw)
    return tables


# --------------------------------------------------------------------- section 4 scores


def test_candidate_scores_are_the_preregistered_closed_forms():
    at_center = tool.episode_scores(0.15, True)
    assert at_center["C1_soft_hit_w005"] == pytest.approx(0.5)
    assert at_center["C2_soft_hit_w010"] == pytest.approx(0.5)
    assert at_center["C3_winsor_err"] == pytest.approx(1.0 - 0.15 / 0.50)

    wide = tool.episode_scores(0.35, True)
    assert wide["C1_soft_hit_w005"] == pytest.approx(1.0 / (1.0 + math.exp(4.0)))
    assert wide["C2_soft_hit_w010"] == pytest.approx(1.0 / (1.0 + math.exp(2.0)))
    # C3 is winsorised at the cap: beyond 0.50 m the score floor is exactly 0 and stays 0.
    assert wide["C3_winsor_err"] == pytest.approx(1.0 - 0.35 / 0.50)
    assert tool.episode_scores(0.75, True)["C3_winsor_err"] == pytest.approx(0.0)
    assert tool.episode_scores(9.0, True)["C3_winsor_err"] == pytest.approx(0.0)


def test_illegal_and_non_landing_episodes_score_zero_but_stay_in_the_denominator():
    errors = _ramp()
    errors[3] = None                       # no landing
    records = [_ep(e) for e in errors]
    records[7] = _ep(errors[7], legal=False)  # landed, illegal serve
    bucket = tool.build_bucket("arm", 64101, "unit_test", "C", False, records, expect_n=None)

    assert bucket.n == EPISODES
    for sid in tool.SCORE_IDS:
        assert bucket.scores[sid][3] == 0.0
        assert bucket.scores[sid][7] == 0.0
        assert float(np.mean(bucket.scores[sid])) == pytest.approx(
            sum(tool.episode_scores(e, True)[sid] for i, e in enumerate(errors)
                if i not in (3, 7)) / EPISODES
        )
    summary = bucket.summary()
    assert summary["episodes"] == EPISODES
    assert summary["landing_coverage"] == pytest.approx((EPISODES - 1) / EPISODES)
    assert summary["hit_15cm_rate"] == pytest.approx(
        sum(1 for i, e in enumerate(errors) if e is not None and i != 7 and e <= 0.15) / EPISODES
    )


def test_build_bucket_refuses_dirty_records():
    with pytest.raises(tool.ProtocolError, match="half-record"):
        # landed=True with no landing_error: the episode cannot be scored either way
        bad = _ep(0.1)
        bad["landing_error"] = None
        tool.build_bucket("a", 64101, "u", "C", False, [bad], expect_n=None)
    with pytest.raises(tool.ProtocolError, match="half-record"):
        # not landed but carrying an error
        bad = _ep(None)
        bad["landing_error"] = 0.1
        tool.build_bucket("a", 64101, "u", "C", False, [bad], expect_n=None)
    with pytest.raises(tool.ProtocolError, match="non-finite"):
        tool.build_bucket("a", 64101, "u", "C", False, [_ep(float("nan"))], expect_n=None)
    with pytest.raises(tool.ProtocolError, match="not boolean"):
        bad = _ep(0.1)
        bad["landed"] = "true"
        tool.build_bucket("a", 64101, "u", "C", False, [bad], expect_n=None)
    with pytest.raises(tool.ProtocolError, match="missing required field"):
        bad = _ep(0.1)
        del bad["net_contact"]
        tool.build_bucket("a", 64101, "u", "C", False, [bad], expect_n=None)
    with pytest.raises(tool.ProtocolError, match="empty bucket"):
        tool.build_bucket("a", 64101, "u", "C", False, [], expect_n=None)


def test_bucket_length_and_target_are_checked_heldout_seeds_are_refused():
    with pytest.raises(tool.ProtocolError, match="bucket length"):
        tool.build_bucket("a", 64101, "u", "C", False, [_ep(0.1)], expect_n=100)
    # float32 archives deliver 2.4700000286...; that is still the frozen centre.
    tool.build_bucket("a", 64101, "u", "C", False,
                      [_ep(0.1, target=(2.4700000286102295, 0.0))], expect_n=None)
    with pytest.raises(tool.ProtocolError, match="frozen center target"):
        tool.build_bucket("a", 64101, "u", "C", False, [_ep(0.1, target=(2.50, 0.0))],
                          expect_n=None)
    for seed in tool.HELD_OUT_SEEDS:
        with pytest.raises(tool.ProtocolError, match="held-out seed"):
            _mk("a", seed, [0.1])


# --------------------------------------------------------------------- ranking, safety, k


def test_bit_identical_arms_stay_tied_with_no_tie_break():
    ranks = tool.rank_with_ties(["near_b", "zero_a", "zero_c"],
                               {"near_b": 0.4, "zero_a": 0.5, "zero_c": 0.5})
    assert ranks["rank"]["zero_a"] == ranks["rank"]["zero_c"] == 1
    assert ranks["rank"]["near_b"] == 2
    assert ranks["ranking_groups"] == [["zero_a", "zero_c"], ["near_b"]]
    assert ranks["best_group"] == ["zero_a", "zero_c"]
    # a tied best group has more than one member: name order is display only, not a winner
    assert len(ranks["best_group"]) == 2


def test_safety_gate_excludes_before_score_ranks():
    values = np.array([0.90, 0.10, 0.30, 0.40, 0.50])
    safe = [True, False, True, True, True]
    # member 1 leads nothing: it is unsafe, so the second/third/fourth best safe members are picked
    assert tool._top_k_safe(values, safe, 0.0) == [0, 3, 4]
    assert 1 not in tool._top_k_safe(values, safe, 0.0)
    assert tool._top_k_members(values, 0.0) == [0, 3, 4]
    # one safe member only -> that member, and nothing else
    assert tool._top_k_safe(values, [True, False, False, False, False], 0.0) == [0]
    assert tool._top_k_safe(values, [False] * 5, 0.0) == []


def test_top_k_expands_ties_and_kendall_counts_pair_order():
    values = np.array([0.50, 0.50, 0.10, 0.10, 0.05])
    # the k=3 boundary sits on a tie, so the tie is expanded instead of broken
    assert tool._top_k_members(values, 0.0) == [0, 1, 2, 3]
    assert tool._top_k_members(np.array([0.50, 0.45, 0.40, 0.10]), 0.0) == [0, 1, 2]
    assert tool.kendall_tau(["a", "b", "c"], ["a", "b", "c"]) == 1.0
    assert tool.kendall_tau(["a", "b", "c"], ["c", "b", "a"]) == -1.0
    assert tool.kendall_tau(["a", "b", "c"], ["b", "a", "c"]) == pytest.approx(1.0 - 2.0 / 3.0)
    with pytest.raises(tool.ProtocolError, match="kendall universe mismatch"):
        tool.kendall_tau(["a", "b"], ["a", "c"])


# --------------------------------------------------------------------- stream classes


def test_stream_classes_are_derived_from_release_state_not_names():
    tables = _panel_two_class()
    classes = tool.stream_classes(tables, ["good", "better", "other"], [64101, 64102])
    assert classes["n_classes"] == 2
    assert classes["same_stream"]["good|better"] is True
    assert classes["same_stream"]["good|other"] is False
    assert classes["same_stream"]["better|other"] is False
    assert classes["per_seed"]["64101"]["good"] == classes["per_seed"]["64102"]["good"]


def test_stream_classes_require_a_seed_consistent_partition():
    tables = _panel_two_class()
    # seed 64102 makes the third member join the first class: the partition is no longer stable
    tables[("other", 64102)] = _mk("other", 64102, _ramp(offset=0.05))
    with pytest.raises(tool.ProtocolError, match="not seed-consistent"):
        tool.stream_classes(tables, ["good", "better", "other"], [64101, 64102])


def test_one_episode_difference_decides_paired_vs_independent_sampling():
    tables = _panel_two_class(arm_b_offset=0.02)
    classes = tool.stream_classes(tables, ["good", "better", "other"], [64101, 64102])
    report = tool.panel_screening(
        tables, ["good", "better", "other"], [64101, 64102], classes["canonical"],
        n=EPISODES, trials=20, rng=np.random.default_rng(1),
        pooled={a: tool.pool([tables[(a, s)] for s in (64101, 64102)], a, "C")
                for a in ("good", "better", "other")},
        safe_full={a: True for a in ("good", "better", "other")},
        truths={f"{a}|{b}": tool.pair_truth(
            tool.pool([tables[(a, s)] for s in (64101, 64102)], a, "C"),
            tool.pool([tables[(b, s)] for s in (64101, 64102)], b, "C"), True, True)
            for i, a in enumerate(["good", "better", "other"])
            for b in ["good", "better", "other"][i + 1:]},
    )
    cell = report["statistics"]["C3_winsor_err"]["per_pair"]
    same = cell["good|better"]
    cross = cell["good|other"]
    assert same["estimator"] == "paired"
    assert cross["estimator"] == "welch_independent"
    # a constant per-episode offset is measurable with zero sampling error only when paired
    assert same["resampled_half_width_mean"] == pytest.approx(0.0, abs=1e-12)
    assert cross["resampled_half_width_mean"] > 1e-3
    # 0.02 m of error is 0.04 of C3, because C3 divides by the 0.50 m winsor cap
    assert same["abs_delta_full_n"] == pytest.approx(0.04)
    assert same["abs_delta_full_n_paired"] == pytest.approx(same["abs_delta_full_n"])
    # and the incumbent (independent Hit@15 + Welch) never uses the paired estimator
    inc = report["statistics"]["incumbent_hit15"]["per_pair"]
    assert inc["good|better"]["estimator"] == "welch_independent"


def test_dead_band_suppresses_a_difference_below_the_near_zero_gap():
    # 0.004 m of error = 0.008 of C3, i.e. inside the pre-registered |dS| <= 0.01 dead band
    tables = _panel_two_class(arm_b_offset=0.004)
    classes = tool.stream_classes(tables, ["good", "better", "other"], [64101, 64102])
    arms = ["good", "better", "other"]
    pooled = {a: tool.pool([tables[(a, s)] for s in (64101, 64102)], a, "C") for a in arms}
    truths = {f"{a}|{b}": tool.pair_truth(pooled[a], pooled[b], True, True)
              for i, a in enumerate(arms) for b in arms[i + 1:]}
    report = tool.panel_screening(tables, arms, [64101, 64102], classes["canonical"],
                                  n=EPISODES, trials=20, rng=np.random.default_rng(2),
                                  pooled=pooled, safe_full={a: True for a in arms}, truths=truths)
    small = report["statistics"]["C3_winsor_err"]["per_pair"]["good|better"]
    assert small["abs_delta_full_n"] < tool.NEAR_ZERO_GAP
    assert small["select_i_rate"] == 0.0 and small["select_j_rate"] == 0.0
    assert small["no_decision_rate"] == 1.0

    big = _panel_two_class(arm_b_offset=0.05)
    classes_big = tool.stream_classes(big, arms, [64101, 64102])
    pooled_big = {a: tool.pool([big[(a, s)] for s in (64101, 64102)], a, "C") for a in arms}
    truths_big = {f"{a}|{b}": tool.pair_truth(pooled_big[a], pooled_big[b], True, True)
                  for i, a in enumerate(arms) for b in arms[i + 1:]}
    wide = tool.panel_screening(big, arms, [64101, 64102], classes_big["canonical"],
                                n=EPISODES, trials=20, rng=np.random.default_rng(3),
                                pooled=pooled_big, safe_full={a: True for a in arms},
                                truths=truths_big)
    cell = wide["statistics"]["C3_winsor_err"]["per_pair"]["good|better"]
    assert cell["abs_delta_full_n"] == pytest.approx(0.10)
    assert cell["select_j_rate"] == 1.0          # "better" has the higher score
    assert cell["no_decision_rate"] == 0.0


# --------------------------------------------------------------------- truth labels


def _hits_bucket(arm, hit_rate, seed, *, release=RELEASE_A, **kw):
    """Construct a bucket whose Hit@15 rate is exactly ``hit_rate`` out of EPISODES."""
    n_hit = int(round(hit_rate * EPISODES))
    errors = [0.10] * n_hit + [0.30 + 0.001 * i for i in range(EPISODES - n_hit)]
    return _mk(arm, seed, errors, release=release, **kw)


def _fixed_hits(arm, seed, n_hit, tail_start, *, release=RELEASE_A):
    """Same Hit@15 count as ``_hits_bucket`` but with a controllable mean-error tail."""
    errors = [0.10] * n_hit + [tail_start + 0.001 * i for i in range(EPISODES - n_hit)]
    return _mk(arm, seed, errors, release=release)


def test_truth_labels_use_frozen_hit15_then_mean_error_never_scores():
    # +5.0 pp is exactly MEIG_HIT15, so it is a real degradation, not a tie
    a = _hits_bucket("a", 0.55, 64101)
    b = _hits_bucket("b", 0.50, 64101)
    truth = tool.pair_truth(a, b, True, True)
    assert truth["metric_kind"] == "BETTER" and truth["via"] == "hit15"
    assert truth["better"] == "a" and truth["loser"] == "b"
    assert truth["delta_hit_pp"] == pytest.approx(5.0)
    assert truth["clear_degradation"] is True

    # 4 pp is below MEIG; only a >= 0.020 m mean-error gap can still call BETTER.
    # Both arms hold exactly 20 hits, so Hit@15 is provably silent for this pair; shifting
    # the 20-miss tail by 0.050 m moves mean error by 0.025 m.
    c = _fixed_hits("c", 64101, 20, 0.300)
    d = _fixed_hits("d", 64101, 20, 0.350)
    truth2 = tool.pair_truth(c, d, True, True)
    assert truth2["delta_hit_pp"] == pytest.approx(0.0)
    assert truth2["metric_kind"] == "BETTER" and truth2["via"] == "mean_error"
    assert truth2["better"] == "c"
    assert truth2["delta_mean_error_m"] == pytest.approx(0.025)
    assert truth2["clear_degradation"] is False   # Hit@15 did not move: gate 12 does not own it

    e = _fixed_hits("e", 64101, 20, 0.320)
    equiv = tool.pair_truth(c, e, True, True)
    assert equiv["kind"] == "EQUIVALENT" and equiv["better"] is None
    assert equiv["delta_mean_error_m"] == pytest.approx(0.010)


def test_truth_labels_are_unsafe_before_they_are_better():
    safe = _hits_bucket("safe", 0.40, 64101)
    # every episode touches the net: the imported SAFETY net limit is breached, yet Hit@15 is higher
    unsafe = _hits_bucket("unsafe", 0.60, 64101, net=True)
    assert tool.safety_check(unsafe.summary())["safe"] is False
    assert tool.safety_check(safe.summary())["safe"] is True
    truth = tool.pair_truth(safe, unsafe,
                            tool.safety_check(safe.summary())["safe"],
                            tool.safety_check(unsafe.summary())["safe"])
    assert truth["kind"] == "UNSAFE"
    assert truth["metric_kind"] == "BETTER"        # the metric still says which arm wins
    assert truth["unsafe_members"] == ["unsafe"]
    assert truth["better"] == "unsafe" and truth["loser"] == "safe"


def test_pair_truth_does_not_read_a_candidate_score():
    a = _mk("a", 64101, _ramp())
    b = _mk("b", 64101, _ramp(offset=0.02))
    before = tool.pair_truth(a, b, True, True)
    for sid in tool.SCORE_IDS:
        a.scores[sid] = np.zeros(a.n)
        b.scores[sid] = np.ones(b.n)
    after = tool.pair_truth(a, b, True, True)
    assert {k: v for k, v in before.items() if k != "truth_source"} == \
           {k: v for k, v in after.items() if k != "truth_source"}


def test_same_policy_is_a_name_family_and_independent_of_streams():
    assert tool.same_policy("zero_a", "zero_b") is True
    assert tool.same_policy("zero_a", "zero_c") is True
    assert tool.same_policy("zero", "selector") is False
    assert tool.same_policy("near_a", "near_b") is False
    truth = tool.pair_truth(_mk("zero_a", 64101, _ramp()), _mk("zero_b", 64101, _ramp(offset=0.1)),
                            True, True)
    assert truth["same_policy"] is True


# --------------------------------------------------------------------- true null


def test_permutation_null_merges_then_relabels_so_an_archived_gap_cannot_enter():
    rng = np.random.default_rng(7)
    pool_a = _mk("zero_a", 64101, [0.9] * EPISODES)
    pool_b = _mk("zero_b", 64101, [0.1] * EPISODES)
    cell = tool.permutation_false_positive(pool_a, pool_b, "C3_winsor_err", 10, 200, rng)
    assert cell["pooled_zero_population"] == 2 * EPISODES
    assert cell["n_per_arm"] == 10 and cell["trials"] == 200
    # arms differ by 0.8 in the archive, yet the constructed null is centred on zero
    assert abs(cell["null_mean_diff"]) < 0.10
    assert cell["mean_welch_half_width"] > 0.0
    assert cell["wilson_95_upper_bound"] >= cell["false_positive_rate"]
    assert cell["false_positive_rate"] < 0.25

    identical = tool.permutation_false_positive(pool_a, pool_a, "C3_winsor_err", 20, 100,
                                                np.random.default_rng(8))
    assert identical["rejects"] == 0
    with pytest.raises(tool.ProtocolError, match="exceeds pooled zero population"):
        tool.permutation_false_positive(pool_a, pool_b, "C3_winsor_err", 41, 10,
                                        np.random.default_rng(9))


def test_permutation_groups_are_disjoint_and_equal_sized():
    values = np.arange(20, dtype=float)
    rng = np.random.default_rng(11)
    seen = []
    for _ in range(50):
        perm = rng.permutation(values.size)
        left, right = perm[:10], perm[10:20]
        assert len(set(left.tolist()) & set(right.tolist())) == 0
        seen.append((values[left].mean(), values[right].mean()))
    assert abs(np.mean([l - r for l, r in seen])) < 0.5


def test_wilson_upper_bound_matches_the_closed_form():
    z = tool.Z95
    assert tool.wilson_upper_bound(0, 2000) == pytest.approx((z * z / 2000) / (1 + z * z / 2000))
    k, n = 3, 200
    phat = k / n
    denom = 1 + z * z / n
    center = phat + z * z / (2 * n)
    margin = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n))
    assert tool.wilson_upper_bound(k, n) == pytest.approx((center + margin) / denom)
    assert tool.wilson_upper_bound(n, n) == pytest.approx(1.0)
    with pytest.raises(tool.ProtocolError, match="trials > 0"):
        tool.wilson_upper_bound(0, 0)


# --------------------------------------------------------------------- gates 11-15 cells


def _fake_pair(abs_delta, *, estimator="paired", no_decision=1.0, truth_kind="EQUIVALENT",
               same_policy=False, better=None, loser=None, clear=False, unsafe=(),
               select_better=None, select_worse=None, p95=None, sign_correct=None,
               via="hit15"):
    return {
        "estimator": estimator,
        "abs_delta_full_n": abs_delta,
        "abs_delta_full_n_paired": abs_delta,
        "abs_delta_full_n_unpaired": abs_delta,
        "resampled_abs_p95": abs_delta if p95 is None else p95,
        "resampled_half_width_mean": 0.05,
        "no_decision_rate": no_decision,
        "select_i_rate": 0.0, "select_j_rate": 0.0,
        "select_better_rate": select_better, "select_worse_rate": select_worse,
        "sign_correct": sign_correct,
        "truth": {
            "kind": "UNSAFE" if unsafe else truth_kind, "metric_kind": truth_kind,
            "better": better, "loser": loser, "via": via, "unsafe_members": list(unsafe),
            "same_policy": same_policy, "clear_degradation": clear,
        },
    }


def _fake_report(pairs, *, members, accuracy=0.97, recall=0.95, gt=None, trials=200,
                 n_per_seed=30, true_null=None, incumbent=None):
    def stat(label, acc, rec):
        return {
            "statistic": label, "n_per_seed": n_per_seed, "n_per_member": n_per_seed * len(members),
            "trials": trials, "pairs_total": len(pairs), "pairs_scored": len(pairs),
            "pairs_with_unsafe_member": 0,
            "screening_accuracy_mean": acc,
            "screening_accuracy_mean_if_no_decision_counts_as_consistent": acc,
            "screening_accuracy_ci95": [acc - 0.01, acc + 0.01],
            "wrong_direction_rate": 1.0 - acc, "no_decision_rate_mean": 0.0,
            "top3_recall_mean": rec, "top3_recall_min": rec,
            "gt_top3": gt if gt is not None else list(members[:3]),
            "top3_recall_trivial": len(members) <= tool.K_TOP,
            "selected_top3_rate": {a: 0.0 for a in members},
            "unsafe_top3_rate_without_safety_gate": {},
            "per_pair": pairs, "unsafe_pair_diagnostics": {},
        }
    stats = {label: stat(label, accuracy, recall) for label in tool.SCORE_IDS}
    # by default the incumbent is clearly out-ranked, so gate 14 only fails when a test asks
    # for it; candidate-vs-incumbent tests pass the incumbent tuple explicitly
    stats["incumbent_hit15"] = stat("incumbent_hit15",
                                    *(incumbent if incumbent else (0.40, recall)))
    return {
        "members": list(members), "seeds": [64101, 64102], "layer": "C",
        "physics_stratum": "current", "n_per_seed": n_per_seed, "trials": trials,
        "stream_classes": {a: 0 for a in members}, "safety_full_n": {a: True for a in members},
        "statistics": stats, "loso": {}, "true_null": true_null or {"available": False,
                                                                    "reason": "none"},
    }


def test_gate11_near_zero_gap_boundary_and_violation_semantics():
    members = ["zero_a", "zero_b", "near_a", "near_b", "positive_late"]
    ok = _fake_pair(tool.NEAR_ZERO_GAP, same_policy=True, p95=tool.NEAR_ZERO_GAP)
    report = _fake_report({"p|ok": ok}, members=members)
    cell = tool._gate11_cell(report, "C3_winsor_err")
    assert cell["applicable"] is True and cell["pass"] is True
    assert cell["11a_no_decision_on_equivalent_pairs"]["pass"] is True

    wide = _fake_pair(tool.NEAR_ZERO_GAP + 1e-6, same_policy=True, p95=0.01)
    report = _fake_report({"p|wide": wide}, members=members)
    cell = tool._gate11_cell(report, "C3_winsor_err")
    assert cell["11b_abs_delta_within_gap"]["pass"] is False
    assert "p|wide" in cell["11b_abs_delta_within_gap"]["violations"]
    assert cell["pass"] is False

    decided = _fake_pair(0.005, same_policy=True, no_decision=0.999)
    cell = tool._gate11_cell(_fake_report({"p|d": decided}, members=members), "C3_winsor_err")
    assert cell["11a_no_decision_on_equivalent_pairs"]["pass"] is False

    # a panel with nothing to test reports not_applicable instead of a free pass
    naive = _fake_pair(0.5, truth_kind="BETTER", better="near_a", loser="zero_a")
    cell = tool._gate11_cell(_fake_report({"p|n": naive}, members=members), "C3_winsor_err")
    assert cell["applicable"] is False and cell["pass"] is True
    assert cell["not_applicable_reason"]

    # alpha discipline variant is reported but never gates
    assert cell["11a_alpha_discipline_variant_not_gating"]["gating"] is False


def test_gate12_clear_degradation_gap_clauses():
    members = ["a", "b", "c", "d", "e"]
    good = _fake_pair(tool.CLEAR_DEGRADATION_GAP, truth_kind="BETTER", better="a", loser="b",
                      clear=True, select_better=tool.POWER_TARGET, select_worse=0.0,
                      sign_correct=True)
    report = _fake_report({"a|b": good}, members=members)
    cell = tool._gate12_cell(report, "C3_winsor_err")
    assert cell["applicable"] and cell["pass"] is True
    # 5 members > k=3, so "the degraded arm must not reach top-3" is a real, checkable clause
    assert cell["pairs_checked"]["a|b"]["loser_not_in_top3"]["applicable"] is True
    assert cell["pairs_checked"]["a|b"]["loser_top3_rate"] == 0.0

    just_short = _fake_pair(tool.CLEAR_DEGRADATION_GAP - 1e-9, truth_kind="BETTER", better="a",
                            loser="b", clear=True, select_better=0.96, sign_correct=True)
    cell = tool._gate12_cell(_fake_report({"a|b": just_short}, members=members), "C3_winsor_err")
    assert cell["pairs_checked"]["a|b"]["gap_ok"] is False
    assert cell["violations"]["a|b"]["failed_clauses"] == ["gap_ok"]

    indecisive = _fake_pair(0.08, truth_kind="BETTER", better="a", loser="b", clear=True,
                            select_better=0.949, sign_correct=True)
    cell = tool._gate12_cell(_fake_report({"a|b": indecisive}, members=members), "C3_winsor_err")
    assert "decision_ok" in cell["violations"]["a|b"]["failed_clauses"]

    wrong_sign = _fake_pair(0.08, truth_kind="BETTER", better="a", loser="b", clear=True,
                            select_better=1.0, sign_correct=False)
    cell = tool._gate12_cell(_fake_report({"a|b": wrong_sign}, members=members), "C3_winsor_err")
    assert "sign_correct" in cell["violations"]["a|b"]["failed_clauses"]

    leaked = _fake_pair(0.08, truth_kind="BETTER", better="a", loser="b", clear=True,
                        select_better=1.0, sign_correct=True)
    report = _fake_report({"a|b": leaked}, members=members)
    report["statistics"]["C3_winsor_err"]["selected_top3_rate"]["b"] = 0.3
    cell = tool._gate12_cell(report, "C3_winsor_err")
    assert cell["violations"]["a|b"]["failed_clauses"] == ["loser_top3_ok"]

    unsafe_loser = _fake_pair(0.08, truth_kind="BETTER", better="a", loser="b", clear=True,
                              select_better=1.0, sign_correct=True, unsafe=("b",))
    cell = tool._gate12_cell(_fake_report({"a|b": unsafe_loser}, members=members),
                             "C3_winsor_err")
    assert cell["pairs_checked"]["a|b"]["loser_excluded_by_safety"] is True
    assert cell["pass"] is True

    # not every BETTER pair is a clear degradation: a mean-error-only gap belongs to no gate
    soft = _fake_pair(0.02, truth_kind="BETTER", better="a", loser="b", clear=False, via="mean_error")
    cell = tool._gate12_cell(_fake_report({"a|b": soft}, members=members), "C3_winsor_err")
    assert cell["applicable"] is False and cell["pairs_checked"] == {}


def test_gate13_accuracy_and_gate15_recall_limits_and_loso():
    members = ["a", "b", "c", "d", "e"]
    report = _fake_report({}, members=members, accuracy=tool.SCREENING_ACC_MIN,
                          recall=tool.TOP3_RECALL_MIN)
    assert tool._gate13_cell(report, "C3_winsor_err")["pass"] is True    # >= is enough
    assert tool._gate15_cell(report, "C3_winsor_err")["pass"] is True
    assert tool._gate15_cell(report, "C3_winsor_err")["trivial_because_panel_le_k"] is False

    report = _fake_report({}, members=["a", "b"], accuracy=tool.SCREENING_ACC_MIN - 1e-9,
                          recall=tool.TOP3_RECALL_MIN - 1e-9)
    assert tool._gate13_cell(report, "C3_winsor_err")["pass"] is False
    assert tool._gate15_cell(report, "C3_winsor_err")["pass"] is False
    assert tool._gate15_cell(report, "C3_winsor_err")["trivial_because_panel_le_k"] is True

    report = _fake_report({}, members=members, accuracy=0.99, recall=0.99)
    report["loso"]["C3_winsor_err"] = {"drop64101": {"screening_accuracy_mean": 0.80,
                                                     "top3_recall_mean": 0.99}}
    assert tool._gate13_cell(report, "C3_winsor_err")["pass"] is False
    assert tool._gate15_cell(report, "C3_winsor_err")["loso"]["drop64101"] == 0.99


def test_gate14_beats_incumbent_on_accuracy_recall_and_true_null():
    members = ["a", "b", "c", "d", "e"]
    null = {"available": True, "pair": "zero_a|zero_b",
            "statistics": {"C3_winsor_err": {"wilson_95_upper_bound": 0.04},
                           "incumbent_hit15": {"wilson_95_upper_bound": 0.06}}}
    report = _fake_report({}, members=members, accuracy=0.96, recall=0.95,
                          incumbent=(0.90, 0.95), true_null=null)
    cell = tool._gate14_cell(report, "C3_winsor_err")
    assert cell["accuracy_gain_pp"] == pytest.approx(6.0)
    assert cell["pass"] is True
    assert cell["true_null"]["pass"] is True
    assert cell["self_reference"] is False
    assert tool._gate14_cell(report, "incumbent_hit15")["self_reference"] is True

    worse = _fake_report({}, members=members, accuracy=0.89, recall=0.95, incumbent=(0.90, 0.95))
    assert tool._gate14_cell(worse, "C3_winsor_err")["pass"] is False

    tie_recall = _fake_report({}, members=members, accuracy=0.95, recall=0.95,
                              incumbent=(0.90, 0.95))
    assert tool._gate14_cell(tie_recall, "C3_winsor_err")["pass"] is True   # recall may tie

    leaky = {"available": True, "statistics": {"C3_winsor_err": {"wilson_95_upper_bound": 0.07},
                                               "incumbent_hit15": {"wilson_95_upper_bound": 0.06}}}
    cell = tool._gate14_cell(_fake_report({}, members=members, accuracy=0.99, recall=0.99,
                                          incumbent=(0.90, 0.95), true_null=leaky),
                             "C3_winsor_err")
    assert cell["true_null"]["pass"] is False and cell["pass"] is False

    none = _fake_report({}, members=members, accuracy=0.99, recall=0.99, incumbent=(0.90, 0.95))
    cell = tool._gate14_cell(none, "C3_winsor_err")
    assert cell["true_null"]["applicable"] is False and cell["pass"] is True


def test_panel_gates_require_every_panel_and_are_reported_per_candidate():
    panel_c = _fake_report({}, members=["a", "b", "c", "d", "e"], accuracy=0.97, recall=0.96)
    panel_b = _fake_report({}, members=["a", "b", "c", "d", "e", "f"], accuracy=0.97, recall=0.80)
    panel_b["layer"] = "B"
    panels = {"P-B": panel_b, "P-C": panel_c}
    summary = tool.panel_gates(panels)
    assert summary["candidates"]["C3_winsor_err"]["13_ensemble_screening_accuracy_pass"] is True
    assert summary["candidates"]["C3_winsor_err"]["15_top3_recall_pass"] is False
    assert summary["candidates"]["C3_winsor_err"]["all_panel_gates_pass"] is False
    assert summary["incumbent_reference"]["panels"]["P-C"]["layer"] == "C"
    assert sorted(summary["candidates"]) == sorted(tool.SCORE_IDS)
    assert set(summary["per_candidate_gate_bools"]["C1_soft_hit_w005"]) == {
        f"{g.split('_')[0]}_{g.split('_', 1)[1]}" for g in tool.PANEL_GATES}


# --------------------------------------------------------------------- panel plumbing


def test_incumbent_and_candidates_share_one_grid_and_n(monkeypatch):
    monkeypatch.setattr(tool, "PANEL_N_PER_SEED", 12)
    tables = _panel_two_class(arm_b_offset=0.02)
    report = tool.build_panel_report(tables, ["good", "better", "other"], [64101, 64102],
                                     "C", trials=25, seed_offset=0)
    assert sorted(report["statistics"]) == sorted(tool.PANEL_STATISTICS)
    grid = {(cell["n_per_seed"], cell["n_per_member"], cell["trials"])
            for cell in report["statistics"].values()}
    assert len(grid) == 1
    assert grid == {(12, 24, 25)}
    assert report["stream_class_count"] == 2
    assert report["stream_class_matrix"]["good|better"] is True
    # n never exceeds what the buckets actually hold
    assert report["bucket_length_min"] == EPISODES
    assert report["true_null"]["available"] is False


def test_panel_true_null_and_membership_cover_the_same_policy_pair():
    tables = {}
    for seed in (64101, 64102):
        tables[("zero_a", seed)] = _mk("zero_a", seed, _ramp())
        tables[("zero_b", seed)] = _mk("zero_b", seed, _ramp(offset=0.08), release=RELEASE_B)
    arms, seeds = tool.panel_membership(tables, ("zero_a", "zero_b"), "P-test")
    assert arms == ["zero_a", "zero_b"] and seeds == [64101, 64102]
    classes = tool.stream_classes(tables, arms, seeds)
    pooled = {a: tool.pool([tables[(a, s)] for s in seeds], a, "C") for a in arms}
    null = tool.panel_true_null_fp(tables, arms, seeds, classes["canonical"], 10, 20,
                                   np.random.default_rng(5), pooled)
    assert null["available"] is True and null["pair"] == "zero_a|zero_b"
    assert null["trials_per_seed_per_statistic"] == 20
    assert sorted(null["statistics"]) == sorted(tool.PANEL_STATISTICS)
    for label, cell in null["statistics"].items():
        assert cell["trials"] == 40                      # 20 trials x 2 seeds, per statistic
        assert cell["wilson_95_upper_bound"] >= cell["false_positive_rate"]
        assert cell["false_positive_rate"] < 0.25
        assert len(cell["null_abs_p975_per_seed"]) == 2

    # same-policy arms on ONE stream cannot form a null: nothing is silently assumed
    merged = {}
    for seed in (64101, 64102):
        merged[("zero_a", seed)] = _mk("zero_a", seed, _ramp())
        merged[("zero_b", seed)] = _mk("zero_b", seed, _ramp(offset=0.08))
    classes = tool.stream_classes(merged, arms, seeds)
    pooled = {a: tool.pool([merged[(a, s)] for s in seeds], a, "C") for a in arms}
    null = tool.panel_true_null_fp(merged, arms, seeds, classes["canonical"], 10, 20,
                                   np.random.default_rng(6), pooled)
    assert null["available"] is False
    assert "independent-stream pair" in null["reason"]

    with pytest.raises(tool.ProtocolError, match="pre-registered members absent"):
        tool.panel_membership(tables, ("zero_a", "ghost"), "P-test")
    with pytest.raises(tool.ProtocolError, match="fewer than two usable seeds"):
        tool.panel_membership({("zero_a", 64101): tables[("zero_a", 64101)],
                               ("zero_b", 64102): tables[("zero_b", 64102)]},
                              ("zero_a", "zero_b"), "P-test")
    tool.panel_membership({("zero_a", 64101): tables[("zero_a", 64101)],
                           ("zero_b", 64101): tables[("zero_b", 64101)]},
                          ("zero_a", "zero_b"), "P-test", allow_single_seed=True)


def _graded(arm, seed, n_bad, *, release=RELEASE_A, net=False):
    """n_bad episodes land far (0.45 m), the rest at 0.05 m, so Hit@15 = 1 - n_bad/EPISODES."""
    errors = [0.45] * n_bad + [0.05] * (EPISODES - n_bad)
    return _mk(arm, seed, errors, release=release, net=net)


def test_synthetic_panel_scores_unsafe_pairs_as_must_not_select():
    members = ["zero_a", "zero_b", "near_a", "near_b", "positive_late"]
    tables = {}
    for seed in (64101, 64102):
        tables[("zero_a", seed)] = _graded("zero_a", seed, 2)
        tables[("zero_b", seed)] = _graded("zero_b", seed, 8, release=RELEASE_B)
        tables[("near_a", seed)] = _graded("near_a", seed, 16)
        tables[("near_b", seed)] = _graded("near_b", seed, 26)
        # 15 % Hit@15 and 100 % net contact: unsafe, so it must never be chosen
        tables[("positive_late", seed)] = _graded("positive_late", seed, 34, net=True)
    report = tool.build_panel_report(tables, members, [64101, 64102], "C", trials=40,
                                     seed_offset=10)
    cell = report["statistics"]["C3_winsor_err"]
    assert cell["pairs_total"] == 10
    assert cell["pairs_with_unsafe_member"] == 4
    # section 7.2 gate 13 keeps the unsafe pairs in the denominator
    assert cell["pairs_scored"] == 10
    assert "positive_late" not in cell["gt_top3"]
    assert cell["top3_recall_trivial"] is False
    assert cell["screening_accuracy_mean"] >= tool.SCREENING_ACC_MIN
    assert cell["top3_recall_mean"] >= tool.TOP3_RECALL_MIN
    assert cell["unsafe_pair_diagnostics"]
    for key, diag in cell["unsafe_pair_diagnostics"].items():
        assert diag["unsafe_members"] == ["positive_late"]
        assert diag["consistent_rate"] >= 0.9
    assert report["safety_full_n"]["positive_late"] is False
    # gate 12 checks the degraded pairs, and the safety-excluded loser is judged by exclusion
    g12 = tool._gate12_cell(report, "C3_winsor_err")
    assert g12["applicable"] is True
    with_unsafe = [k for k, v in g12["pairs_checked"].items() if "positive_late" in k]
    assert with_unsafe and all(g12["pairs_checked"][k]["loser_excluded_by_safety"]
                               for k in with_unsafe)
    assert g12["violations"] or g12["pairs_checked"]
    # known contract tension, encoded so it cannot be missed: gate 12 demands that the degraded
    # member j stay out of top-3, yet a degraded arm can still be a legitimate top-3 member
    # (here near_a is the third of four safe arms, so it is both a loser and a selection).
    tension = [k for k, v in g12["violations"].items() if v["failed_clauses"] == ["loser_top3_ok"]]
    assert tension, g12["violations"]
    assert all(g12["pairs_checked"][k]["loser"] in cell["gt_top3"] for k in tension)
    assert all(g12["pairs_checked"][k]["truth_via"] == "hit15" for k in tension)


def test_top3_recall_is_not_trivial_and_excludes_the_worst_members():
    members = ["m1", "m2", "m3", "m4", "m5", "m6"]
    tables = {}
    for seed in (64101, 64102):
        for pos, arm in enumerate(members):
            tables[(arm, seed)] = _graded(arm, seed, 2 + 6 * pos)
    report = tool.build_panel_report(tables, members, [64101, 64102], "C", trials=30,
                                     seed_offset=20)
    cell = report["statistics"]["C1_soft_hit_w005"]
    assert cell["top3_recall_trivial"] is False       # 6 members > k = 3
    assert cell["gt_top3"] == ["m1", "m2", "m3"]
    assert cell["top3_recall_mean"] >= tool.TOP3_RECALL_MIN
    assert cell["selected_top3_rate"]["m6"] == 0.0


def test_evaluate_panels_runs_leave_one_seed_out_and_labels_gating(monkeypatch):
    monkeypatch.setattr(tool, "PANEL_N_PER_SEED", 10)
    monkeypatch.setattr(tool, "PANELS", {
        "P-C": {"layer": "C", "physics_stratum": "current",
                "members": ("zero_a", "zero_b", "near_a"), "note": "synthetic",
                "n_per_seed": 10}})
    tables = {}
    for seed in (64101, 64102, 64103):
        tables[("zero_a", seed)] = _hits_bucket("zero_a", 0.55, seed)
        tables[("zero_b", seed)] = _hits_bucket("zero_b", 0.30, seed, release=RELEASE_B)
        tables[("near_a", seed)] = _hits_bucket("near_a", 0.65, seed)
    panels = tool.evaluate_panels({"P-C": tables}, "screen")
    report = panels["P-C"]
    assert report["gating"] is True
    assert report["panel_role"] == "hard_gate_panel_current_physics"
    assert report["n_per_seed"] == 10 and report["trials"] == tool.SCREEN_PANEL_TRIALS
    assert sorted(report["loso"]["_seeds_kept"]) == ["drop64101", "drop64102", "drop64103"]
    assert report["loso"]["_seeds_kept"]["drop64103"] == [64101, 64102]
    for label in tool.PANEL_STATISTICS:
        assert len(report["loso"][label]) == 3
        for fold in report["loso"][label].values():
            assert fold["trials"] == max(tool.SCREEN_PANEL_TRIALS // tool.LOSO_TRIALS_DIVISOR, 100)

    smoke = tool.evaluate_panels({"P-C": {k: v for k, v in tables.items()
                                          if k[1] == 64101}}, "smoke")
    assert smoke["P-C"]["gating"] is False
    assert smoke["P-C"]["seeds"] == [64101]
    assert smoke["P-C"]["loso"] == {}
    assert tool.evaluate_panels({"P-C": {}}, "screen") == {}


# --------------------------------------------------------------------- power grid


def test_extrapolated_n_is_labelled_and_never_gates():
    buckets = {}
    for seed in (64101, 64102):
        buckets[("base", seed)] = _mk("base", seed, _ramp())
        buckets[("cand", seed)] = _mk("cand", seed, _ramp(offset=0.06), release=RELEASE_B)
    rows = tool.paired_power_curve(buckets, "base", "cand", "C3_winsor_err", [64101, 64102],
                                   trials=25, rng=np.random.default_rng(21),
                                   grid=(10, 20, 100, 300))
    regimes = {r["n_per_seed"]: r["regime"] for r in rows}
    assert regimes == {10: "measured", 20: "measured", 100: "bootstrap_extrapolation",
                       300: "bootstrap_extrapolation"}
    assert all(r["pooled_pairs"] == r["n_per_seed"] * 2 for r in rows)
    assert tool.first_n_reaching(rows, "direction_correct_rate", 0.5) == 10
    # an extrapolated row that "reaches" the target still cannot be returned
    fake = [{"n_per_seed": 10, "regime": "measured", "decided_correct_rate": 0.10},
            {"n_per_seed": 300, "regime": "bootstrap_extrapolation", "decided_correct_rate": 1.0}]
    assert tool.first_n_reaching(fake, "decided_correct_rate") is None


def test_paired_power_curve_direction_is_correct_for_a_real_gap():
    buckets = {}
    for seed in (64101, 64102):
        buckets[("base", seed)] = _mk("base", seed, _ramp(offset=0.06))
        buckets[("cand", seed)] = _mk("cand", seed, _ramp())
    rows = tool.paired_power_curve(buckets, "cand", "base", "C3_winsor_err", [64101, 64102],
                                   trials=30, rng=np.random.default_rng(22), grid=(20,))
    assert rows[0]["direction_correct_rate"] == 1.0
    assert rows[0]["decided_correct_rate"] == 1.0


# --------------------------------------------------------------------- branch table


ALL_CANDIDATE_GATES = (
    "1_inputs_read_only_and_hashed", "2_bit_identical_ties_exactly", "3_safety_gate_first",
    "4_positive_control_last") + tool.LAYER_C_GATES + (
    "9_denominator_and_schema_honesty", "10_manifest_complete")


def _fake_result(gates_by_candidate, gate6):
    base = {sid: {g: True for g in ALL_CANDIDATE_GATES} for sid in tool.SCORE_IDS}
    for sid, flips in gates_by_candidate.items():
        for gate, value in flips.items():
            base[sid][gate] = value
    for sid in tool.SCORE_IDS:
        # gates 1 and 10 are judged by the runner, not by analyze_layer_c
        base[sid]["1_inputs_read_only_and_hashed"] = None
        base[sid]["10_manifest_complete"] = None
    return {"per_candidate_gates": base, "gate6_detail": {
        sid: {"extrapolation_reaches_0.95": gate6.get(sid, (False, None))[0],
              "n_ratio": gate6.get(sid, (False, None))[1]} for sid in tool.SCORE_IDS}}


def _fake_panels(accuracy_by_panel, recall_by_panel):
    out = {}
    for name, acc in accuracy_by_panel.items():
        members = ["a", "b", "c", "d", "e", "f"] if name == "P-B" else ["a", "b", "c", "d", "e"]
        report = _fake_report({}, members=members, accuracy=acc, recall=recall_by_panel[name])
        report["layer"] = "B" if name == "P-B" else "C"
        out[name] = report
    return out


def test_branch_order_and_layer_c_are_never_substituted_by_layers_a_b():
    diagnostics = {"B": {"records": [1], "contradictions": []},
                   "A": {"records": [1], "contradictions": []}}
    clean = {sid: {} for sid in tool.SCORE_IDS}

    # every panel gate passes, a layer-C gate fails for all candidates -> branch 2
    panels = _fake_panels({"P-C": 0.99, "P-B": 0.99}, {"P-C": 0.99, "P-B": 0.99})
    result = _fake_result({sid: {"5_true_null_permutation_calibration": False}
                           for sid in tool.SCORE_IDS}, {})
    decision = tool.decide(result, diagnostics, panels, tool.panel_gates(panels), True, True)
    assert decision["branch"] == "no_candidate_qualifies"
    assert "5_true_null_permutation_calibration" in \
        decision["branch_evidence"]["layer_c_gates_failing_for_all_candidates"]

    # a panel gate that fails only on P-C, while P-B holds and layer C passes -> branch 3
    panels = _fake_panels({"P-C": 0.50, "P-B": 0.99}, {"P-C": 0.99, "P-B": 0.99})
    decision = tool.decide(_fake_result(clean, {}), diagnostics, panels,
                           tool.panel_gates(panels), True, True)
    assert decision["branch"] == "cross_version_only"
    assert decision["branch_evidence"]["panel_gates_failing_for_all_candidates_on_P_C_only"] == \
        ["13_ensemble_screening_accuracy"]

    # gate 6 short only in the bootstrap_extrapolation regime -> branch 4
    panels = _fake_panels({"P-C": 0.99, "P-B": 0.99}, {"P-C": 0.99, "P-B": 0.99})
    result = _fake_result({sid: {"6_power_at_operating_n": False} for sid in tool.SCORE_IDS},
                          {sid: (True, None) for sid in tool.SCORE_IDS})
    decision = tool.decide(result, diagnostics, panels, tool.panel_gates(panels), True, True)
    assert decision["branch"] == "candidate_needs_larger_n"
    assert decision["branch_evidence"]["gate6_failing_for_all_candidates"] is True
    assert "6_power_at_operating_n" not in \
        decision["branch_evidence"]["layer_c_gates_failing_for_all_candidates"]

    # gate 6 short in both regimes -> branch 2, not branch 4
    result = _fake_result({sid: {"6_power_at_operating_n": False} for sid in tool.SCORE_IDS}, {})
    decision = tool.decide(result, diagnostics, panels, tool.panel_gates(panels), True, True)
    assert decision["branch"] == "no_candidate_qualifies"

    # everything passes -> branch 5, frozen candidate is the smallest n_ratio
    result = _fake_result(clean, {"C1_soft_hit_w005": (False, 4.0),
                                 "C2_soft_hit_w010": (False, 2.0),
                                 "C3_winsor_err": (False, 8.0)})
    decision = tool.decide(result, diagnostics, panels, tool.panel_gates(panels), True, True)
    assert decision["branch"] == "ensemble_selector_qualifies"
    assert decision["frozen_candidate"] == "C2_soft_hit_w010"

    # structural failure outranks everything -> branch 1
    panels_c = _fake_panels({"P-C": 0.99}, {"P-C": 0.99})
    decision = tool.decide(_fake_result(clean, {}), diagnostics, panels_c,
                           tool.panel_gates(panels_c), True, False)
    assert decision["branch"] == "protocol_invalid"
    assert "10_manifest_complete" in decision["branch_evidence"]["structural_gates_failed"]
    assert decision["conclusion_ceiling"].startswith("development-time policy ensemble selector")

    # a panel gate failing everywhere is branch 2, not branch 3
    panels = _fake_panels({"P-C": 0.50, "P-B": 0.50}, {"P-C": 0.99, "P-B": 0.99})
    decision = tool.decide(_fake_result(clean, {}), diagnostics, panels,
                           tool.panel_gates(panels), True, True)
    assert decision["branch"] == "no_candidate_qualifies"


def test_layer_c_and_panel_gate_names_are_registered_and_disjoint():
    assert set(tool.LAYER_C_GATES).isdisjoint(tool.STRUCTURAL_GATES)
    assert set(tool.PANEL_GATES).isdisjoint(set(tool.LAYER_C_GATES) | set(tool.STRUCTURAL_GATES))
    # gate 6 is branch 4's precondition, so it must not sit in branch 2's stop list
    assert set(tool.LAYER_C_STOP_GATES) == set(tool.LAYER_C_GATES) - {"6_power_at_operating_n"}
    assert set(tool.BRANCHES) == {"protocol_invalid", "no_candidate_qualifies",
                                 "cross_version_only", "candidate_needs_larger_n",
                                 "ensemble_selector_qualifies"}
    assert tool.decide(_fake_result({sid: {} for sid in tool.SCORE_IDS}, {}), {}, {},
                       tool.panel_gates(_fake_panels({"P-C": 0.99}, {"P-C": 0.99})),
                       True, True)["branch"] in tool.BRANCHES


# --------------------------------------------------------------------- layer C accounting


def test_layer_c_integrity_copies_are_excluded_from_the_sample():
    unique, integrity, accounting = tool.load_layer_c(tool.REPO_ROOT)
    assert accounting == {
        "stored_buckets": tool.EXPECTED_C["stored_buckets"],
        "stored_records": tool.EXPECTED_C["stored_records"],
        "unique_buckets": tool.EXPECTED_C["unique_buckets"],
        "unique_trajectories": tool.EXPECTED_C["unique_trajectories"],
        "integrity_only_buckets": tool.EXPECTED_C["integrity_only_buckets"],
        "integrity_only_records": tool.EXPECTED_C["integrity_only_records"],
        "unique_arms": sorted(tool.LAYER_C_UNIQUE_ARMS),
        "integrity_only_arms": sorted(tool.LAYER_C_INTEGRITY_ARMS),
    }
    assert "zero_c" not in {arm for arm, _ in unique}
    assert all(b.integrity_only for b in integrity.values())
    assert not any(b.integrity_only for b in unique.values())
    assert sum(b.n for b in integrity.values()) == tool.EXPECTED_C["integrity_only_records"]
    assert set(integrity) == {("zero_a", s) for s in tool.DEV_SEEDS} | \
                           {("zero_c", s) for s in tool.DEV_SEEDS}
    # every bucket is the declared 100 episodes, so no ratio in this contract has a silent n
    assert all(b.n == tool.N_BUCKET_C for b in list(unique.values()) + list(integrity.values()))
    assert all(not any(math.isnan(v) and h for v, h in zip(b.error, b.has_error))
               for b in unique.values())


def test_diagnostic_layers_are_read_and_kept_out_of_layer_c():
    layer_b, layer_a = tool.load_diagnostic_layers(tool.REPO_ROOT)
    assert layer_b and layer_a
    assert all(b.layer == "B" for b in layer_b.values())
    assert all(b.layer == "A" for b in layer_a.values())
    assert all(b.seed not in tool.HELD_OUT_SEEDS for b in
               list(layer_b.values()) + list(layer_a.values()))
    assert tool.PANELS["P-B"]["layer"] == "B" and tool.PANELS["P-A"]["layer"] == "A"
    assert tool.PANELS["P-A"]["note"].startswith("cross_physics_real_policy_pair")
    # the panel specs never name an integrity-only arm; P-B is filled at load time, so the
    # resolved archive membership is checked instead of a pre-registered tuple
    assert tool.PANELS["P-B"]["members"] is None
    for name, spec in tool.PANELS.items():
        if spec["members"] is not None:
            assert "zero_c" not in set(spec["members"]), \
                f"{name} would put an integrity copy in a panel"
    assert "zero_c" not in {arm for arm, _ in layer_b}
    assert set(tool.PANELS["P-C"]["members"]) == set(tool.LAYER_C_UNIQUE_ARMS)


def test_panel_specs_match_the_contract():
    assert set(tool.PANELS) == {"P-C", "P-B", "P-A"}
    assert tool.PANELS["P-C"]["physics_stratum"] == "current"
    assert tool.PANELS["P-B"]["physics_stratum"] != tool.PANELS["P-C"]["physics_stratum"]
    assert set(tool.PANELS["P-A"]["members"]) == {"zero", "selector"}
    assert tool.PANEL_N_PER_SEED == tool.OPERATING_N == 30
    assert tool.PANEL_TRIALS == tool.PERMUTATION_TRIALS == 2_000
    assert (tool.NEAR_ZERO_GAP, tool.CLEAR_DEGRADATION_GAP, tool.SCREENING_ACC_MIN,
            tool.TOP3_RECALL_MIN, tool.K_TOP) == (0.01, 0.05, 0.95, 0.90, 3)
    assert tool.MEIG_HIT15 == 0.05 and tool.MEIG_MEAN_ERROR_M == 0.020
