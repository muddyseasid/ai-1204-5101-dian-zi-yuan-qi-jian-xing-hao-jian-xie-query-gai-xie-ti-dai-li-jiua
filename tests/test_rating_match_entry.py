"""Regression tests for rating-dimension normalization, upward relaxation, automotive ordering,
and edition-hash-bound ranker invalidation (power inductor / shunt resistor ticket)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from elec_bom_query import BomRewritePipeline, build_pipeline
from elec_bom_query.bom_synonym_graph import RewriteCandidate
from elec_bom_query.core import WalRegistry
from elec_bom_query.eol_compliance_gate import (
    ComplianceEvaluationResult,
    ComplianceStatus,
    EvaluatedCandidate,
    InterceptDecision,
)
from elec_bom_query.lexicon_release_ctrl import EditionPayload, EditionSnapshot
from elec_bom_query.package_normalizer import PackageNormalizerService, TempGrade
from elec_bom_query.part_tokenizer import PartTokenizerService, TokenKind
from elec_bom_query.temp_grade_ranker import RankerConfig, TempGradeRankerService

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEED_FILE = PROJECT_ROOT / "sample_data" / "lexicon_seed.json"

IND_AUTO_QUERY = "功率电感 2512 2.2uH 2W 500mA 车规 -40~125℃"
RES_AUTO_QUERY = "分流电阻 2512 10mR 1% 2W 500mA AEC-Q200"


def _pipeline_with_fixture(tmpdir: str, fixture: dict, policy_data: dict | None = None) -> BomRewritePipeline:
    """Construct a pipeline backed by a single custom fixture edition (version 1)."""
    db_path = Path(tmpdir) / "custom_rating.db"
    pipeline = BomRewritePipeline(registry=WalRegistry(db_path), policy_data=policy_data or {})
    snap = pipeline.releases.publish_from_dict(fixture, expected_version=0)
    assert snap.edition_version == 1
    return pipeline


class TestPowerCurrentTokenNormalization(unittest.TestCase):
    def setUp(self) -> None:
        self.tok = PartTokenizerService()
        self.norm = PackageNormalizerService()

    def test_2w_and_500ma_are_first_class_power_current_tokens(self) -> None:
        result = self.tok.tokenize("功率电感 2512 2.2uH 2W 500mA")
        kinds = {t.normalized_text: t.kind for t in result.tokens}
        self.assertEqual(kinds["2W"], TokenKind.POWER)
        self.assertEqual(kinds["500mA"], TokenKind.CURRENT)

        normalized = self.norm.normalize(result)
        self.assertIsNotNone(normalized.power_rating)
        self.assertIsNotNone(normalized.current_rating)
        self.assertAlmostEqual(normalized.power_w, 2.0, places=9)
        self.assertAlmostEqual(normalized.current_a, 0.5, places=9)
        self.assertEqual(normalized.power_rating.canonical_display, "2W")
        self.assertEqual(normalized.current_rating.canonical_display, "500mA")
        # Every content token (including the rating tokens) is recognized -> coverage stays high.
        self.assertEqual(normalized.token_coverage_ratio, 1.0)
        self.assertEqual(normalized.component_family, "IND")

    def test_fullwidth_rating_units_normalize_to_same_si_values(self) -> None:
        result = self.tok.tokenize("分流电阻 2512 10mR 1% ２Ｗ　５００ｍＡ")
        normalized = self.norm.normalize(result)
        self.assertAlmostEqual(normalized.power_w, 2.0, places=6)
        self.assertAlmostEqual(normalized.current_a, 0.5, places=6)
        self.assertEqual(normalized.token_coverage_ratio, 1.0)

    def test_milli_prefixes_parse_to_si(self) -> None:
        from elec_bom_query.package_normalizer.normalizer import parse_current, parse_power

        power = parse_power("500mW")
        current = parse_current("3A")
        self.assertAlmostEqual(power.si_value, 0.5, places=9)
        self.assertEqual(power.canonical_display, "500mW")
        self.assertAlmostEqual(current.si_value, 3.0, places=9)
        self.assertEqual(current.canonical_display, "3A")


class TestDefaultSeedRatingEntry(unittest.TestCase):
    """End-to-end behavior of the shipped entry with the extended rating lexicon."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.pipeline = build_pipeline(db_path=Path(self.tmpdir.name) / "rating_e2e.db")

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_power_inductor_2w_500ma_no_false_reject_and_auto_first(self) -> None:
        resp = self.pipeline.rewrite(IND_AUTO_QUERY, eval_time_utc="2026-06-15T00:00:00Z", request_id="rating-ind")
        self.assertEqual(resp.normalized.power_w, 2.0)
        self.assertAlmostEqual(resp.normalized.current_a, 0.5, places=9)
        self.assertEqual(resp.normalized.temp_spec.grade, TempGrade.AUTOMOTIVE_G1)
        self.assertGreaterEqual(resp.normalized.token_coverage_ratio, 0.99)

        self.assertEqual(resp.ranking.decision.value, "ACCEPT")
        self.assertEqual(resp.ranking.top_candidate, "LQM25HPN2R2MGRD")

        tree_codes = [c.part_code for c in resp.rewrite_tree.candidates]
        for code in ("LQM25HPN2R2MGRD", "SPM2512-2R2-AEC", "MLZ2512N2R2L000"):
            self.assertIn(code, tree_codes)

        modes = {s.spec_node: s for s in resp.rewrite_tree.relaxed_seeds}
        self.assertIn("IND:2512:2.2UH:2W:500MA", modes)
        self.assertEqual(modes["IND:2512:2.2UH:2W:500MA"].match_mode, "EFFECTIVE_EXACT")
        relaxed_hi = modes["IND:2512:2.2UH:3W:1A"]
        self.assertEqual(relaxed_hi.match_mode, "RATING_RELAXED")
        self.assertIn("power", relaxed_hi.relaxed_dimensions)
        self.assertIn("current", relaxed_hi.relaxed_dimensions)

        ranked = [c.part_code for c in resp.ranking.candidates]
        self.assertLess(ranked.index("LQM25HPN2R2MGRD"), ranked.index("MLZ2512N2R2L000"))
        self.assertLess(ranked.index("SPM2512-2R2-AEC"), ranked.index("MLZ2512N2R2L000"))
        industrial = next(c for c in resp.ranking.candidates if c.part_code == "MLZ2512N2R2L000")
        self.assertEqual(industrial.temp_grade, "INDUSTRIAL")
        self.assertFalse(industrial.temp_grade_compatible)
        self.assertIn("power", industrial.relaxed_dimensions)
        self.assertIsNotNone(resp.ranking.confidence_band)
        self.assertTrue(0.0 <= resp.ranking.confidence_band.lower_bound <= resp.ranking.top_probability + 1e-9)

    def test_shunt_resistor_2w_500ma_automotive_precedes_industrial(self) -> None:
        resp = self.pipeline.rewrite(RES_AUTO_QUERY, eval_time_utc="2026-06-15T00:00:00Z", request_id="rating-res")
        self.assertEqual(resp.ranking.decision.value, "ACCEPT")
        self.assertEqual(resp.ranking.top_candidate, "WSL2512R0100FEA")
        grades = [(c.part_code, c.temp_grade) for c in resp.ranking.candidates]
        self.assertEqual(grades[0], ("WSL2512R0100FEA", "AUTOMOTIVE_G1"))
        self.assertEqual(grades[1][1], "AUTOMOTIVE_G1")
        self.assertEqual(grades[-1], ("LR2512-10MR-3W", "INDUSTRIAL"))
        # Industrial substitute is retained in the rewrite tree (not removed by the grade rule).
        self.assertIn("LR2512-10MR-3W", [c.part_code for c in resp.rewrite_tree.candidates])

    def test_entry_delivers_rewrite_tree_intercept_tickets_and_final_ranking(self) -> None:
        resp = self.pipeline.rewrite(
            "贴片电容 0805 100nF 50V X7R",
            eval_time_utc="2026-06-15T00:00:00Z",
            request_id="rating-deliver",
        )
        payload = resp.to_dict()
        for key in ("rewrite_tree", "compliance", "ranking"):
            self.assertIn(key, payload)
        blocked = resp.compliance.blocked_tickets
        self.assertTrue(any(t.part_code == "GRM21BR71H104KA01L" for t in blocked))
        for ticket in blocked:
            self.assertTrue(ticket.ticket_id and ticket.rule_id and ticket.status)
        # The blocked MPN is still present in the M3 rewrite tree; M4 issues the intercept ticket.
        self.assertIn("GRM21BR71H104KA01L", [c.part_code for c in resp.rewrite_tree.candidates])
        self.assertEqual(resp.ranking.top_candidate, "CL21B104KBCNNNC")


class TestUpwardRatingRelaxationFixture(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_higher_voltage_same_spec_matches_while_lower_voltage_downgrade_is_rejected(self) -> None:
        fixture = {
            "edition_id": "ed-voltage-up",
            "description": "100V same-spec rescue; 25V downgrade must not match",
            "synonyms": [
                {
                    "source": "CAP:0805:100nF:100V:X7R",
                    "target": "CAP100V-MPN",
                    "weight": 0.95,
                    "bidirectional": False,
                    "relation": "SPEC_TO_MPN",
                    "package": "0805",
                    "temp_grade": "INDUSTRIAL",
                    "voltage_v": 100.0,
                    "dielectric": "X7R",
                },
                {
                    "source": "CAP:0805:100nF:25V:X7R",
                    "target": "CAP25V-MPN",
                    "weight": 0.9,
                    "bidirectional": False,
                    "relation": "SPEC_TO_MPN",
                    "package": "0805",
                    "temp_grade": "COMMERCIAL",
                    "voltage_v": 25.0,
                    "dielectric": "X7R",
                },
            ],
            "eol_rules": [],
        }
        pipe = _pipeline_with_fixture(self.tmpdir.name, fixture)
        resp = pipe.rewrite("0805 100nF 50V X7R", eval_time_utc="2026-06-15T00:00:00Z", persist_audit=False)

        codes = [c.part_code for c in resp.rewrite_tree.candidates]
        self.assertIn("CAP100V-MPN", codes)
        self.assertNotIn("CAP25V-MPN", codes)
        self.assertGreaterEqual(resp.rewrite_tree.pruned_by_rating_guard, 1)
        matches = resp.rewrite_tree.relaxed_seeds
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0].spec_node, "CAP:0805:100NF:100V:X7R")
        self.assertEqual(matches[0].relaxed_dimensions, ("voltage",))
        self.assertEqual(resp.ranking.decision.value, "ACCEPT")
        self.assertEqual(resp.ranking.top_candidate, "CAP100V-MPN")
        self.assertEqual(resp.ranking.candidates[0].relaxed_dimensions, ("voltage",))

    def test_lower_power_and_current_rating_are_drift_not_matches(self) -> None:
        fixture = {
            "edition_id": "ed-power-current-up",
            "synonyms": [
                {
                    "source": "IND:2512:2.2uH:5W:1A",
                    "target": "IND-HI-MPN",
                    "weight": 0.99,
                    "bidirectional": False,
                    "relation": "SPEC_TO_MPN",
                    "package": "2512",
                    "temp_grade": "INDUSTRIAL",
                    "power_w": 5.0,
                    "current_a": 1.0,
                },
                {
                    "source": "IND:2512:2.2uH:1W:200mA",
                    "target": "IND-LO-MPN",
                    "weight": 0.95,
                    "bidirectional": False,
                    "relation": "SPEC_TO_MPN",
                    "package": "2512",
                    "temp_grade": "COMMERCIAL",
                    "power_w": 1.0,
                    "current_a": 0.2,
                },
            ],
            "eol_rules": [],
        }
        pipe = _pipeline_with_fixture(self.tmpdir.name, fixture)
        resp = pipe.rewrite("功率电感 2512 2.2uH 2W 500mA", persist_audit=False)
        codes = [c.part_code for c in resp.rewrite_tree.candidates]
        self.assertIn("IND-HI-MPN", codes)
        self.assertNotIn("IND-LO-MPN", codes)
        relaxed = resp.rewrite_tree.relaxed_seeds[0]
        self.assertEqual(set(relaxed.relaxed_dimensions), {"power", "current"})


class TestAutomotiveGradeTierHardOrdering(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_industrial_high_weight_candidate_cannot_precede_automotive(self) -> None:
        # Extreme weight trap: the industrial relaxed candidate has a higher raw graph weight and
        # ranking penalties are disabled. The grade tier key must still put the car-grade part first.
        fixture = {
            "edition_id": "ed-auto-tier",
            "synonyms": [
                {
                    "source": "IND:2512:2.2uH:2W:500mA",
                    "target": "AUTO-IND-MPN",
                    "weight": 0.8,
                    "bidirectional": False,
                    "relation": "SPEC_TO_MPN",
                    "package": "2512",
                    "temp_grade": "AUTOMOTIVE_G1",
                    "power_w": 2.0,
                    "current_a": 0.5,
                },
                {
                    "source": "IND:2512:2.2uH:3W:2A",
                    "target": "IND-IND-MPN",
                    "weight": 1.0,
                    "bidirectional": False,
                    "relation": "SPEC_TO_MPN",
                    "package": "2512",
                    "temp_grade": "INDUSTRIAL",
                    "power_w": 3.0,
                    "current_a": 2.0,
                },
            ],
            "eol_rules": [],
        }
        policy = {
            "graph_search": {"rating_relaxation_seed_decay": 1.0},
            "ranker": {"temp_grade_mismatch_penalty": 0.0, "rating_relaxation_penalty": 0.0},
        }
        pipe = _pipeline_with_fixture(self.tmpdir.name, fixture, policy_data=policy)
        resp = pipe.rewrite(IND_AUTO_QUERY, persist_audit=False)

        ranked = resp.ranking.candidates
        self.assertEqual(ranked[0].part_code, "AUTO-IND-MPN")
        self.assertEqual(resp.ranking.top_candidate, "AUTO-IND-MPN")
        auto_row = next(c for c in ranked if c.part_code == "AUTO-IND-MPN")
        ind_row = next(c for c in ranked if c.part_code == "IND-IND-MPN")
        self.assertTrue(auto_row.temp_grade_compatible)
        self.assertFalse(ind_row.temp_grade_compatible)
        # The trap is real: without tier ordering the industrial row has the higher raw logit.
        self.assertGreater(ind_row.raw_logit, auto_row.raw_logit)
        # Industrial material remains delivered in the rewrite tree.
        self.assertIn("IND-IND-MPN", [c.part_code for c in resp.rewrite_tree.candidates])


class TestRankerEditionCacheInvalidation(unittest.TestCase):
    def test_ranker_cache_hits_and_drift_invalidation_telemetry(self) -> None:
        ranker = TempGradeRankerService(RankerConfig())
        query = PackageNormalizerService().normalize(
            PartTokenizerService().tokenize("0805 100nF 50V X7R -40~125℃")
        )
        candidate = EvaluatedCandidate(
            candidate=RewriteCandidate(
                part_code="AUTO-PART",
                cumulative_weight=0.95,
                best_depth=1,
                relation="SPEC_TO_MPN",
                package="0805",
                temp_grade="AUTOMOTIVE_G1",
                voltage_v=50.0,
            ),
            status=ComplianceStatus.ACTIVE,
            decision=InterceptDecision.ALLOW,
        )
        comp = ComplianceEvaluationResult(
            edition_id="ed-1",
            config_hash="h1",
            evaluated_at_utc="2026-06-01T00:00:00Z",
            passed_candidates=(candidate,),
        )
        ed1 = EditionSnapshot(1, "ed-1", "initial", "h1", EditionPayload(), "2026-06-01T00:00:00Z")
        ed2 = EditionSnapshot(2, "ed-2", "rules update", "h2", EditionPayload(), "2026-06-02T00:00:00Z")

        first = ranker.rank(comp, query, edition=ed1)
        second = ranker.rank(comp, query, edition=ed1)
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        self.assertEqual(ranker.cache_telemetry().hits, 1)

        drifted = ranker.rank(comp, query, edition=ed2)
        self.assertFalse(drifted.cache_hit)
        telemetry = ranker.cache_telemetry()
        self.assertEqual(telemetry.invalidations, 1)
        self.assertEqual(telemetry.bound_edition_id, "ed-2")
        self.assertEqual(telemetry.bound_config_hash, "h2")
        self.assertIsNotNone(drifted.confidence_band)

    def test_dictionary_temp_rule_update_flips_grade_and_forces_full_recompute(self) -> None:
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        pipe = build_pipeline(db_path=Path(tmpdir.name) / "temp_rule_release.db")

        range_query = "0805 100nF 50V X7R -40~125℃"
        before = pipe.rewrite(range_query, eval_time_utc="2026-05-15T00:00:00Z", request_id="temp-rule-v1")
        self.assertEqual(before.normalized.temp_spec.grade, TempGrade.AUTOMOTIVE_G1)
        self.assertEqual(pipe.ranker.cache_telemetry().invalidations, 0)

        seed_data = json.loads(SEED_FILE.read_text(encoding="utf-8"))
        seed_data["edition_id"] = "lex-temp-zone-v2"
        seed_data["description"] = "Automotive G1 zone rule updated to -40..150C"
        for rule in seed_data["temp_grade_rules"]:
            if rule["grade"] == "AUTOMOTIVE_G1":
                rule["max_c"] = 150
        snap = pipe.releases.publish_from_dict(seed_data, expected_version=1)
        self.assertEqual(snap.edition_version, 2)
        diff = pipe.releases.diff_editions("lex-2026-q1-base", "lex-temp-zone-v2")
        self.assertTrue(diff.temp_grade_rules_changed)

        after = pipe.rewrite(range_query, eval_time_utc="2026-05-15T00:00:00Z", request_id="temp-rule-v2")
        # The updated dictionary zone rule no longer classifies -40..125 as automotive G1.
        self.assertEqual(after.normalized.temp_spec.grade, TempGrade.INDUSTRIAL)
        # M3/M4/M5 all detect the new config_hash and invalidate their edition-bound caches.
        self.assertEqual(pipe.ranker.cache_telemetry().invalidations, 1)
        self.assertEqual(pipe.graph.cache_telemetry().invalidations, 1)
        self.assertEqual(pipe.compliance.cache_telemetry().invalidations, 1)
        self.assertFalse(after.ranking.cache_hit)
        self.assertIsNotNone(after.ranking.confidence_band)


if __name__ == "__main__":
    unittest.main()
