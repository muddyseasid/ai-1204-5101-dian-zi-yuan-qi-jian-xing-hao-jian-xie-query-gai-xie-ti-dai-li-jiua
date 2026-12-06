"""Service facade for temperature-scaled candidate ranking, calibration, and OOD assessment."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
from typing import Sequence

from ..core.wal_registry import canonical_sha256
from ..eol_compliance_gate.contracts import ComplianceEvaluationResult
from ..lexicon_release_ctrl.contracts import EditionSnapshot
from ..package_normalizer.contracts import NormalizedPartQuery
from .calibration import fit_temperature_scaling, rank_and_assess_ood, stable_softmax
from .contracts import (
    CalibrationMetrics,
    RankerCacheTelemetry,
    RankerConfig,
    RankingResult,
)


class TempGradeRankerService:
    """Applies edition-scoped temperature scaling and OOD rejection to compliant BOM candidates.

    Ranking outputs and their confidence bands are cached under ``(edition_id, config_hash,
    query/candidate signature)``. A dictionary release that changes the config hash (including
    automotive temperature-zone rules or ranker policy) flushes the cache and bumps
    ``invalidations`` so ranking and confidence bands are recomputed rather than served stale.
    """

    def __init__(self, config: RankerConfig | None = None, cache_max_entries: int = 256) -> None:
        self._base_config = config or RankerConfig()
        self._cache_max_entries = max(8, int(cache_max_entries))
        self._cache: OrderedDict[tuple[str, str, str], RankingResult] = OrderedDict()
        self._bound_edition_id: str = ""
        self._bound_config_hash: str = ""
        self._hits = 0
        self._misses = 0
        self._invalidations = 0

    @property
    def config(self) -> RankerConfig:
        return self._base_config

    def _effective_config(self, edition: EditionSnapshot | None) -> RankerConfig:
        if edition is None:
            return self._base_config
        pol = edition.payload.ranker_policy
        return replace(
            self._base_config,
            temperature=pol.temperature,
            min_raw_logit=pol.min_raw_logit,
            max_free_energy=pol.max_free_energy,
            min_token_coverage=pol.min_token_coverage,
            min_accept_probability=pol.min_accept_probability,
        )

    def _ensure_bound(self, edition: EditionSnapshot | None) -> None:
        if edition is None:
            return
        if (
            self._bound_edition_id != edition.edition_id
            or self._bound_config_hash != edition.config_hash
        ):
            if self._bound_config_hash:
                self._invalidations += 1
            self._cache.clear()
            self._bound_edition_id = edition.edition_id
            self._bound_config_hash = edition.config_hash

    def _cache_signature(
        self,
        cfg: RankerConfig,
        query: NormalizedPartQuery,
        compliance_result: ComplianceEvaluationResult,
    ) -> str:
        candidate_sig = [
            f"{item.candidate.part_code}|{item.candidate.cumulative_weight:.6f}|{item.candidate.best_depth}|"
            f"{item.candidate.temp_grade}|{item.candidate.package}|{item.candidate.voltage_v:.6g}|"
            f"{item.candidate.power_w:.6g}|{item.candidate.current_a:.6g}|{item.status.value}|"
            f"{','.join(item.candidate.relaxed_dimensions)}"
            for item in compliance_result.passed_candidates
        ]
        payload = {
            "cfg": cfg.to_dict() if hasattr(cfg, "to_dict") else vars(cfg),
            "query": {
                "family": query.component_family,
                "seeds": list(query.lookup_seeds),
                "pkg": query.package_spec.canonical_code if query.package_spec else "",
                "qty_dim": query.primary_quantity.dimension if query.primary_quantity else "",
                "qty_si": query.primary_quantity.si_value if query.primary_quantity else None,
                "voltage": query.voltage_v,
                "power": query.power_rating.si_value if query.power_rating else None,
                "current": query.current_rating.si_value if query.current_rating else None,
                "tol": query.tolerance_pct,
                "diel": query.dielectric,
                "temp_grade": query.temp_spec.grade.value if query.temp_spec else "UNKNOWN",
                "coverage": query.token_coverage_ratio,
            },
            "candidates": candidate_sig,
        }
        return canonical_sha256(payload)

    def rank(
        self,
        compliance_result: ComplianceEvaluationResult,
        query: NormalizedPartQuery,
        edition: EditionSnapshot | None = None,
    ) -> RankingResult:
        """Rank compliant candidates under the active edition's calibration policy."""
        self._ensure_bound(edition)
        cfg = self._effective_config(edition)
        edition_id = edition.edition_id if edition is not None else "-"
        config_hash = edition.config_hash if edition is not None else "-"
        cache_key = (edition_id, config_hash, self._cache_signature(cfg, query, compliance_result))

        cached = self._cache.get(cache_key)
        if cached is not None:
            self._cache.move_to_end(cache_key)
            self._hits += 1
            return replace(cached, cache_hit=True)

        self._misses += 1
        result = rank_and_assess_ood(
            evaluated=compliance_result.passed_candidates,
            query=query,
            config=cfg,
        )
        self._cache[cache_key] = result
        if len(self._cache) > self._cache_max_entries:
            self._cache.popitem(last=False)
        return result

    def cache_telemetry(self) -> RankerCacheTelemetry:
        """Return edition-bound ranker cache hit/miss/invalidation counters."""
        return RankerCacheTelemetry(
            bound_edition_id=self._bound_edition_id,
            bound_config_hash=self._bound_config_hash,
            hits=self._hits,
            misses=self._misses,
            invalidations=self._invalidations,
            entries=len(self._cache),
        )

    def calibrate_temperature(
        self,
        logits_batch: Sequence[Sequence[float]],
        labels: Sequence[int],
    ) -> CalibrationMetrics:
        """Fit optimal post-hoc temperature on labeled validation logits."""
        return fit_temperature_scaling(
            logits_batch=logits_batch,
            labels=labels,
            min_t=self._base_config.min_temperature,
            max_t=self._base_config.max_temperature,
        )

    def softmax_probabilities(self, logits: Sequence[float], temperature: float | None = None) -> list[float]:
        """Expose numerically stable temperature-scaled softmax for diagnostics and API callers."""
        t = self._base_config.temperature if temperature is None else temperature
        return stable_softmax(logits, temperature=t)
