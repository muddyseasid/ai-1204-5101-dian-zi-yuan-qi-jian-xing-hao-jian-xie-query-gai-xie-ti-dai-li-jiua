"""Canonicalization engine for electronic component packages, SI units, and temperature grades."""

from __future__ import annotations

import re

from ..part_tokenizer.contracts import PartToken, TokenizationResult, TokenKind
from .contracts import (
    ElectricalQuantity,
    NormalizationNote,
    NormalizedPartQuery,
    NormalizerPolicy,
    PackageSpec,
    TempGrade,
    TempRangeSpec,
)

SMD_METRIC_TO_IMPERIAL: dict[str, str] = {
    "0402M": "01005",
    "0603M": "0201",
    "1005M": "0402",
    "1608M": "0603",
    "2012M": "0805",
    "3216M": "1206",
    "3225M": "1210",
    "4532M": "1812",
    "5025M": "2010",
    "6332M": "2512",
}

SMD_IMPERIAL_TO_METRIC: dict[str, str] = {v: k for k, v in SMD_METRIC_TO_IMPERIAL.items()}

DIELECTRIC_ALIASES: dict[str, str] = {
    "NP0": "C0G",
    "NPO": "C0G",
    "C0G": "C0G",
    "X7R": "X7R",
    "X5R": "X5R",
    "X7S": "X7S",
    "X7T": "X7T",
    "X8R": "X8R",
    "Y5V": "Y5V",
    "Z5U": "Z5U",
    "U2J": "U2J",
}

TOLERANCE_CODE_MAP: dict[str, float] = {
    "B": 0.1,
    "C": 0.25,
    "D": 0.5,
    "F": 1.0,
    "G": 2.0,
    "J": 5.0,
    "K": 10.0,
    "M": 20.0,
    "Z": 80.0,
}

CJK_FAMILY_MAP: tuple[tuple[str, str], ...] = (
    ("电容", "CAP"),
    ("电阻", "RES"),
    ("电感", "IND"),
    ("磁珠", "IND"),
    ("运放", "OPAMP"),
    ("放大器", "OPAMP"),
    ("稳压", "LDO"),
    ("逻辑门", "LOGIC"),
    ("单片机", "MCU"),
    ("场效应管", "MOSFET"),
)


def _format_number(val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.4g}"


def normalize_package(raw_token: str) -> PackageSpec | None:
    """Normalize SMD imperial/metric and IC package abbreviations into canonical form."""
    cleaned = re.sub(r"\s+", "", raw_token).upper()
    if cleaned in SMD_METRIC_TO_IMPERIAL:
        imp = SMD_METRIC_TO_IMPERIAL[cleaned]
        return PackageSpec(
            canonical_code=imp,
            package_family="SMD_CHIP",
            imperial_code=imp,
            metric_code=cleaned,
            raw_source=raw_token,
        )
    if cleaned in SMD_IMPERIAL_TO_METRIC:
        met = SMD_IMPERIAL_TO_METRIC[cleaned]
        return PackageSpec(
            canonical_code=cleaned,
            package_family="SMD_CHIP",
            imperial_code=cleaned,
            metric_code=met,
            raw_source=raw_token,
        )

    ic_patterns: tuple[tuple[str, str, str], ...] = (
        (r"^(?:SOP|SOIC|SO)-?(\d+)$", "SOIC", "IC_SMD"),
        (r"^(?:SSOP)-?(\d+)$", "SSOP", "IC_SMD"),
        (r"^(?:TSSOP)-?(\d+)$", "TSSOP", "IC_SMD"),
        (r"^(?:LQFP|QFP)-?(\d+)$", "LQFP", "IC_SMD"),
        (r"^(?:TQFP)-?(\d+)$", "TQFP", "IC_SMD"),
        (r"^(?:QFN|MLF)-?(\d+)$", "QFN", "IC_SMD"),
        (r"^(?:DFN)-?(\d+)$", "DFN", "IC_SMD"),
        (r"^(?:BGA)-?(\d+)$", "BGA", "IC_SMD"),
        (r"^(?:PDIP|DIP)-?(\d+)$", "DIP", "IC_THT"),
    )
    for pattern, prefix, family in ic_patterns:
        match = re.match(pattern, cleaned)
        if match:
            return PackageSpec(
                canonical_code=f"{prefix}-{match.group(1)}",
                package_family=family,
                raw_source=raw_token,
            )

    if re.match(r"^SOT-?23(?:-?(\d+))?$", cleaned):
        pins = re.match(r"^SOT-?23(?:-?(\d+))?$", cleaned).group(1) or "3"
        return PackageSpec(canonical_code=f"SOT-23-{pins}", package_family="SMD_SMALL", raw_source=raw_token)
    if re.match(r"^SOT-?223$", cleaned):
        return PackageSpec(canonical_code="SOT-223", package_family="SMD_POWER", raw_source=raw_token)
    if re.match(r"^TO-?220[A-Z]*$", cleaned):
        return PackageSpec(canonical_code="TO-220", package_family="THT_POWER", raw_source=raw_token)
    return None


def parse_capacitance(text: str, allow_eia: bool = True) -> ElectricalQuantity | None:
    """Parse capacitance units (pF/nF/uF/mF) and 3-digit EIA codes (e.g., 104 -> 100nF)."""
    cleaned = text.strip()
    m = re.match(r"^(\d+(?:\.\d+)?)(p|n|u|m)f$", cleaned, re.IGNORECASE)
    scale = {"p": 1e-12, "n": 1e-9, "u": 1e-6, "m": 1e-3}
    si_val: float | None = None
    if m:
        si_val = float(m.group(1)) * scale[m.group(2).lower()]
    else:
        m_inline = re.match(r"^(\d+)(p|n|u)(\d+)$", cleaned, re.IGNORECASE)
        if m_inline:
            num = float(f"{m_inline.group(1)}.{m_inline.group(3)}")
            si_val = num * scale[m_inline.group(2).lower()]
        elif allow_eia:
            m_eia = re.match(r"^(\d{2})(\d)[A-Z]?$", cleaned.upper())
            if m_eia:
                sig = int(m_eia.group(1))
                exp = int(m_eia.group(2))
                if exp <= 7:
                    si_val = sig * (10 ** exp) * 1e-12
    if si_val is None or si_val <= 0:
        return None
    if si_val >= 1e-6:
        disp = f"{_format_number(si_val * 1e6)}uF"
    elif si_val >= 1e-9:
        disp = f"{_format_number(si_val * 1e9)}nF"
    else:
        disp = f"{_format_number(si_val * 1e12)}pF"
    return ElectricalQuantity(dimension="CAPACITANCE", si_value=si_val, canonical_display=disp, raw_source=text)


def parse_resistance(text: str, allow_eia: bool = True) -> ElectricalQuantity | None:
    """Parse resistor notations (4K7, 4.7k, 4700R, 10mOHM, EIA 472 -> 4.7kOHM)."""
    cleaned = text.strip()
    si_val: float | None = None
    m_mid = re.match(r"^(\d+)([rRkKmM])(\d+)$", cleaned)
    if m_mid:
        base = float(f"{m_mid.group(1)}.{m_mid.group(3)}")
        unit = m_mid.group(2)
        mult = {"r": 1.0, "R": 1.0, "k": 1e3, "K": 1e3, "m": 1e-3, "M": 1e6}[unit]
        si_val = base * mult
    else:
        m_std = re.match(r"^(\d+(?:\.\d+)?)(m|k|M|G)?(?:ohm|r)?$", cleaned, re.IGNORECASE)
        if m_std and (cleaned.lower().endswith(("ohm", "r", "k")) or m_std.group(2)):
            num = float(m_std.group(1))
            prefix = m_std.group(2) or ""
            mult_map = {"": 1.0, "m": 1e-3, "k": 1e3, "K": 1e3, "M": 1e6, "G": 1e9}
            si_val = num * mult_map.get(prefix, 1.0)
        elif allow_eia and re.match(r"^\d{3}$", cleaned):
            sig = int(cleaned[:2])
            exp = int(cleaned[2])
            if exp <= 6:
                si_val = float(sig * (10 ** exp))
    if si_val is None or si_val <= 0:
        return None
    if si_val >= 1e6:
        disp = f"{_format_number(si_val / 1e6)}MOHM"
    elif si_val >= 1e3:
        disp = f"{_format_number(si_val / 1e3)}kOHM"
    elif si_val >= 1.0:
        disp = f"{_format_number(si_val)}OHM"
    else:
        disp = f"{_format_number(si_val * 1e3)}mOHM"
    return ElectricalQuantity(dimension="RESISTANCE", si_value=si_val, canonical_display=disp, raw_source=text)


def parse_inductance(text: str) -> ElectricalQuantity | None:
    """Parse inductor notations (2.2uH, 2R2, 100nH, 10mH)."""
    cleaned = text.strip()
    si_val: float | None = None
    m = re.match(r"^(\d+(?:\.\d+)?)(n|u|m)h$", cleaned, re.IGNORECASE)
    if m:
        scale = {"n": 1e-9, "u": 1e-6, "m": 1e-3}
        si_val = float(m.group(1)) * scale[m.group(2).lower()]
    else:
        m_r = re.match(r"^(\d+)[rR](\d+)h?$", cleaned)
        if m_r:
            si_val = float(f"{m_r.group(1)}.{m_r.group(2)}") * 1e-6
    if si_val is None or si_val <= 0:
        return None
    if si_val >= 1e-3:
        disp = f"{_format_number(si_val * 1e3)}mH"
    elif si_val >= 1e-6:
        disp = f"{_format_number(si_val * 1e6)}uH"
    else:
        disp = f"{_format_number(si_val * 1e9)}nH"
    return ElectricalQuantity(dimension="INDUCTANCE", si_value=si_val, canonical_display=disp, raw_source=text)


def parse_voltage(text: str) -> float | None:
    m = re.match(r"^(\d+(?:\.\d+)?)(m|k)?v$", text.strip(), re.IGNORECASE)
    if not m:
        return None
    val = float(m.group(1))
    prefix = (m.group(2) or "").lower()
    if prefix == "m":
        return val * 1e-3
    if prefix == "k":
        return val * 1e3
    return val


def parse_power(text: str) -> ElectricalQuantity | None:
    """Parse power ratings (2W, 0.5W, 500mW, 1/2W) into SI watts."""
    cleaned = text.strip()
    m_frac = re.match(r"^(\d+)/(\d+)w$", cleaned, re.IGNORECASE)
    if m_frac:
        denominator = float(m_frac.group(2))
        if denominator <= 0:
            return None
        si_val = float(m_frac.group(1)) / denominator
        return ElectricalQuantity(
            dimension="POWER",
            si_value=si_val,
            canonical_display=f"{_format_number(si_val)}W",
            raw_source=text,
        )
    m = re.match(r"^(\d+(?:\.\d+)?)(m)?w$", cleaned, re.IGNORECASE)
    if not m:
        return None
    si_val = float(m.group(1)) * (1e-3 if (m.group(2) or "").lower() == "m" else 1.0)
    if si_val <= 0:
        return None
    if si_val < 1.0:
        disp = f"{_format_number(si_val * 1e3)}mW"
    else:
        disp = f"{_format_number(si_val)}W"
    return ElectricalQuantity(dimension="POWER", si_value=si_val, canonical_display=disp, raw_source=text)


def parse_current(text: str) -> ElectricalQuantity | None:
    """Parse current ratings (500mA, 3A, 10uA) into SI amperes."""
    m = re.match(r"^(\d+(?:\.\d+)?)(u|m)?a$", text.strip(), re.IGNORECASE)
    if not m:
        return None
    prefix = (m.group(2) or "").lower()
    scale = {"": 1.0, "m": 1e-3, "u": 1e-6}[prefix]
    si_val = float(m.group(1)) * scale
    if si_val <= 0:
        return None
    if si_val >= 1.0:
        disp = f"{_format_number(si_val)}A"
    elif si_val >= 1e-3:
        disp = f"{_format_number(si_val * 1e3)}mA"
    else:
        disp = f"{_format_number(si_val * 1e6)}uA"
    return ElectricalQuantity(dimension="CURRENT", si_value=si_val, canonical_display=disp, raw_source=text)


def parse_tolerance(text: str) -> float | None:
    cleaned = text.strip().upper()
    if cleaned in TOLERANCE_CODE_MAP:
        return TOLERANCE_CODE_MAP[cleaned]
    m = re.match(r"^(?:\+-)?(\d+(?:\.\d+)?)%$", cleaned)
    return float(m.group(1)) if m else None


def _normalize_keyword(token_text: str) -> str:
    """Strip separators/case for tolerant keyword comparison (AEC-Q200 ~ AECQ200)."""
    return re.sub(r"[^0-9A-Z一-鿿]", "", token_text.upper())


def _builtin_temp_keyword_match(upper: str, raw_surface: str) -> TempRangeSpec | None:
    if upper in ("AEC-Q200", "AECQ200", "AEC-Q100", "AECQ100", "AUTOMOTIVE") or raw_surface == "车规":
        return TempRangeSpec(TempGrade.AUTOMOTIVE_G1, -40, 125, aec_qualified=True, raw_source=raw_surface)
    if upper == "INDUSTRIAL" or raw_surface == "工业级":
        return TempRangeSpec(TempGrade.INDUSTRIAL, -40, 85, aec_qualified=False, raw_source=raw_surface)
    if upper == "COMMERCIAL" or raw_surface == "商业级":
        return TempRangeSpec(TempGrade.COMMERCIAL, 0, 70, aec_qualified=False, raw_source=raw_surface)
    if upper == "MILITARY" or raw_surface == "军品":
        return TempRangeSpec(TempGrade.MILITARY, -55, 125, aec_qualified=False, raw_source=raw_surface)
    return None


def _grade_from_rule_name(name: str) -> TempGrade:
    try:
        return TempGrade(str(name).strip().upper())
    except ValueError:
        return TempGrade.UNKNOWN


def parse_temp_spec(token: PartToken, rules: Any = None) -> TempRangeSpec | None:
    """Normalize temperature range strings and qualification keywords to TempGrade.

    When edition-scoped ``temp_grade_rules`` are supplied (dictionary-driven automotive
    zone rules), keyword and threshold mapping is resolved from them first; the built-in
    table remains the deterministic fallback for editions without the section.
    """
    upper = token.normalized_text.strip().upper()
    raw = token.raw_surface

    if rules:
        keyword_hit: TempRangeSpec | None = None
        normalized_upper = _normalize_keyword(upper)
        normalized_raw = _normalize_keyword(raw)
        for rule in rules:
            rule_keywords = getattr(rule, "keywords", ()) or ()
            matched_keyword = False
            for kw in rule_keywords:
                kw_norm = _normalize_keyword(str(kw))
                if kw_norm and (kw_norm == normalized_upper or kw_norm == normalized_raw or kw_norm == upper):
                    matched_keyword = True
                    break
            if matched_keyword:
                grade = _grade_from_rule_name(getattr(rule, "grade", "UNKNOWN"))
                keyword_hit = TempRangeSpec(
                    grade=grade,
                    min_c=getattr(rule, "min_c", None),
                    max_c=getattr(rule, "max_c", None),
                    aec_qualified=bool(getattr(rule, "aec_qualified", False)) or grade == TempGrade.AUTOMOTIVE_G1,
                    raw_source=raw,
                )
                break
        if keyword_hit is not None:
            return keyword_hit

    builtin_keyword = _builtin_temp_keyword_match(upper, raw)
    if builtin_keyword is not None:
        return builtin_keyword

    m = re.match(r"^(-?\d{1,3})C?(?:~|-)\+?(\d{1,3})C?$", upper)
    if not m:
        return None
    low, high = int(m.group(1)), int(m.group(2))
    if low > high:
        low, high = high, low

    if rules:
        reached: list[TempRangeSpec] = []
        for rule in rules:
            r_min = getattr(rule, "min_c", None)
            r_max = getattr(rule, "max_c", None)
            if r_min is None or r_max is None:
                continue
            # Threshold semantics: the query envelope must reach the rule's boundary extremes.
            if low <= int(r_min) and high >= int(r_max):
                grade = _grade_from_rule_name(getattr(rule, "grade", "UNKNOWN"))
                reached.append(
                    TempRangeSpec(
                        grade=grade,
                        min_c=low,
                        max_c=high,
                        aec_qualified=bool(getattr(rule, "aec_qualified", False)) or grade == TempGrade.AUTOMOTIVE_G1,
                        raw_source=raw,
                    )
                )
        if reached:
            return max(reached, key=lambda spec: spec.grade.severity_rank)

    if low <= -55 and high >= 125:
        grade = TempGrade.MILITARY
    elif low <= -40 and high >= 125:
        grade = TempGrade.AUTOMOTIVE_G1
    elif low <= -40 and high >= 85:
        grade = TempGrade.INDUSTRIAL
    else:
        grade = TempGrade.COMMERCIAL
    return TempRangeSpec(grade=grade, min_c=low, max_c=high, aec_qualified=False, raw_source=raw)


def normalize_token_result(
    tok_result: TokenizationResult,
    policy: NormalizerPolicy | None = None,
    temp_rules: Any = None,
) -> NormalizedPartQuery:
    """Build a canonical structured BOM query from tokenized segments."""
    cfg = policy or NormalizerPolicy()
    notes: list[NormalizationNote] = []
    family = "GENERIC"
    mpns: list[str] = []
    pkg_spec: PackageSpec | None = None
    quantity: ElectricalQuantity | None = None
    voltage_v: float | None = None
    power_rating: ElectricalQuantity | None = None
    current_rating: ElectricalQuantity | None = None
    tolerance_pct: float | None = None
    dielectric = ""
    temp_spec: TempRangeSpec | None = None

    # Pass 1: infer explicit component family from CJK cues and dielectric tokens first
    for tok in tok_result.tokens:
        if tok.kind == TokenKind.CJK_CATEGORY:
            for cue, fam in CJK_FAMILY_MAP:
                if cue in tok.raw_surface:
                    family = fam
                    notes.append(NormalizationNote("component_family", tok.raw_surface, fam, "cjk_category_map"))
                    break
        elif tok.kind == TokenKind.DIELECTRIC and family == "GENERIC":
            family = "CAP"

    recognized_tokens = 0
    total_content_tokens = 0

    for tok in tok_result.tokens:
        if tok.kind == TokenKind.DELIMITER:
            continue
        total_content_tokens += 1
        norm_t = tok.normalized_text

        if tok.kind == TokenKind.CJK_CATEGORY:
            recognized_tokens += 1
            continue

        if tok.kind == TokenKind.PACKAGE:
            parsed_pkg = normalize_package(norm_t)
            if parsed_pkg is not None:
                pkg_spec = parsed_pkg
                recognized_tokens += 1
                notes.append(NormalizationNote("package", tok.raw_surface, parsed_pkg.canonical_code, "package_alias"))
                continue

        if tok.kind == TokenKind.DIELECTRIC:
            canon_diel = DIELECTRIC_ALIASES.get(norm_t.upper(), norm_t.upper())
            dielectric = canon_diel
            if family == "GENERIC":
                family = "CAP"
            recognized_tokens += 1
            notes.append(NormalizationNote("dielectric", tok.raw_surface, canon_diel, "dielectric_alias"))
            continue

        if tok.kind == TokenKind.VOLTAGE:
            parsed_v = parse_voltage(norm_t)
            if parsed_v is not None:
                voltage_v = parsed_v
                recognized_tokens += 1
                notes.append(NormalizationNote("voltage_v", tok.raw_surface, f"{_format_number(parsed_v)}V", "voltage_si"))
                continue

        if tok.kind == TokenKind.POWER:
            parsed_power = parse_power(norm_t)
            if parsed_power is not None:
                power_rating = parsed_power
                recognized_tokens += 1
                notes.append(
                    NormalizationNote(
                        "power_rating", tok.raw_surface, f"{_format_number(parsed_power.si_value)}W", "power_si"
                    )
                )
                continue

        if tok.kind == TokenKind.CURRENT:
            parsed_current = parse_current(norm_t)
            if parsed_current is not None:
                current_rating = parsed_current
                recognized_tokens += 1
                notes.append(
                    NormalizationNote(
                        "current_rating", tok.raw_surface, f"{_format_number(parsed_current.si_value)}A", "current_si"
                    )
                )
                continue

        if tok.kind == TokenKind.TOLERANCE:
            parsed_tol = parse_tolerance(norm_t)
            if parsed_tol is not None:
                tolerance_pct = parsed_tol
                recognized_tokens += 1
                notes.append(NormalizationNote("tolerance_pct", tok.raw_surface, f"{_format_number(parsed_tol)}%", "tolerance_code"))
                continue

        if tok.kind in (TokenKind.TEMP_RANGE, TokenKind.TEMP_GRADE):
            parsed_temp = parse_temp_spec(tok, temp_rules)
            if parsed_temp is not None:
                if temp_spec is None or parsed_temp.grade.severity_rank > temp_spec.grade.severity_rank:
                    temp_spec = parsed_temp
                recognized_tokens += 1
                notes.append(NormalizationNote("temp_grade", tok.raw_surface, parsed_temp.grade.value, "temp_envelope"))
                continue

        if tok.kind == TokenKind.INDUCTANCE or (family == "IND" and re.match(r"^\d+[rR]\d+$", norm_t)):
            parsed_ind = parse_inductance(norm_t)
            if parsed_ind is not None:
                quantity = parsed_ind
                family = "IND"
                recognized_tokens += 1
                notes.append(NormalizationNote("primary_quantity", tok.raw_surface, parsed_ind.canonical_display, "inductance_si"))
                continue

        if tok.kind == TokenKind.CAPACITANCE or (
            family == "CAP" and cfg.infer_eia_three_digit_codes and re.match(r"^\d{3}[A-Z]$", norm_t.upper())
        ):
            parsed_cap = parse_capacitance(norm_t, allow_eia=cfg.infer_eia_three_digit_codes)
            if parsed_cap is not None:
                quantity = parsed_cap
                family = "CAP"
                if re.match(r"^\d{3}[A-Z]$", norm_t.upper()) and tolerance_pct is None:
                    letter = norm_t.upper()[-1]
                    if letter in TOLERANCE_CODE_MAP:
                        tolerance_pct = TOLERANCE_CODE_MAP[letter]
                        notes.append(NormalizationNote("tolerance_pct", letter, f"{_format_number(tolerance_pct)}%", "eia_suffix_tol"))
                recognized_tokens += 1
                notes.append(NormalizationNote("primary_quantity", tok.raw_surface, parsed_cap.canonical_display, "capacitance_si"))
                continue

        if tok.kind == TokenKind.RESISTANCE:
            parsed_res = parse_resistance(norm_t, allow_eia=cfg.infer_eia_three_digit_codes)
            if parsed_res is not None:
                quantity = parsed_res
                family = "RES"
                recognized_tokens += 1
                notes.append(NormalizationNote("primary_quantity", tok.raw_surface, parsed_res.canonical_display, "resistance_si"))
                continue

        if tok.kind == TokenKind.MPN_CORE:
            upper_mpn = norm_t.upper()
            if upper_mpn not in mpns:
                mpns.append(upper_mpn)
            recognized_tokens += 1
            notes.append(NormalizationNote("mpn_candidate", tok.raw_surface, upper_mpn, "mpn_canonical"))
            continue

    canonical_key = _build_canonical_spec_key(
        family=family,
        pkg_spec=pkg_spec,
        quantity=quantity,
        voltage_v=voltage_v,
        tolerance_pct=tolerance_pct,
        dielectric=dielectric,
    )

    lookup_seeds: list[str] = []
    for mpn in mpns:
        if mpn not in lookup_seeds:
            lookup_seeds.append(mpn)
    if canonical_key and canonical_key not in lookup_seeds:
        lookup_seeds.append(canonical_key)

    coverage = (recognized_tokens / total_content_tokens) if total_content_tokens > 0 else 0.0

    return NormalizedPartQuery(
        raw_query=tok_result.raw_query,
        component_family=family,
        mpn_candidates=tuple(mpns),
        package_spec=pkg_spec,
        primary_quantity=quantity,
        voltage_v=voltage_v,
        power_rating=power_rating,
        current_rating=current_rating,
        tolerance_pct=tolerance_pct,
        dielectric=dielectric,
        temp_spec=temp_spec,
        canonical_spec_key=canonical_key,
        lookup_seeds=tuple(lookup_seeds),
        token_coverage_ratio=coverage,
        notes=tuple(notes),
    )


def _build_canonical_spec_key(
    family: str,
    pkg_spec: PackageSpec | None,
    quantity: ElectricalQuantity | None,
    voltage_v: float | None,
    tolerance_pct: float | None,
    dielectric: str,
) -> str:
    """Assemble deterministic spec key matching lexicon seed spec nodes."""
    if family == "CAP" and pkg_spec and quantity:
        parts = ["CAP", pkg_spec.canonical_code, quantity.canonical_display]
        if voltage_v is not None:
            parts.append(f"{_format_number(voltage_v)}V")
        if dielectric:
            parts.append(dielectric)
        return ":".join(parts)
    if family == "RES" and pkg_spec and quantity:
        parts = ["RES", pkg_spec.canonical_code, quantity.canonical_display]
        if tolerance_pct is not None:
            parts.append(f"{_format_number(tolerance_pct)}%")
        return ":".join(parts)
    if family == "IND" and pkg_spec and quantity:
        return ":".join(["IND", pkg_spec.canonical_code, quantity.canonical_display])
    return ""
