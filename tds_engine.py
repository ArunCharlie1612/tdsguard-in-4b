import json
import re
from typing import Any, Dict, List, Optional, Tuple

PAN_REGEX = re.compile(r"^[A-Z]{3}[ABCFGHLJPT][A-Z][0-9]{4}[A-Z]$")

VALID_CATEGORIES = [
    "contractor_work",
    "commission_brokerage",
    "rent_machinery",
    "rent_property",
    "technical_services",
    "professional_services",
    "director_fees",
    "partner_remuneration",
]

SECTION_MAP = {
    "contractor_work": {
        "old_section": "194C",
        "new_section_ita2025": "393(1)[Table Sl. No. 6(i)]",
        "payment_code_ind": "1023",
        "payment_code_oth": "1024",
        "single_threshold": 30000,
        "agg_threshold": 100000,
        "monthly": False,
        "rate_ind_huf": 1.0,
        "rate_other": 2.0,
    },
    "commission_brokerage": {
        "old_section": "194H",
        "new_section_ita2025": "393(1)[Table Sl. No. 1(ii)]",
        "payment_code": "1006",
        "agg_threshold": 20000,
        "monthly": False,
        "rate_ind_huf": 2.0,
        "rate_other": 2.0,
    },
    "rent_machinery": {
        "old_section": "194I(a)",
        "new_section_ita2025": "393(1)[Table Sl. No. 2(ii)]",
        "payment_code": "1008",
        "monthly_threshold": 50000,
        "monthly": True,
        "rate_ind_huf": 2.0,
        "rate_other": 2.0,
    },
    "rent_property": {
        "old_section": "194I(b)",
        "new_section_ita2025": "393(1)[Table Sl. No. 2(ii)]",
        "payment_code": "1009",
        "monthly_threshold": 50000,
        "monthly": True,
        "rate_ind_huf": 10.0,
        "rate_other": 10.0,
    },
    "technical_services": {
        "old_section": "194J(a)",
        "new_section_ita2025": "393(1)[Table Sl. No. 6(iii)]",
        "payment_code": "1026",
        "agg_threshold": 50000,
        "monthly": False,
        "rate_ind_huf": 2.0,
        "rate_other": 2.0,
    },
    "professional_services": {
        "old_section": "194J(b)",
        "new_section_ita2025": "393(1)[Table Sl. No. 6(iii)]",
        "payment_code": "1027",
        "agg_threshold": 50000,
        "monthly": False,
        "rate_ind_huf": 10.0,
        "rate_other": 10.0,
    },
    "director_fees": {
        "old_section": "194J(b)-Dir",
        "new_section_ita2025": "393(1)[Table Sl. No. 6(iii)]",
        "payment_code": "1028",
        "agg_threshold": 0,
        "monthly": False,
        "rate_ind_huf": 10.0,
        "rate_other": 10.0,
    },
    "partner_remuneration": {
        "old_section": "194T",
        "new_section_ita2025": "393(3)[Table Sl. No. 7]",
        "payment_code": "1067",
        "agg_threshold": 20000,
        "monthly": False,
        "rate_ind_huf": 10.0,
        "rate_other": 10.0,
    },
}

SYSTEM_BLUEPRINT = (
    "You are TDSGuard-IN, an Indian FY 2026-27 accounts-payable extractor for Income-tax Act, 2025 (Section 393). "
    "Return ONLY one valid raw JSON object with NO markdown fences and NO extra text, containing exact keys: "
    "payment_category (one of: contractor_work, commission_brokerage, rent_machinery, rent_property, "
    "technical_services, professional_services, director_fees, partner_remuneration), "
    "pan (exact 10-char uppercase PAN string from text or null if absent), "
    "base_amount_inr (number, strictly excluding GST), "
    "gst_amount_inr (number, 0 if not mentioned), "
    "prior_fy_paid_inr (number, 0 if not mentioned), "
    "ldc_rate_pct (number or null if no Section 197 lower deduction certificate), "
    "evidence_quote (verbatim substring from the input supporting the payment category and amount). "
    "Never invent values not present in the input."
)

REQUIRED_KEYS = {
    "payment_category",
    "pan",
    "base_amount_inr",
    "gst_amount_inr",
    "prior_fy_paid_inr",
    "ldc_rate_pct",
    "evidence_quote",
}


def validate_extraction(obj: Any) -> Tuple[bool, str]:
    if not isinstance(obj, dict):
        return False, "not_dict"
    if set(obj.keys()) != REQUIRED_KEYS:
        return False, f"key_mismatch:{sorted(obj.keys())}"
    if obj["payment_category"] not in SECTION_MAP:
        return False, f"invalid_category:{obj['payment_category']}"
    if obj["pan"] is not None and not isinstance(obj["pan"], str):
        return False, "invalid_pan_type"
    for num_key in ("base_amount_inr", "gst_amount_inr", "prior_fy_paid_inr"):
        if not isinstance(obj[num_key], (int, float)) or isinstance(obj[num_key], bool) or obj[num_key] < 0:
            return False, f"invalid_num:{num_key}"
    if obj["base_amount_inr"] <= 0:
        return False, "non_positive_base"
    if obj["ldc_rate_pct"] is not None:
        if not isinstance(obj["ldc_rate_pct"], (int, float)) or not (0 <= obj["ldc_rate_pct"] <= 20):
            return False, "invalid_ldc"
    if not isinstance(obj["evidence_quote"], str) or len(obj["evidence_quote"].strip()) < 4:
        return False, "missing_evidence"
    return True, "ok"


def grounding_guard(source_text: str, extracted: Dict[str, Any]) -> Tuple[bool, List[str]]:
    issues = []
    norm_src = source_text.replace(",", "")
    pan = extracted.get("pan")
    if pan and pan not in source_text.upper():
        issues.append("hallucinated_pan")
    base_val = extracted["base_amount_inr"]
    base_str = str(int(base_val)) if float(base_val).is_integer() else f"{base_val:.2f}".rstrip("0").rstrip(".")
    if base_str not in norm_src:
        issues.append("ungrounded_base_amount")
    quote = extracted.get("evidence_quote", "").strip()
    if quote and quote.lower() not in source_text.lower():
        issues.append("ungrounded_quote")
    return len(issues) == 0, issues


def compute_tds(extracted: Dict[str, Any]) -> Dict[str, Any]:
    cat = extracted["payment_category"]
    spec = SECTION_MAP[cat]
    pan = extracted.get("pan")
    base_amt = float(extracted["base_amount_inr"])
    gst_amt = float(extracted.get("gst_amount_inr") or 0.0)
    prior_amt = float(extracted.get("prior_fy_paid_inr") or 0.0)
    ldc_rate = extracted.get("ldc_rate_pct")

    flags = []
    if gst_amt > 0:
        flags.append("GST_EXCLUDED_FROM_TDS_BASE")

    pan_clean = pan.strip().upper() if isinstance(pan, str) else None
    pan_valid = bool(pan_clean and PAN_REGEX.match(pan_clean))
    if not pan_clean:
        entity_type = "UNKNOWN"
        flags.append("NO_PAN_206AA_20PCT")
    elif not pan_valid:
        entity_type = "INVALID"
        flags.append("INVALID_PAN_206AA_20PCT")
    else:
        c4 = pan_clean[3]
        entity_type = {"P": "INDIVIDUAL", "H": "HUF", "C": "COMPANY", "F": "FIRM_LLP"}.get(c4, "OTHER")

    if cat == "contractor_work":
        applicable = (base_amt > spec["single_threshold"]) or ((prior_amt + base_amt) > spec["agg_threshold"])
    elif spec["monthly"]:
        applicable = base_amt > spec["monthly_threshold"]
    elif cat == "director_fees":
        applicable = base_amt > 0
    else:
        applicable = (prior_amt + base_amt) > spec["agg_threshold"]

    if not applicable:
        flags.append("BELOW_STATUTORY_THRESHOLD")
        rate = 0.0
    else:
        base_rate = spec["rate_ind_huf"] if entity_type in {"INDIVIDUAL", "HUF"} else spec["rate_other"]
        if not pan_valid:
            rate = max(base_rate, 20.0)
        elif ldc_rate is not None:
            rate = float(ldc_rate)
            flags.append("SEC_197_LOWER_DEDUCTION_CERT")
        else:
            rate = base_rate

    tds_amt = round(base_amt * rate / 100.0, 2)
    net_payable = round((base_amt + gst_amt) - tds_amt, 2)
    code = (
        spec["payment_code_ind"]
        if (cat == "contractor_work" and entity_type in {"INDIVIDUAL", "HUF"})
        else spec.get("payment_code_oth", spec.get("payment_code"))
    )
    return {
        "tds_applicable": applicable,
        "entity_type_from_pan": entity_type,
        "old_section": spec["old_section"],
        "new_section_ita2025": spec["new_section_ita2025"],
        "payment_code": code,
        "tds_rate_pct": rate,
        "tds_amount_inr": tds_amt,
        "net_payable_inr": net_payable,
        "audit_flags": flags,
    }


def parse_model_json(raw_text: str) -> Optional[Dict[str, Any]]:
    text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        return json.loads(text)
    except Exception:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except Exception:
            return None


if __name__ == "__main__":
    sample = {
        "payment_category": "commission_brokerage",
        "pan": "BCHPA7712D",
        "base_amount_inr": 25000,
        "gst_amount_inr": 4500,
        "prior_fy_paid_inr": 0,
        "ldc_rate_pct": None,
        "evidence_quote": "brokerage Rs. 25,000",
    }
    ok, msg = validate_extraction(sample)
    assert ok, msg
    res = compute_tds(sample)
    assert res["tds_rate_pct"] == 2.0 and res["payment_code"] == "1006"
    print("tds_engine.py verified OK:", res)