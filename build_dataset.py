import json
import os
import random
from typing import Tuple

from tds_engine import SYSTEM_BLUEPRINT, VALID_CATEGORIES, compute_tds, grounding_guard, validate_extraction

os.makedirs("data", exist_ok=True)

TRAIN_VENDORS = [
    ("Shree Ganesh Fabrication Works", "P"), ("Ramesh Electrical Contractors", "P"),
    ("Apex Civil Infra Pvt Ltd", "C"), ("Kalyani Logistics & Labour LLP", "F"),
    ("Mehta & Associates Chartered Accountants", "F"), ("Advocate Priya Deshmukh", "P"),
    ("CloudScale DevOps Solutions Pvt Ltd", "C"), ("Nikhil Kulkarni Tech Labs", "P"),
    ("Saffron Real Estate Brokers", "F"), ("Vikas Malhotra Agency", "P"),
    ("Bharat Crane & DG Rentals Pvt Ltd", "C"), ("Surya Industrial Equipments", "F"),
    ("Orion Commercial Spaces Pvt Ltd", "C"), ("Anjali Joshi Properties", "P"),
    ("Dr. Sanjay Verma (Independent Director)", "P"), ("Sunita Rao (Non-Exec Director)", "P"),
    ("Kiran Shah (Working Partner)", "P"), ("Deepak Nair (Managing Partner)", "P"),
]

HOLDOUT_VENDORS = [
    ("Deccan Steel Works & Erectors", "F"), ("Suresh Patil Housekeeping", "P"),
    ("Navbharat Buildtech Ltd", "C"), ("Vanguard Legal Chambers LLP", "F"),
    ("CA Rohini Gokhale", "P"), ("TensorGrid Cloud Systems Pvt Ltd", "C"),
    ("Aarav Joshi API Integrations", "P"), ("Meridian Channel Sales Advisors", "F"),
    ("Zenith Forklift Leasing Corp", "C"), ("Pinnacle Tech Park Towers Ltd", "C"),
    ("Kavita Menon (Board Director)", "P"), ("Prashant Iyer (Designated Partner)", "P"),
]

TRAIN_DESCRIPTIONS = {
    "contractor_work": [
        "annual office housekeeping and security manpower supply",
        "factory warehouse painting and civil repair contract",
        "printing and packaging job-work supply as per PO",
        "catering and canteen labour contract for Pune plant",
    ],
    "commission_brokerage": [
        "sales commission on Q2 B2B distributor onboarding",
        "brokerage fee for closing commercial client deal",
        "channel partner referral commission payout",
    ],
    "rent_machinery": [
        "monthly hire charges for 125 kVA DG set and crane",
        "monthly equipment lease for CNC lathe machinery",
        "server rack and industrial chiller rental for August",
    ],
    "rent_property": [
        "monthly office premises rent for 4th floor Andheri suite",
        "godown and warehouse building rent for September",
        "furnished co-working cabin and fittings rent for October",
    ],
    "technical_services": [
        "AWS cloud infrastructure tuning and DevOps support",
        "API security patching and backend performance testing",
        "data pipeline automation and software maintenance fee",
    ],
    "professional_services": [
        "statutory audit and GST reconciliation advisory fee",
        "corporate legal drafting and NCLT consultation charges",
        "architectural structural design consultancy invoice",
    ],
    "director_fees": [
        "board meeting sitting fees for Q2 audit committee",
        "independent director sitting remuneration for AGM",
    ],
    "partner_remuneration": [
        "monthly working partner salary and remuneration",
        "partner interest on capital and performance bonus",
    ],
}

HOLDOUT_DESCRIPTIONS = {
    "contractor_work": [
        "sub-contracted HVAC ducting and labour fabrication work",
        "facility plumbing maintenance and contract staffing",
    ],
    "commission_brokerage": [
        "deal sourcing brokerage on enterprise SaaS subscription",
        "agent commission for closing regional dealership",
    ],
    "rent_machinery": [
        "monthly forklift and hydraulic lift equipment rental",
        "plant generator set hire charges for November",
    ],
    "rent_property": [
        "monthly commercial showroom and building lease rent",
        "corporate headquarters office space rent for December",
    ],
    "technical_services": [
        "Kubernetes cluster troubleshooting and call-centre IVR setup",
        "ERP database migration and technical engineering support",
    ],
    "professional_services": [
        "trademark litigation representation and legal opinion fee",
        "internal financial controls audit and CA certification fee",
    ],
    "director_fees": [
        "non-executive director board attendance sitting fee",
    ],
    "partner_remuneration": [
        "firm partner monthly remuneration credited to partner account",
    ],
}


def make_pan(rng: random.Random, entity_char: str, invalid: bool = False) -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    p1 = "".join(rng.choices(letters, k=3))
    p5 = rng.choice(letters)
    digits = "".join(rng.choices("0123456789", k=4))
    last = rng.choice(letters)
    if invalid:
        return f"{p1}Z{p5}{digits[:3]}{last}"  # wrong 4th char + 9 chars
    return f"{p1}{entity_char}{p5}{digits}{last}"


def format_inr(n: int, comma: bool = True) -> str:
    return f"{n:,}" if comma else str(n)


def sample_amount(rng: random.Random, cat: str) -> Tuple[int, int]:
    # Carefully spans below-threshold, boundary, and above-threshold cases
    if cat == "contractor_work":
        mode = rng.choice(["single_high", "single_low_agg_high", "both_low"])
        if mode == "single_high":
            return rng.choice([32000, 45000, 75000, 120000]), rng.choice([0, 20000])
        if mode == "single_low_agg_high":
            return rng.choice([22000, 25000, 28000]), rng.choice([80000, 90000])
        return rng.choice([12000, 18000, 29000]), rng.choice([0, 35000])
    if cat in {"commission_brokerage", "partner_remuneration"}:
        mode = rng.choice(["below", "above", "agg_above"])
        if mode == "below":
            return rng.choice([8000, 15000, 19500]), 0
        if mode == "above":
            return rng.choice([22000, 35000, 60000]), rng.choice([0, 10000])
        return rng.choice([12000, 14000]), rng.choice([12000, 15000])
    if cat in {"rent_machinery", "rent_property"}:
        return rng.choice([35000, 48000, 52000, 65000, 95000, 140000]), 0
    if cat in {"technical_services", "professional_services"}:
        mode = rng.choice(["old_30k_trap", "above", "agg_above"])
        if mode == "old_30k_trap":
            return rng.choice([35000, 40000, 48000]), 0  # traps models using outdated 30k limit!
        if mode == "above":
            return rng.choice([55000, 85000, 150000]), rng.choice([0, 20000])
        return rng.choice([25000, 30000]), rng.choice([30000, 40000])
    # director_fees (zero threshold)
    return rng.choice([10000, 15000, 25000, 50000]), 0


def generate_record(rng: random.Random, cat: str, is_holdout: bool, idx: int) -> dict:
    vendors = HOLDOUT_VENDORS if is_holdout else TRAIN_VENDORS
    descs = HOLDOUT_DESCRIPTIONS[cat] if is_holdout else TRAIN_DESCRIPTIONS[cat]
    # Pick entity type matching category realism
    if cat == "director_fees":
        cand = [v for v in vendors if "Director" in v[0]]
    elif cat == "partner_remuneration":
        cand = [v for v in vendors if "Partner" in v[0]]
    else:
        cand = [v for v in vendors if "Director" not in v[0] and "Partner" not in v[0]]
    vendor_name, entity_char = rng.choice(cand)
    desc = rng.choice(descs)
    base_amt, prior_amt = sample_amount(rng, cat)
    has_gst = rng.random() < (0.7 if cat not in {"director_fees", "partner_remuneration"} else 0.15)
    gst_amt = int(round(base_amt * 0.18)) if has_gst else 0

    pan_mode = rng.choices(["valid", "missing", "invalid"], weights=[0.78, 0.14, 0.08])[0]
    pan_val = None if pan_mode == "missing" else make_pan(rng, entity_char, invalid=(pan_mode == "invalid"))
    ldc_rate = rng.choice([0.5, 1.0, 2.0]) if (pan_mode == "valid" and rng.random() < 0.08) else None

    amt_txt = format_inr(base_amt, comma=rng.random() < 0.7)
    gst_txt = format_inr(gst_amt, comma=True)
    tot_txt = format_inr(base_amt + gst_amt, comma=True)
    prior_txt = format_inr(prior_amt, comma=True)

    evidence = f"{desc} for Rs. {amt_txt}"
    pan_line = f"PAN: {pan_val}" if pan_val else "PAN: Not submitted by vendor"
    gst_line = f"IGST/CGST+SGST (18%): Rs. {gst_txt} | Gross Total: Rs. {tot_txt}" if gst_amt > 0 else f"Tax: Nil | Total Payable: Rs. {amt_txt}"
    prior_line = f"Prior FY 2026-27 payments to this payee: Rs. {prior_txt}." if prior_amt > 0 else ""
    ldc_line = f"Lower Deduction Certificate u/s 197 attached at {ldc_rate}%." if ldc_rate is not None else ""

    if not is_holdout:
        style = rng.choice(["invoice", "email", "hinglish"])
        if style == "invoice":
            doc = (
                f"TAX INVOICE #INV-26-{1000+idx}\nVendor: {vendor_name}\n{pan_line}\n"
                f"Particulars: {evidence}\n{gst_line}\n{prior_line} {ldc_line}"
            ).strip()
        elif style == "email":
            doc = (
                f"From: Accounts Desk\nSubject: FY 2026-27 Payment Approval - {vendor_name}\n"
                f"Please process {evidence}. {gst_line}. {pan_line}. {prior_line} {ldc_line}"
            ).strip()
        else:
            doc = (
                f"AP Note: Bhai {vendor_name} ka bill clear karna hai — {evidence}. "
                f"{gst_line}. {pan_line}. {prior_line} {ldc_line}"
            ).strip()
    else:
        # Strictly unseen document templates for honest holdout evaluation
        style = rng.choice(["erp_voucher", "whatsapp_ap"])
        if style == "erp_voucher":
            doc = (
                f"[SAP-AP VOUCHER FY26-27 | REF #{5000+idx}] Payee={vendor_name} | {pan_line} | "
                f"LineItem='{evidence}' | {gst_line} | {prior_line} {ldc_line}"
            ).strip()
        else:
            doc = (
                f"Finance Audit Queue: Verify TDS u/s 393 for {vendor_name} ({pan_line}). "
                f"Bill covers {evidence}. {gst_line}. {prior_line} {ldc_line}"
            ).strip()

    gold = {
        "payment_category": cat,
        "pan": pan_val,
        "base_amount_inr": base_amt,
        "gst_amount_inr": gst_amt,
        "prior_fy_paid_inr": prior_amt,
        "ldc_rate_pct": ldc_rate,
        "evidence_quote": evidence,
    }
    ok, err = validate_extraction(gold)
    assert ok, err
    g_ok, g_issues = grounding_guard(doc, gold)
    assert g_ok, g_issues

    return {
        "id": f"{'eval' if is_holdout else 'train'}_{idx:04d}",
        "prompt": f"{SYSTEM_BLUEPRINT}\n\nDocument:\n{doc}",
        "completion": json.dumps(gold, ensure_ascii=False),
        "raw_doc": doc,
        "gold_json": gold,
        "gold_tds": compute_tds(gold),
    }


def main():
    rng_train = random.Random(20261217)
    rng_eval = random.Random(99999999)

    train_rows = []
    for i in range(1200):
        cat = VALID_CATEGORIES[i % len(VALID_CATEGORIES)]
        train_rows.append(generate_record(rng_train, cat, is_holdout=False, idx=i))
    rng_train.shuffle(train_rows)

    eval_rows = []
    for i in range(200):
        cat = VALID_CATEGORIES[i % len(VALID_CATEGORIES)]
        eval_rows.append(generate_record(rng_eval, cat, is_holdout=True, idx=i))
    rng_eval.shuffle(eval_rows)

    with open("data/seeds_train.jsonl", "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps({"prompt": r["prompt"], "completion": r["completion"]}, ensure_ascii=False) + "\n")

    # Compact 200-row balanced subset for ultra-low-credit Adaption Adaptive Data + Expand
    with open("data/seeds_adapt_200.jsonl", "w", encoding="utf-8") as f:
        for r in train_rows[:200]:
            f.write(json.dumps({"prompt": r["prompt"], "completion": r["completion"]}, ensure_ascii=False) + "\n")

    # Frozen unseen holdout (NEVER upload to Adaption!)
    with open("data/holdout_eval.jsonl", "w", encoding="utf-8") as f:
        for r in eval_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("Generated: data/seeds_train.jsonl (1200), data/seeds_adapt_200.jsonl (200), data/holdout_eval.jsonl (200)")


if __name__ == "__main__":
    main()