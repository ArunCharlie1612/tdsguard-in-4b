"""Credit-safe, resumable Adaption pipeline. Every step that spends credits asks for confirmation.

    python adaption_pipeline.py estimate [--similar-rows 600]          free: upload 200 seed rows, print credit quote
    python adaption_pipeline.py expand   [--similar-rows 600]          SPENDS CREDITS once; re-running resumes (never re-charges)
    python adaption_pipeline.py gate                                   free, local: quality gate -> data/final_verified_sft.jsonl
    python adaption_pipeline.py train    [--model M] [--voucher CODE]  upload final set + launch AutoScientist
    python adaption_pipeline.py wait     [RUN_ID]                      show progress, then download best-checkpoint/
    python adaption_pipeline.py go                                     train + wait in one step (asks for the key, then YES)

Requires ADAPTION_API_KEY in the environment.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import time
from collections import Counter

from tds_engine import SYSTEM_BLUEPRINT, grounding_guard, parse_model_json, validate_extraction

SEED_FILE = "data/seeds_adapt_200.jsonl"
SEED_ROWS = 200
TRAIN_SEEDS = "data/seeds_train.jsonl"
HOLDOUT_FILE = "data/holdout_eval.jsonl"
EXPANDED_FILE = "data/adaption_expanded.jsonl"
FINAL_FILE = "data/final_verified_sft.jsonl"
STATE_FILE = "data/adaption_state.json"
CHECKPOINT_TGZ = "best-checkpoint.tgz"
CHECKPOINT_DIR = "best-checkpoint"
COLUMN_MAPPING = {"prompt": "prompt", "completion": "completion"}
# Prompt rephrasing is off so exact INR amounts and PANs are never altered.
RECIPES = {"recipes": {"prompt_rephrase": False}}
BRAND = {"blueprint": SYSTEM_BLUEPRINT}
POLL_SECONDS = 20
# The server reports more statuses than the SDK's type lists (e.g. 'ready', 'awaiting_column_selection').
DONE_STATUSES = {"succeeded", "ready", "completed"}
FAILED_STATUSES = {"failed", "error", "cancelled"}
NEEDS_INPUT_STATUSES = {"awaiting_input", "awaiting_column_selection"}

PAN_LIKE = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
LDC_MENTION = re.compile(r"\bldc\b|lower deduction|section 197|u/s 197|197 cert", re.IGNORECASE)


def get_client():
    if not os.environ.get("ADAPTION_API_KEY") and sys.stdin.isatty():
        import getpass

        os.environ["ADAPTION_API_KEY"] = getpass.getpass("Paste your Adaption API key (input is hidden): ").strip()
    if not os.environ.get("ADAPTION_API_KEY"):
        raise SystemExit(
            "ADAPTION_API_KEY is not set.\n"
            "Create one in the Adaption app (Settings -> API keys), then in THIS terminal run:\n"
            '  export ADAPTION_API_KEY="pt_live_..."'
        )
    from adaption import Adaption

    return Adaption()


def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_state(**kw) -> None:
    st = load_state()
    st.update(kw)
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(st, f, indent=2)


def sha256_file(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def confirm(question: str, yes: bool) -> bool:
    return yes or input(f"{question} Type YES to continue: ").strip() == "YES"


def wait_ingestion(client, dataset_id: str, accept=DONE_STATUSES, timeout: int = 900) -> int:
    """Wait until the uploaded dataset reaches an accepted status and reports a row count."""
    start, last = time.time(), None
    while time.time() - start < timeout:
        st = client.datasets.get_status(dataset_id)
        if st.status in FAILED_STATUSES:
            raise RuntimeError(f"Ingestion failed: {st.error_data}")
        if st.row_count is not None and st.status in accept:
            print(f"Dataset {dataset_id} ready (status '{st.status}') with {st.row_count} rows.")
            return st.row_count
        if st.status != last:
            print(f"  waiting for dataset: status={st.status} rows={st.row_count}")
            last = st.status
        time.sleep(min(5, POLL_SECONDS))
    raise TimeoutError(f"Dataset {dataset_id} did not reach {sorted(accept)} within {timeout}s (last status: {last}).")


def wait_dataset(client, dataset_id: str, min_rows=None, timeout: int = 3600):
    """Poll until the dataset run finishes.

    A just-launched run can briefly still report the previous finished state, so success only counts
    once the run was seen active, the row count grew past min_rows, or two minutes have passed.
    """
    start = time.time()
    seen_active = False
    while True:
        st = client.datasets.get_status(dataset_id)
        elapsed = time.time() - start
        if st.status in FAILED_STATUSES:
            raise RuntimeError(f"Dataset run failed: {st.error_data}")
        if st.status not in DONE_STATUSES and st.status not in NEEDS_INPUT_STATUSES:
            seen_active = True
        grew = min_rows is None or (st.row_count or 0) >= min_rows
        if st.status in DONE_STATUSES and (seen_active or grew or elapsed > 120):
            return st
        if st.status in NEEDS_INPUT_STATUSES and elapsed > 300:
            raise RuntimeError(f"Dataset still shows '{st.status}' after 5 minutes. If the Adaption app shows the run "
                               "in progress, re-run this same command later to resume (no extra charge).")
        if elapsed > timeout:
            raise TimeoutError(f"Dataset {dataset_id} still not finished after {timeout}s.")
        pct = st.progress.percent if st.progress else None
        print(f"  [{int(elapsed) // 60:02d}:{int(elapsed) % 60:02d}] status={st.status} progress={pct}% rows={st.row_count}")
        time.sleep(POLL_SECONDS)


def upload_for_training(client, path: str) -> str:
    """Upload so AutoScientist can train on the file as-is.

    The server calls this mode 'passthrough' (the SDK still documents it as 'raw'), so try both spellings.
    """
    import adaption

    attempts = [("raw", COLUMN_MAPPING), ("passthrough", COLUMN_MAPPING), ("passthrough", None)]
    last_error = None
    for mode, mapping in attempts:
        kwargs = {"processing_mode": mode}
        if mapping:
            kwargs["column_mapping"] = mapping
        try:
            return client.datasets.upload_file(path, **kwargs).dataset_id
        except adaption.APIStatusError as e:
            print(f"  upload with processing_mode={mode!r}{' + column_mapping' if mapping else ''} rejected: {e.message}")
            last_error = e
    raise last_error


def upload_cached(client, path: str, key: str, for_training: bool = False) -> str:
    """Upload path once; reuse the dataset while the file content is unchanged."""
    st = load_state()
    sha = sha256_file(path)
    if st.get(f"{key}_id") and st.get(f"{key}_sha") == sha:
        return st[f"{key}_id"]
    print(f"Uploading {path} ...")
    if for_training:
        ds_id = upload_for_training(client, path)
        try:
            wait_ingestion(client, ds_id, accept=DONE_STATUSES, timeout=300)
        except TimeoutError as e:
            raise SystemExit(
                f"{e}\nThe file IS uploaded (dataset {ds_id}). Finish in the Adaption app: Data & AutoScientist Runs -> "
                "that dataset -> Configure (prompt -> prompt, completion -> completion, no adaptation), then AutoScientist -> "
                "Configure (Qwen3.5-2B, domain/diversity expansion 0, 2 iterations) -> Launch. "
                "Afterwards run: python adaption_pipeline.py wait RUN_ID")
    else:
        ds_id = client.datasets.upload_file(path).dataset_id
        wait_ingestion(client, ds_id, accept=DONE_STATUSES | NEEDS_INPUT_STATUSES)
    save_state(**{f"{key}_id": ds_id, f"{key}_sha": sha})
    return ds_id


def adapt_kwargs(similar_rows: int) -> dict:
    kw = dict(column_mapping=COLUMN_MAPPING, recipe_specification=RECIPES, brand_controls=BRAND)
    if similar_rows > 0:
        kw["expand"] = {"similar_rows": similar_rows}
    return kw


def cmd_estimate(similar_rows: int) -> None:
    client = get_client()
    ds_id = upload_cached(client, SEED_FILE, "seed_dataset")
    est = client.datasets.adapt(ds_id, estimate=True, **adapt_kwargs(similar_rows))
    print(f"\n[ESTIMATE] Adaptive Data + Blueprint + Expand(+{similar_rows}): "
          f"{est.estimated_credits_consumed} credits, ~{est.estimated_minutes} min")
    print("Compare with your credit balance in the Adaption app. Nothing has been charged.")
    print("If it is too high, re-run with a smaller --similar-rows (e.g. 300).")


def finish_expand(client, out_id: str, similar_rows: int) -> None:
    print(f"Waiting for dataset {out_id}; leave this terminal open (it is safe to Ctrl-C and re-run later) ...")
    wait_dataset(client, out_id, min_rows=SEED_ROWS + 1 if similar_rows > 0 else None)
    client.datasets.download(out_id, file_format="jsonl").write_to_file(EXPANDED_FILE)
    with open(EXPANDED_FILE, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    print(f"Saved {EXPANDED_FILE}: {len(rows)} rows; columns: {sorted(rows[0]) if rows else []}")
    if similar_rows > 0 and len(rows) <= SEED_ROWS:
        print("WARNING: the download has no extra rows. Wait a minute and re-run this command to download again.")
    print(f"Open dataset {out_id} in Adaption Visualize now (charts for the LinkedIn post).")
    print("Next: python adaption_pipeline.py gate")


def cmd_expand(similar_rows: int, force: bool, yes: bool) -> None:
    state = load_state()
    prior = state.get("expanded_dataset_id")
    client = get_client()
    if prior and not force:
        print(f"Expand was already launched (dataset {prior}); resuming WITHOUT charging again.")
        return finish_expand(client, prior, state.get("expand_similar_rows", similar_rows))
    ds_id = upload_cached(client, SEED_FILE, "seed_dataset")
    est = client.datasets.adapt(ds_id, estimate=True, **adapt_kwargs(similar_rows))
    print(f"[ESTIMATE] {est.estimated_credits_consumed} credits, ~{est.estimated_minutes} min.")
    if not confirm("This will spend credits.", yes):
        raise SystemExit("Aborted before spending credits.")
    run = client.datasets.adapt(ds_id, **adapt_kwargs(similar_rows))
    out_id = run.dataset_id or ds_id
    save_state(expanded_dataset_id=out_id, expand_run_id=run.run_id,
               expand_credits=est.estimated_credits_consumed, expand_similar_rows=similar_rows)
    print(f"Started (run {run.run_id}, dataset {out_id}).")
    finish_expand(client, out_id, similar_rows)


def ngrams(text: str, n: int = 8) -> set:
    toks = text.lower().split()
    return set(tuple(toks[i:i + n]) for i in range(max(0, len(toks) - n + 1)))


def pick(row: dict, *names: str) -> str:
    for n in names:
        v = row.get(n)
        if isinstance(v, str) and v.strip():
            return v
    return ""


def num_str(v) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:.2f}".rstrip("0").rstrip(".")


def ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def extract_doc(prompt: str) -> str:
    """Text after the 'Document:' marker (newline or space follows it), or '' when the marker is missing."""
    i = prompt.find("Document:")
    return prompt[i + len("Document:"):].strip() if i >= 0 else ""


def quote_lines_grounded(doc: str, quote: str) -> bool:
    """Every line of a (possibly multi-line) evidence quote must appear verbatim in the document."""
    d = ws(doc)
    lines = [ws(x) for x in quote.split("\n") if x.strip()]
    return bool(lines) and all(x in d for x in lines)


# A legacy section named in the document fixes which payment categories are plausible.
SECTION_MENTION = re.compile(r"\b194\s*-?\s*([CHIJT])\b(?:\s*\(\s*([ab])\s*\))?", re.IGNORECASE)
SECTION_ALLOWED = {
    ("C", ""): {"contractor_work"},
    ("H", ""): {"commission_brokerage"},
    ("I", "a"): {"rent_machinery"},
    ("I", "b"): {"rent_property"},
    ("I", ""): {"rent_machinery", "rent_property"},
    ("J", "a"): {"technical_services"},
    ("J", "b"): {"professional_services", "director_fees"},
    ("J", ""): {"technical_services", "professional_services", "director_fees"},
    ("T", ""): {"partner_remuneration"},
}
_NEAR = r"\w*[^.\n]{0,60}"
_MACH = r"machine|equipment|crane|generator|dg set|forklift|plant|vehicle|server|chiller|lathe|lift"
_PROP = r"office|premises|building|godown|warehouse|showroom|floor|shop|space|cabin|property|flat|apartment|land|suite"
CATEGORY_CUES = {k: re.compile(v, re.IGNORECASE) for k, v in {
    "contractor_work": r"contract|labou?r|manpower|housekeeping|security services|fabricat|civil|paint|repair|"
                       r"maintenance work|transport|freight|logistic|printing|packag|catering|canteen|erection|"
                       r"install|construction|job[- ]?work|supply of|digiti[sz]|scanning|cleaning|loading|courier|"
                       r"advertis|work order",
    "commission_brokerage": r"commission|brokerage|referral|agent",
    "rent_machinery": rf"(rent|lease|hire){_NEAR}({_MACH})|({_MACH}){_NEAR}(rent|lease|hire)",
    "rent_property": rf"(rent|lease){_NEAR}({_PROP})|({_PROP}){_NEAR}(rent|lease)",
    "technical_services": r"software|cloud|devops|\bapi\b|server|kubernetes|pipeline|database|\berp\b|migration|"
                          r"\bit support|technical|engineering|network|cyber|patch|hosting|infrastructure|testing|"
                          r"integration|automation|\bivr\b|call[- ]cent|saas|development|coding",
    "professional_services": r"audit|legal|advocate|advis|consult|architect|chartered|\bca\b|certif|litigation|tax|"
                             r"accounting|valuation|attorney|counsel|opinion|design|medical|doctor|recruit|retainer",
    "director_fees": r"director|sitting fee|board meeting",
    "partner_remuneration": r"partner|remuneration|interest on capital",
}.items()}


def category_consistency(doc: str, cat: str):
    """None when the label is plausible for this text, else a short reason."""
    mentions = {(m.group(1).upper(), (m.group(2) or "").lower() if m.group(1).upper() in "IJ" else "")
                for m in SECTION_MENTION.finditer(doc)}
    if mentions:
        return None if all(cat in SECTION_ALLOWED[m] for m in mentions) else "section_conflict"
    return None if CATEGORY_CUES[cat].search(doc) else "category_unverifiable"


def doc_ldc_rate(doc: str):
    """The Section 197 lower-deduction rate stated in the text (a % on a line that mentions LDC), else None."""
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*%", doc):
        before = doc[max(0, m.start() - 80):m.start()].rsplit("\n", 1)[-1]
        if LDC_MENTION.search(before) and not re.search(r"gst", before[-25:], re.IGNORECASE):
            return float(m.group(1))
    return None


def label_consistency(doc: str, p: dict) -> list:
    """Cheap deterministic checks that catch LLM-generated labels the schema/grounding checks miss."""
    issues = []
    norm = doc.replace(",", "")
    base, gst, prior, ldc = p["base_amount_inr"], p["gst_amount_inr"], p["prior_fy_paid_inr"], p["ldc_rate_pct"]
    if gst > 0:
        if num_str(gst) not in norm:
            issues.append("gst_ungrounded")
        # if (base - gst) is itself stated in the text, the labelled base is really the GST-inclusive gross
        if base > gst and num_str(base - gst) in norm:
            issues.append("base_includes_gst")
    if prior > 0 and num_str(prior) not in norm:
        issues.append("prior_ungrounded")
    if p["pan"] is None and PAN_LIKE.search(doc):
        issues.append("missed_pan")
    doc_rate = doc_ldc_rate(doc)
    if ldc is None:
        if doc_rate is not None:
            issues.append("missed_ldc")
    elif doc_rate is None or abs(doc_rate - ldc) > 1e-9:
        issues.append("ldc_mismatch")
    return issues


def cmd_gate() -> str:
    holdout_grams = []
    with open(HOLDOUT_FILE, encoding="utf-8") as f:
        for line in f:
            holdout_grams.append(ngrams(json.loads(line)["raw_doc"]))

    kept, seen = [], set()
    # Verified gold seeds come first so a regenerated copy of a seed prompt can never replace its gold label.
    with open(TRAIN_SEEDS, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["prompt"] not in seen:
                seen.add(row["prompt"])
                kept.append({"prompt": row["prompt"], "completion": row["completion"]})
    n_seeds = len(kept)

    stats, reasons = Counter(), Counter()
    if os.path.exists(EXPANDED_FILE):
        with open(EXPANDED_FILE, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                stats["total_expanded"] += 1
                row = json.loads(line)
                prompt = next((row[n] for n in ("enhanced_prompt", "prompt", "original_prompt")
                               if isinstance(row.get(n), str) and "Document:" in row[n]), "")
                doc = extract_doc(prompt)
                if not doc:
                    stats["rejected_format"] += 1
                    continue
                # Re-anchor on the canonical blueprint so train and eval prompt formats match exactly.
                prompt = f"{SYSTEM_BLUEPRINT}\n\nDocument:\n{doc}"
                parsed = parse_model_json(pick(row, "enhanced_completion", "completion"))
                ok, _ = validate_extraction(parsed)
                if not ok:
                    stats["rejected_schema"] += 1
                    continue
                g_ok, g_issues = grounding_guard(doc, parsed)
                if not g_ok and not (g_issues == ["ungrounded_quote"] and quote_lines_grounded(doc, parsed["evidence_quote"])):
                    stats["rejected_grounding"] += 1
                    reasons.update(g_issues)
                    continue
                issues = label_consistency(doc, parsed)
                if issues:
                    stats["rejected_label_consistency"] += 1
                    reasons.update(issues)
                    continue
                why = category_consistency(doc, parsed["payment_category"])
                if why:
                    stats["rejected_category"] += 1
                    reasons[why] += 1
                    continue
                grams = ngrams(doc)
                leaks = bool(grams) and any(len(grams & hg) / max(1, len(grams | hg)) > 0.35 for hg in holdout_grams)
                if prompt in seen or leaks:
                    stats["rejected_dup_or_leak"] += 1
                    continue
                seen.add(prompt)
                kept.append({"prompt": prompt, "completion": json.dumps(parsed, ensure_ascii=False)})
                stats["kept_expanded"] += 1
    else:
        print(f"NOTE: {EXPANDED_FILE} not found; using the {n_seeds} verified seed rows only.")

    with open(FINAL_FILE, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    cats = Counter(json.loads(r["completion"])["payment_category"] for r in kept)
    print("Quality gate:", json.dumps(dict(stats), indent=2))
    print("Rejection reasons:", dict(reasons.most_common()))
    print(f"Final training set: {FINAL_FILE} = {n_seeds} verified seeds + {stats['kept_expanded']} expanded = {len(kept)} rows")
    print("Class balance:", dict(sorted(cats.items())))
    save_state(final_rows=len(kept), kept_expanded=stats["kept_expanded"], total_expanded=stats["total_expanded"])
    return FINAL_FILE


def download_checkpoint(client, run_id: str) -> None:
    with client.autoscientist.with_streaming_response.download(run_id) as resp:
        resp.stream_to_file(CHECKPOINT_TGZ)
    shutil.rmtree(CHECKPOINT_DIR, ignore_errors=True)
    os.makedirs(CHECKPOINT_DIR)
    with tarfile.open(CHECKPOINT_TGZ) as tf:
        try:
            tf.extractall(CHECKPOINT_DIR, filter="data")
        except TypeError:  # Python without extraction filters
            tf.extractall(CHECKPOINT_DIR)
    entries = os.listdir(CHECKPOINT_DIR)
    inner = os.path.join(CHECKPOINT_DIR, entries[0]) if len(entries) == 1 else None
    if inner and os.path.isdir(inner) and "adapter_config.json" not in entries:
        for name in os.listdir(inner):
            shutil.move(os.path.join(inner, name), CHECKPOINT_DIR)
        os.rmdir(inner)
    print(f"Extracted to {CHECKPOINT_DIR}/: {sorted(os.listdir(CHECKPOINT_DIR))}")
    if not os.path.exists(os.path.join(CHECKPOINT_DIR, "adapter_config.json")):
        print("WARNING: no adapter_config.json found. This may not be a LoRA adapter; check the file list above.")


def launch_run(client, ds_id: str, model_id: str, voucher, max_iterations: int):
    """Start AutoScientist.

    A raw upload stores canonical column names, so naming 'prompt'/'completion' is rejected: let the platform
    infer the columns first, then try the canonical names. A rejected request starts nothing and costs nothing.
    """
    import adaption

    base = dict(dataset_id=ds_id, model=model_id, training_method="instruction", augmentation_domain_rows=0,
                augmentation_general_rows=0, max_iterations=max_iterations,
                idempotency_key=f"tdsguard-{ds_id}-{model_id.replace('/', '_')}")  # re-running never double-launches
    if voucher:
        base["voucher"] = voucher
    mappings = [None, {"prompt": "original_prompt", "completion": "original_completion"}, COLUMN_MAPPING]
    last_error = None
    for mapping in mappings:
        kwargs = dict(base, **({"column_mapping": mapping} if mapping else {}))
        try:
            return client.autoscientist.create(**kwargs)
        except adaption.BadRequestError as e:
            if "column" not in str(getattr(e, "message", e)).lower():
                raise
            print(f"  launch with column_mapping={mapping} rejected: {getattr(e, 'message', e)}")
            last_error = e
    raise last_error


def cmd_train(model_id: str, voucher, max_iterations: int, yes: bool) -> None:
    if not os.path.exists(FINAL_FILE):
        raise SystemExit(f"{FINAL_FILE} not found. Run: python adaption_pipeline.py gate")
    client = get_client()
    ids = [m.id for m in client.autoscientist.list_models().models]
    print("AutoScientist models offered:", ", ".join(ids))
    match = [i for i in ids if i.lower() == model_id.lower()]
    if not match:
        raise SystemExit(f"{model_id} is not in that list. Re-run with --model <exact id from the list>.")
    model_id = match[0]

    st = load_state()
    if st.get("expanded_dataset_id") and not st.get("kept_expanded"):
        print("WARNING: Expand has run, but no expanded rows are in the training set. "
              "If you have not run `gate` since Expand finished, press Ctrl-C and run it first.")
    ds_id = upload_cached(client, FINAL_FILE, "train_dataset", for_training=True)
    print(f"Training dataset {ds_id} ({st.get('final_rows', '?')} rows). Open it in Adaption Visualize for class-balance charts.")
    try:
        rec = client.autoscientist.recommend_hyperparams(dataset_id=ds_id, model=model_id)
        print("Planned hyperparameters:", rec.hyperparams.model_dump(exclude_none=True) if rec.hyperparams else rec)
    except Exception as e:  # informational only
        print(f"(could not fetch recommended hyperparameters: {e})")

    print("Tip: the web app shows the exact credit/voucher total in its Step 5 Order Summary before launch.")
    if not confirm(f"Launch AutoScientist on {model_id} (zero extra augmentation, max_iterations={max_iterations}).", yes):
        print(f"Not launched. You can launch from the web app with dataset ID {ds_id}.")
        return
    run = launch_run(client, ds_id, model_id, voucher, max_iterations)
    save_state(autoscientist_run_id=run.id, autoscientist_model=model_id)
    print(f"\nLaunched. Run ID: {run.id} (status: {run.status}). Training continues on Adaption's servers.")
    print("Track it with:  caffeinate -i python adaption_pipeline.py wait")


def find_latest_run(client):
    """Most recent usable AutoScientist run on this account (covers runs started from the web app)."""
    state = load_state()
    ds = state.get("train_dataset_id")
    runs = client.autoscientist.list(limit=20, **({"dataset_id": ds} if ds else {})).runs
    if not runs and ds:
        runs = client.autoscientist.list(limit=20).runs
    runs = sorted(runs, key=lambda r: r.created_at, reverse=True)
    for r in runs[:5]:
        print(f"  run {r.id}: {r.model} status={r.status} iteration={int(r.iterations_completed)}/"
              f"{int(r.max_iterations)} dataset={r.dataset_id} created={r.created_at.isoformat(timespec='minutes')}")
    usable = [r for r in runs if r.status in ("pending", "running", "succeeded")]
    if not usable:
        return None
    if ds and usable[0].dataset_id != ds:
        print(f"WARNING: this run trained on dataset {usable[0].dataset_id}, not your 1,517-row set ({ds}). "
              "Tell me, so the row counts in the report can be corrected.")
    return usable[0].id


def cmd_wait(run_id) -> None:
    client = get_client()
    run_id = run_id or load_state().get("autoscientist_run_id")
    if not run_id:
        print("No run id saved; looking for your latest AutoScientist run (for example one started in the web app) ...")
        run_id = find_latest_run(client)
        if not run_id:
            raise SystemExit("No AutoScientist run found on this account. Launch one with: python adaption_pipeline.py train")
        save_state(autoscientist_run_id=run_id)
        print(f"Using run {run_id}.")
    start = time.time()
    while True:
        run = client.autoscientist.get(run_id)
        print(f"[+{int(time.time() - start) // 60:>3} min] status={run.status} "
              f"iteration={int(run.iterations_completed)}/{int(run.max_iterations)} best_win_rate={run.best_win_rate}")
        if run.status in ("succeeded", "failed", "cancelled"):
            break
        time.sleep(POLL_SECONDS * 3)
    hp = run.best_hyperparams.model_dump(exclude_none=True) if run.best_hyperparams else None
    save_state(autoscientist_run_id=run_id, autoscientist_status=run.status, best_win_rate=run.best_win_rate,
               iterations_completed=run.iterations_completed, autoscientist_model=run.model, best_hyperparams=hp)
    if run.status != "succeeded":
        raise SystemExit(f"Run ended with status {run.status}: {run.error}")
    print(f"Finished. Best win rate: {run.best_win_rate}. Hyperparameters: {hp}")
    if not run.download_available:
        raise SystemExit("Run succeeded but the artifact is not downloadable yet; re-run `wait` in a minute.")
    download_checkpoint(client, run_id)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["estimate", "expand", "gate", "train", "wait", "go"])
    ap.add_argument("run_id", nargs="?", help="AutoScientist run id (wait only; defaults to the last launched run)")
    ap.add_argument("--similar-rows", type=int, default=600)
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--voucher", help="hackathon / discount voucher code for AutoScientist")
    ap.add_argument("--max-iterations", type=int, default=2)
    ap.add_argument("--force", action="store_true", help="allow expand to run (and be charged) a second time")
    ap.add_argument("--yes", action="store_true", help="skip confirmation prompts (spends credits!)")
    a = ap.parse_args()

    try:
        if a.command == "estimate":
            cmd_estimate(a.similar_rows)
        elif a.command == "expand":
            cmd_expand(a.similar_rows, a.force, a.yes)
        elif a.command == "gate":
            cmd_gate()
        elif a.command == "train":
            cmd_train(a.model, a.voucher, a.max_iterations, a.yes)
        elif a.command == "go":
            cmd_train(a.model, a.voucher, a.max_iterations, a.yes)
            if load_state().get("autoscientist_run_id"):
                cmd_wait(None)
        else:
            cmd_wait(a.run_id)
    except KeyboardInterrupt:
        sys.exit("\nInterrupted. Remote jobs keep running; re-run the same command to resume.")
    except Exception as e:
        import adaption

        if not isinstance(e, adaption.APIError):
            raise
        status = getattr(e, "status_code", None)
        hints = {401: "API key rejected: re-create it in Settings -> API keys and enter the new one.",
                 402: "Not enough credits.",
                 403: "Not permitted. If the message says 'Invalid token', the API key is wrong or was rotated: "
                      "create a new one in Settings -> API keys and enter it.",
                 400: "Request rejected: read the message above (it names what the server did not accept)."}
        sys.exit(f"Adaption API error {status}: {getattr(e, 'message', e)}\n{hints.get(status, '')}")


if __name__ == "__main__":
    main()
