"""Build isolated downstream Consistency requests from matching Reader outputs.

The builder is deliberately offline. It never calls a model API and refuses to
overwrite output files. Synthetic fixtures require an explicit opt-in and every
result sourced from one remains marked synthetic for the Runner's execution guard.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .evaluate import identity_map, is_structured_response_valid, normalize_number
from .requests import canon_hash, read_jsonl, request_row, write_jsonl


def _resolve(project: Path, value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (project / path).resolve()


def _reader_field(gt_rows: list[dict], pred_rows: list[dict], request_key: str) -> dict:
    """Return prediction-only values; missing/conflicting values stay null."""
    indexed: dict[tuple[str, str], dict] = {}
    for pred in pred_rows:
        if pred.get("unmatched") or not pred.get("member_id") or not pred.get("series_id"):
            continue
        indexed[(pred["member_id"], pred["series_id"])] = pred

    result = {}
    for truth in gt_rows:
        key = (truth["member_id"], truth["series_id"])
        pred = indexed.get(key)
        raw = pred.get("value") if pred else None
        raw_unit = pred.get("unit") if pred else None
        conflict = bool(pred and pred.get("conflict"))
        normalized = normalize_number(raw, raw_unit, truth.get("unit")) if pred and not conflict else None
        result[key] = {
            "raw_value": raw,
            "raw_unit": raw_unit,
            "normalized_value": normalized,
            "conversion_status": (
                "conflict_unavailable" if conflict else
                "missing" if pred is None or normalized is None else
                "normalized_missing_unit_assumed_contract" if raw_unit is None else
                "normalized"
            ),
            "format_issue": "missing_unit_assumed_task_contract" if pred and raw_unit is None and raw is not None else None,
            "conflict": conflict,
            "conflict_raw_values": pred.get("conflict_raw_values", []) if conflict else [],
            "source_request_key": request_key,
            "source": "reader",
        }
    return result


def _response_index(raw_rows: list[dict], requests_by_key: dict[str, dict], allow_synthetic: bool):
    latest: dict[str, dict] = {}
    issues = []
    for row in raw_rows:
        if row.get("event_type") != "response":
            continue
        key = row.get("request_key")
        req = requests_by_key.get(key)
        if req is None:
            continue
        problems = []
        if row.get("model_id") != req.get("model_id"):
            problems.append("model_id_mismatch")
        if row.get("task_kind") != req.get("task_kind"):
            problems.append("task_kind_mismatch")
        if row.get("identity") != req.get("identity"):
            problems.append("identity_mismatch")
        if problems:
            issues.append({"request_key": key, "problems": problems})
            continue
        # Preserve the latest event for a key. Repeated response events are
        # possible after retries; Runner's latest-result semantics apply.
        latest[key] = row

    usable = {}
    synthetic_keys = []
    for key, row in latest.items():
        if row.get("synthetic") or row.get("mock") or row.get("is_mock"):
            synthetic_keys.append(key)
            if not allow_synthetic:
                continue
        if not is_structured_response_valid(row) or not isinstance(row.get("parsed_result"), dict):
            continue
        if row.get("truncation_risk") or row.get("finish_reason") == "length":
            continue
        usable[key] = row
    return usable, issues, synthetic_keys


def build_dependent_plan(
    project: Path,
    config_file: str | Path,
    plan_file: str | Path,
    raw_responses_file: str | Path,
    output_dir: str | Path,
    *,
    allow_synthetic: bool = False,
) -> dict:
    """Build a new isolated plan; unresolved Reader dependencies produce no row."""
    project = project.resolve()
    config_path = _resolve(project, config_file)
    plan_path = _resolve(project, plan_file)
    raw_path = _resolve(project, raw_responses_file)
    output_path = _resolve(project, output_dir)
    if not config_path.is_file():
        raise FileNotFoundError(f"config file not found: {config_path}")
    if not plan_path.is_file():
        raise FileNotFoundError(f"request plan not found: {plan_path}")
    if not raw_path.is_file():
        raise FileNotFoundError(f"raw response file not found: {raw_path}")

    out_plan = output_path / "dependent_ready_plan.jsonl"
    out_status = output_path / "dependent_plan_status.json"
    if out_plan.exists() or out_status.exists():
        raise FileExistsError(f"refusing to overwrite dependent output: {output_path}")

    config_bytes = config_path.read_bytes()
    cfg = json.loads(config_bytes.decode("utf-8-sig"))
    config_sha = hashlib.sha256(config_bytes).hexdigest()
    reg_path = project / "prompts" / "FROZEN_FORMAL_PROMPT_REGISTRY.json"
    reg = json.loads(reg_path.read_text(encoding="utf-8-sig"))
    requests = read_jsonl(plan_path)
    manifests = read_jsonl(project / "data/dev/manifest.jsonl")
    diag = json.loads((project / "data/dev/diagnostic_logic.json").read_text(encoding="utf-8-sig"))
    manifest_sha = hashlib.sha256((project / "data/dev/manifest.jsonl").read_bytes()).hexdigest()
    m_by_image = {row["image_id"]: row for row in manifests}
    gt_by_image = {
        image_id: json.loads((project / row["ground_truth_path"]).read_text(encoding="utf-8-sig"))
        for image_id, row in m_by_image.items()
    }

    reader_tasks = {"read_text", "read_visual_ordinary", "read_visual_explicit"}
    readers = [row for row in requests if row.get("task_kind") in reader_tasks]
    req_sem: dict[tuple[str, str, str], dict] = {}
    plan_issues = []
    for req in readers:
        dep = req.get("dependency") or {}
        logic_id = dep.get("logic_id")
        sem = (req["task_kind"], logic_id, req["model_id"])
        if sem in req_sem:
            plan_issues.append({"request_key": req.get("request_key"), "issue": "duplicate_reader_semantic_identity", "semantic_key": list(sem)})
        req_sem[sem] = req
        identity = req.get("identity") or {}
        if canon_hash(identity) != req.get("request_key"):
            plan_issues.append({"request_key": req.get("request_key"), "issue": "request_identity_hash_mismatch"})
        if req.get("model_id") not in cfg.get("qa", {}).get("models", []):
            plan_issues.append({"request_key": req.get("request_key"), "issue": "model_not_in_selected_config"})
        if identity.get("config_sha256") != config_sha:
            plan_issues.append({"request_key": req.get("request_key"), "issue": "config_sha256_mismatch"})
        if identity.get("manifest_sha256") != manifest_sha:
            plan_issues.append({"request_key": req.get("request_key"), "issue": "manifest_sha256_mismatch"})
        for identity_field, config_field in (("dataset_version", "dataset_version"), ("config_version", "config_version"), ("scorer_version", "scorer_version")):
            if identity.get(identity_field) != cfg.get(config_field):
                plan_issues.append({"request_key": req.get("request_key"), "issue": f"{identity_field}_mismatch"})
        if identity.get("prompt_sha256") != req.get("prompt_sha256"):
            plan_issues.append({"request_key": req.get("request_key"), "issue": "prompt_sha256_mismatch"})
        if req.get("model_config", {}).get("max_tokens") != int(cfg.get("qa", {}).get("max_tokens", 1200)):
            plan_issues.append({"request_key": req.get("request_key"), "issue": "max_tokens_config_mismatch"})
        if req.get("model_config", {}).get("temperature") != 0:
            plan_issues.append({"request_key": req.get("request_key"), "issue": "temperature_config_mismatch"})
    if plan_issues:
        raise ValueError("request plan is not consistent with selected config/manifest: " + json.dumps(plan_issues[:20], ensure_ascii=False))

    expected_semantics = set()
    for d in diag:
        if d["condition"] not in ("consistent", "label_high", "label_low"):
            continue
        for model in cfg["qa"]["models"]:
            for task in reader_tasks:
                expected_semantics.add((task, d["logic_id"], model))
    missing_plan = sorted(expected_semantics - set(req_sem))
    if missing_plan:
        raise ValueError(f"plan lacks {len(missing_plan)} required labeled Reader requests; first={missing_plan[:5]}")

    requests_by_key = {r["request_key"]: r for r in readers}
    raw_rows = read_jsonl(raw_path)
    preds, response_identity_issues, synthetic_keys = _response_index(raw_rows, requests_by_key, allow_synthetic)
    responses_by_sem = {}
    for sem, req in req_sem.items():
        response = preds.get(req["request_key"])
        if response is not None:
            responses_by_sem[sem] = response

    ready = []
    missing = []
    identity_issues = []
    schema = {"type": "object", "required": ["errors", "uncertain_items"], "properties": {"errors": {"type": "array"}, "uncertain_items": {"type": "array"}}}
    labeled = [d for d in diag if d["condition"] in ("consistent", "label_high", "label_low")]
    for d in labeled:
        logic = d["logic_id"]
        mr = m_by_image[d["image_id"]]
        gt = gt_by_image[d["image_id"]]
        kind = gt["chart_type"]
        single = len({x["series_id"] for x in gt["values"]}) == 1
        tolerance = cfg["error"]["share_audit_tolerance_pp"] if kind in ("pie", "donut") else (cfg["axes"]["y_max"] - cfg["axes"]["y_min"]) * cfg["error"]["axis_audit_tolerance_ratio"]

        for model in cfg["qa"]["models"]:
            tsem = ("read_text", logic, model)
            treq = req_sem[tsem]
            tr = responses_by_sem.get(tsem)
            if tr is None:
                missing.append({"logic_id": logic, "model_id": model, "dependency": "read_text"})
                continue
            tm, ti = identity_map(tr["parsed_result"].get("items", []), gt["values"])
            identity_issues.extend({"logic_id": logic, "model_id": model, "task": "read_text", **x} for x in ti)
            tfields = _reader_field(gt["values"], tm, treq["request_key"])

            # Predicted T + predicted V, separately for each visual protocol.
            for version in ("ordinary", "explicit"):
                vtask = f"read_visual_{version}"
                vsem = (vtask, logic, model)
                vreq = req_sem[vsem]
                vr = responses_by_sem.get(vsem)
                if vr is None:
                    missing.append({"logic_id": logic, "model_id": model, "dependency": vtask})
                    continue
                vm, vi = identity_map(vr["parsed_result"].get("items", []), gt["values"])
                identity_issues.extend({"logic_id": logic, "model_id": model, "task": vtask, **x} for x in vi)
                vfields = _reader_field(gt["values"], vm, vreq["request_key"])
                values, eval_values = [], []
                for x in gt["values"]:
                    key = (x["member_id"], x["series_id"])
                    tf, vf = tfields[key], vfields[key]
                    value_unit = "percent" if x["unit"] in ("percent", "percentage_points") else "value"
                    values.append({"member_name": x["member_name"], "series_name": None if single else x["series_name"], "E": x["E"], "T": tf["normalized_value"], "V": vf["normalized_value"], "unit": value_unit})
                    eval_values.append({"member_id": x["member_id"], "series_id": x["series_id"], "member_name": x["member_name"], "series_name": None if single else x["series_name"], "E": x["E"], "T": tf["normalized_value"], "V": vf["normalized_value"], "unit": value_unit, "T_field": tf, "V_field": vf, "input_source": "E=expected; T/V=reader"})
                user = _consistency_user(reg, values, cfg, tolerance, kind)
                dep = {"logic_id": logic, "mode": "predicted_t_v", "text_request_key": treq["request_key"], "visual_request_key": vreq["request_key"], "ground_truth_events_source": "immutable_ground_truth", "visual_prompt_version": cfg.get("prompt_versions", {}).get(vtask)}
                consistency_version = cfg.get("prompt_versions", {}).get("consistency", "consistency_compare_v1_2_no_output_examples")
                row = request_row(project, cfg, None, model, "predicted_t_v_consistency", consistency_version, reg["consistency"]["system"], user, schema, dep, config_path=str(config_path))
                _attach_eval_metadata(row, d, gt, tolerance, eval_values, [tr, vr])
                ready.append(row)

            # Predicted T + Oracle V: only V is replaced, and only from GT's
            # approved V field. The reader's T is never replaced by GT.
            values, eval_values = [], []
            for x in gt["values"]:
                key = (x["member_id"], x["series_id"])
                tf = tfields[key]
                oracle_v = {"raw_value": x["V"], "raw_unit": x["unit"], "normalized_value": normalize_number(x["V"], x["unit"]), "conversion_status": "oracle", "format_issue": None, "conflict": False, "conflict_raw_values": [], "source_request_key": None, "source": "oracle"}
                value_unit = "percent" if x["unit"] in ("percent", "percentage_points") else "value"
                values.append({"member_name": x["member_name"], "series_name": None if single else x["series_name"], "E": x["E"], "T": tf["normalized_value"], "V": oracle_v["normalized_value"], "unit": value_unit})
                eval_values.append({"member_id": x["member_id"], "series_id": x["series_id"], "member_name": x["member_name"], "series_name": None if single else x["series_name"], "E": x["E"], "T": tf["normalized_value"], "V": oracle_v["normalized_value"], "unit": value_unit, "T_field": tf, "V_field": oracle_v, "input_source": "E=expected; T=reader; V=oracle"})
            user = _consistency_user(reg, values, cfg, tolerance, kind)
            dep = {"logic_id": logic, "mode": "predicted_t_oracle_v", "text_request_key": treq["request_key"], "oracle_field": "V", "ground_truth_events_source": "immutable_ground_truth"}
            consistency_version = cfg.get("prompt_versions", {}).get("consistency", "consistency_compare_v1_2_no_output_examples")
            row = request_row(project, cfg, None, model, "predicted_t_oracle_v_consistency", consistency_version, reg["consistency"]["system"], user, schema, dep, config_path=str(config_path))
            _attach_eval_metadata(row, d, gt, tolerance, eval_values, [tr])
            ready.append(row)

    synthetic_output = bool(synthetic_keys and allow_synthetic)
    status = (
        "MOCK_READY" if ready and synthetic_output else
        "READY" if ready and not missing and not identity_issues and not response_identity_issues else
        "PARTIAL" if ready else
        "NOT_READY"
    )
    output_path.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_plan, ready)
    summary = {
        "status": status,
        "config_file": str(config_path),
        "config_sha256": config_sha,
        "plan_file": str(plan_path),
        "raw_responses_file": str(raw_path),
        "raw_responses_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        "output_dir": str(output_path),
        "dependent_plan_file": str(out_plan),
        "dependent_plan_rows": len(ready),
        "expected_dependent_rows": len(labeled) * len(cfg["qa"]["models"]) * 3,
        "missing_dependency_rows": len(missing),
        "missing_dependencies": missing,
        "identity_mapping_issue_count": len(identity_issues),
        "identity_mapping_issues": identity_issues,
        "response_identity_issue_count": len(response_identity_issues),
        "response_identity_issues": response_identity_issues,
        "synthetic_source_rows": sum(bool(x.get("synthetic")) for x in ready),
        "synthetic_source_request_keys": synthetic_keys,
        "allow_synthetic": allow_synthetic,
        "image_in_messages_count": sum(any(m.get("role") == "user" and isinstance(m.get("content"), list) for m in row.get("messages", [])) for row in ready),
        "overwrote_existing_files": False,
    }
    out_status.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def _consistency_user(reg: dict, values: list[dict], cfg: dict, tolerance: float, chart_type: str) -> str:
    unit = "percentage_points" if chart_type in ("pie", "donut") else "value"
    axis_tolerance = cfg["error"]["axis_audit_tolerance_ratio"] * abs(cfg["axes"]["y_max"] - cfg["axes"]["y_min"])
    return (reg["consistency"]["user"]
            .replace("{values_json}", json.dumps(values, ensure_ascii=False))
            .replace("{audit_tolerance_json}", json.dumps({"unit": unit, "value": tolerance}, ensure_ascii=False))
            .replace("{axis_audit_tolerance}", str(axis_tolerance))
            .replace("{share_audit_tolerance}", str(cfg["error"]["share_audit_tolerance_pp"])))


def _attach_eval_metadata(row: dict, diagnostic: dict, gt: dict, tolerance: float, eval_values: list[dict], sources: list[dict]) -> None:
    row.update(
        base_id=diagnostic["base_id"],
        image_id=diagnostic["image_id"],
        dependency_status="resolved_from_reader_responses",
        evaluation_values=eval_values,
        ground_truth_error_events=gt["error_events"],
        audit_tolerance=tolerance,
        synthetic=any(bool(source.get("synthetic") or source.get("mock") or source.get("is_mock")) for source in sources),
    )
