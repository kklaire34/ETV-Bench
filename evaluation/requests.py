"""Deterministic request planning; never dispatches network calls."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def canon_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def read_jsonl(path: Path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n" for x in rows), encoding="utf-8")


def expected_payload(gt: dict) -> list[dict]:
    rows=gt["values"]
    single=(len({x["series_id"] for x in rows})==1)
    return [{"member_name":x["member_name"],"series_name":None if single else x["series_name"],"value":x["E"],"unit":x["unit"]} for x in rows]


def request_row(project: Path, config: dict, manifest: dict, model: str, task_kind: str, prompt_version: str, system: str, user: str | None, schema: dict, dependency: dict | None = None, config_path: str = "configs/dev_config.json"):
    image_hash = manifest.get("image_sha256") if manifest else None
    model_config = {"model": model, "temperature": 0, "max_tokens": int(config.get("qa", {}).get("max_tokens", 1200))}
    config_file = Path(config_path)
    if not config_file.is_absolute(): config_file = project/config_file
    config_sha256 = hashlib.sha256(config_file.read_bytes()).hexdigest()
    prompt_sha256 = canon_hash({"prompt_version":prompt_version,"system":system,"user":user})
    identity = {"dataset_version": config["dataset_version"], "config_version": config.get("config_version", "unspecified"), "scorer_version": config.get("scorer_version", "unspecified"), "manifest_sha256": hashlib.sha256((project/"data/dev/manifest.jsonl").read_bytes()).hexdigest(), "config_sha256": config_sha256, "prompt_sha256": prompt_sha256, "model_config": model_config, "task_kind": task_kind, "prompt_version": prompt_version, "system": system, "user": user, "image_sha256": image_hash, "dependency": dependency}
    key = canon_hash(identity)
    row = {"request_key": key, "request_id": key[:24], "attempt_id": None, "model_id": model, "task_kind": task_kind, "prompt_version": prompt_version, "prompt_sha256":prompt_sha256, "config_version":identity["config_version"], "scorer_version":identity["scorer_version"], "dataset_version":identity["dataset_version"], "dependency": dependency, "image_id": manifest.get("image_id") if manifest else None, "base_id": manifest.get("base_id") if manifest else None, "image_path": manifest.get("image_path") if manifest else None, "image_sha256": image_hash, "messages": [{"role": "system", "content": system}] + ([{"role": "user", "content": user}] if user is not None else []), "response_schema": schema, "model_config": model_config, "identity": identity}
    return row


def build_plans(project: Path, config_path: str|Path="configs/dev_config.json", registry_path: str|Path="prompts/FROZEN_FORMAL_PROMPT_REGISTRY.json", output_dir: str|Path|None=None):
    config_path=Path(config_path)
    if not config_path.is_absolute(): config_path=project/config_path
    registry_path=Path(registry_path)
    if not registry_path.is_absolute(): registry_path=project/registry_path
    output_path=Path(output_dir) if output_dir else project/"requests"
    if not output_path.is_absolute(): output_path=project/output_path
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    config_rel=str(config_path.resolve())
    manifest = read_jsonl(project/"data/dev/manifest.jsonl")
    gt_by_path = {r["ground_truth_path"]: json.loads((project/r["ground_truth_path"]).read_text(encoding="utf-8")) for r in manifest}
    diag = json.loads((project/"data/dev/diagnostic_logic.json").read_text(encoding="utf-8"))
    models = cfg["qa"]["models"]
    event_item={"type":"object","required":["member_name","series_name","error_type"],"properties":{"member_name":{"type":"string"},"series_name":{"type":["string","null"]},"error_type":{"type":"string","enum":["INCORRECT_LABEL","INCORRECT_ENCODING"]},"observed_text_value":{"type":["number","null"]},"observed_visual_value":{"type":["number","null"]},"brief_evidence":{"type":"string"}}}
    uncertain_item={"type":"object","required":["member_name","series_name","reason"],"properties":{"member_name":{"type":"string"},"series_name":{"type":["string","null"]},"reason":{"type":"string"}}}
    read_item={"type":"object","required":["member_name","series_name","value"],"properties":{"member_name":{"type":"string"},"series_name":{"type":["string","null"]},"value":{"type":["number","null"]},"unit":{"type":"string"},"reason":{"type":"string"}}}
    main_event=dict(event_item);main_event["required"]=["member_name","series_name","error_type","observed_text_value","observed_visual_value","brief_evidence"]
    main_schema={"type":"object","required":["errors","uncertain_items"],"properties":{"errors":{"type":"array","items":main_event},"uncertain_items":{"type":"array","items":uncertain_item}}}
    read_schema={"type":"object","required":["items"],"properties":{"items":{"type":"array","items":read_item}}}
    consistency_schema={"type":"object","required":["errors","uncertain_items"],"properties":{"errors":{"type":"array","items":event_item},"uncertain_items":{"type":"array","items":uncertain_item}}}
    main = []
    for row in manifest:
        if row["state"] not in ("S0", "S1", "S2", "S3"):
            continue
        gt = gt_by_path[row["ground_truth_path"]]
        axis_tol=cfg["error"]["axis_audit_tolerance_ratio"]*abs(cfg["axes"]["y_max"]-cfg["axes"]["y_min"])
        share_tol=cfg["error"]["share_audit_tolerance_pp"]
        user = registry["autonomous_review"]["user"].replace("{expected_json}", json.dumps(expected_payload(gt), ensure_ascii=False, sort_keys=True)).replace("{axis_audit_tolerance}",str(axis_tol)).replace("{share_audit_tolerance}",str(share_tol))
        for model in models:
            prompt_version=cfg.get("prompt_versions",{}).get("autonomous_review","autonomous_etv_v1_1")
            req=request_row(project, cfg, row, model, "autonomous_review", prompt_version, registry["autonomous_review"]["system"], user, main_schema, config_path=config_rel)
            is_share=gt["chart_type"] in ("pie", "donut")
            req["audit_tolerance"]=share_tol if is_share else axis_tol
            req["audit_tolerance_unit"]="percentage_points" if is_share else "value"
            main.append(req)
    diag_by_id = {d["logic_id"]: d for d in diag}
    def manifest_for_logic(d):
        return next(r for r in manifest if r["image_id"] == d["image_id"])
    diagnostic = []
    labeled = [d for d in diag if d["condition"] in ("consistent", "label_high", "label_low")]
    def consistency_user(gt):
        kind=gt["chart_type"]
        tol=cfg["error"]["share_audit_tolerance_pp"] if kind in ("pie","donut") else (cfg["axes"]["y_max"]-cfg["axes"]["y_min"])*cfg["error"]["axis_audit_tolerance_ratio"]
        return registry["consistency"]["user"].replace("{values_json}",json.dumps([{ "member_name":x["member_name"],"series_name":None if len({z['series_id'] for z in gt['values']})==1 else x["series_name"],"E":x["E"],"T":x["T"],"V":x["V"],"unit":x["unit"]} for x in gt["values"]],ensure_ascii=False)).replace("{audit_tolerance_json}",json.dumps({"unit":"percentage_points" if kind in ("pie","donut") else "value","value":tol},ensure_ascii=False)).replace("{axis_audit_tolerance}",str(cfg["error"]["axis_audit_tolerance_ratio"]*abs(cfg["axes"]["y_max"]-cfg["axes"]["y_min"]))).replace("{share_audit_tolerance}",str(cfg["error"]["share_audit_tolerance_pp"]))
    def visual_user(registry_key, gt):
        kind=next(k for k in registry["visual_tasks"] if k.upper() in gt["base_id"])
        spec=registry[registry_key]
        return spec["user"].replace("{task_text}",registry["visual_tasks"][kind])
    for d in labeled:
        mr = manifest_for_logic(d)
        for model in models:
            prompt_version=cfg.get("prompt_versions",{}).get("read_text","independent_text_v1")
            diagnostic.append(request_row(project, cfg, mr, model, "read_text", prompt_version, registry["read_text"]["system"], registry["read_text"]["user"], read_schema, {"logic_id": d["logic_id"]},config_path=config_rel))
    for d in diag:
        mr = manifest_for_logic(d)
        for version in ("ordinary", "explicit"):
            spec = registry[f"read_visual_{version}"]
            gt=gt_by_path[mr["ground_truth_path"]]
            user=visual_user(f"read_visual_{version}",gt)
            for model in models:
                prompt_version=cfg.get("prompt_versions",{}).get(f"read_visual_{version}",f"independent_visual_{version}_v1_1")
                diagnostic.append(request_row(project, cfg, mr, model, f"read_visual_{version}", prompt_version, spec["system"], user, read_schema, {"logic_id": d["logic_id"]},config_path=config_rel))
    # Oracle T/V tasks use evaluator truth values as explicit comparison inputs but never include an image.
    oracle = []
    for d in labeled:
        mr = manifest_for_logic(d)
        gt = gt_by_path[mr["ground_truth_path"]]
        values = [{"member_id": x["member_id"], "series_id": x["series_id"], "E": x["E"], "T": x["T"], "V": x["V"], "unit": x["unit"]} for x in gt["values"]]
        user = consistency_user(gt)
        tol=cfg["error"]["share_audit_tolerance_pp"] if gt["chart_type"] in ("pie","donut") else (cfg["axes"]["y_max"]-cfg["axes"]["y_min"])*cfg["error"]["axis_audit_tolerance_ratio"]
        for model in models:
            prompt_version=cfg.get("prompt_versions",{}).get("consistency","consistency_compare_v1_1")
            req=request_row(project, cfg, None, model, "oracle_t_v", prompt_version, registry["consistency"]["system"], user, consistency_schema, {"logic_id": d["logic_id"], "source": "oracle_fields"},config_path=config_rel)
            req["evaluation_values"]=[{"member_id":x["member_id"],"series_id":x["series_id"],"member_name":x["member_name"],"series_name":None if len({z['series_id'] for z in gt['values']})==1 else x["series_name"],"E":x["E"],"T":x["T"],"V":x["V"],"unit":x["unit"]} for x in gt["values"]]
            req["audit_tolerance"]=tol
            oracle.append(req)
    dependent = []
    for d in labeled:
        mr = manifest_for_logic(d)
        for model in models:
            for visual_prompt in ("ordinary", "explicit"):
                dependent.append({"request_id": f"DEP-{canon_hash([d['logic_id'], model, visual_prompt])[:16]}", "model_id": model, "task_kind": "predicted_t_v_consistency", "base_id": d["base_id"], "image_id": d["image_id"], "dependency": {"text_request": {"task_kind": "read_text", "logic_id": d["logic_id"], "model_id": model}, "visual_request": {"task_kind": f"read_visual_{visual_prompt}", "logic_id": d["logic_id"], "model_id": model}}, "request_template": "Supply E and the independently predicted T and V fields to the consistency comparison prompt; do not combine or pass one model answer into another reader.", "requires_model_predictions": True})
            dependent.append({"request_id": f"DEP-{canon_hash([d['logic_id'], model, 'oracleV'])[:16]}", "model_id": model, "task_kind": "predicted_t_oracle_v_consistency", "base_id": d["base_id"], "image_id": d["image_id"], "dependency": {"text_request": {"task_kind": "read_text", "logic_id": d["logic_id"], "model_id": model}}, "request_template": "Supply E, the independent predicted T fields, and oracle V fields to the consistency comparison prompt.", "requires_model_predictions": True})
    smoke_image_keys = set()
    for row in manifest:
        if row["state"] in ("S0", "S2") and row["base_id"].endswith("-01"):
            smoke_image_keys.add(row["image_id"])
    smoke = [r for r in main if r["image_id"] in smoke_image_keys]
    write_jsonl(output_path/"smoke_plan.jsonl", smoke)
    write_jsonl(output_path/"dev_full_independent_plan.jsonl", main+diagnostic+oracle)
    write_jsonl(output_path/"dependent_templates.jsonl", dependent)
    budget = {"models": models, "smoke": {"logical_images": 12, "model_count": len(models), "requests": len(smoke), "retries_excluded": True}, "dev_full": {"autonomous_main_logical_images": 96, "autonomous_requests": len(main), "text_read_logical_conditions": len(labeled), "text_read_requests": sum(r["task_kind"] == "read_text" for r in diagnostic), "visual_read_logical_conditions": len(diag)*2, "visual_read_requests": sum(r["task_kind"].startswith("read_visual_") for r in diagnostic), "oracle_t_v_requests": len(oracle), "independent_requests": len(main)+len(diagnostic)+len(oracle), "dependent_predicted_tv_requests": sum(r["task_kind"] == "predicted_t_v_consistency" for r in dependent), "dependent_predicted_t_oracle_v_requests": sum(r["task_kind"] == "predicted_t_oracle_v_consistency" for r in dependent), "dependent_requests": len(dependent), "total_if_all_independent_and_dependent_run": len(main)+len(diagnostic)+len(oracle)+len(dependent), "retries_excluded": True}, "prices": "unknown; token estimate only", "token_estimates_per_request": cfg["qa"]["token_estimates"]}
    (output_path/"request_budget.json").write_text(json.dumps(budget, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return budget
