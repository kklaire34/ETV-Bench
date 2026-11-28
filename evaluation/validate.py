from __future__ import annotations
import hashlib, json, xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image
from generation.generate import KINDS, STATES, sha256
from .requests import read_jsonl
from .evaluate import score_error_detection, score_reading, evidence_supported_detection, audit_from_predictions, identity_map, normalize_number, parse_json_response, validate_task_payload


def check(condition, name, failures, counts):
    counts[name] = counts.get(name, 0)+1
    if not condition:
        failures.append(name)


def validate_dataset(project: Path):
    failures, checks = [], {}
    manifest_path = project/"data/dev/manifest.jsonl"
    rows = read_jsonl(manifest_path)
    core = [r for r in rows if r["state"] in STATES]
    check(len(core)==96, "core_image_count_96", failures, checks)
    check(len({r["base_id"] for r in core})==24, "base_count_24", failures, checks)
    check(len({r["image_id"] for r in rows})==len(rows), "unique_image_ids", failures, checks)
    check(len(rows)==114, "manifest_114_asset_rows", failures, checks)
    by_base = {}
    all_ids = set()
    for row in rows:
        check(row["split"]=="dev", "split_dev", failures, checks)
        check(row["dataset_version"]=="etv_dev_v1.1.1", "dataset_version", failures, checks)
        check(row["image_id"] not in all_ids, "image_id_unique_each", failures, checks); all_ids.add(row["image_id"])
        p = project/row["image_path"]; svg = project/row["vector_path"]; gt_path=project/row["ground_truth_path"]
        check(p.is_file() and svg.is_file() and gt_path.is_file(), "png_svg_gt_exist", failures, checks)
        if p.is_file():
            try:
                with Image.open(p) as im:
                    im.verify()
                check(sha256(p)==row["image_sha256"], "png_hash", failures, checks)
            except Exception:
                failures.append("png_open_or_hash")
        if svg.is_file():
            try:
                ET.parse(svg); check(sha256(svg)==row["vector_sha256"], "svg_parse_hash", failures, checks)
            except Exception:
                failures.append("svg_parse")
        if not gt_path.is_file():
            continue
        gt=json.loads(gt_path.read_text(encoding="utf-8")); kind=next(k for k in KINDS if k in row["base_id"].lower())
        by_base.setdefault(row["base_id"],[]).append((row,gt))
        vals=gt["values"]; events={(e["member_id"],e["series_id"],e["error_type"]) for e in gt["error_events"]}
        computed=set()
        for v in vals:
            if v["T"] is not None and v["T"] != v["E"]: computed.add((v["member_id"],v["series_id"],"INCORRECT_LABEL"))
            if v["V"] is not None and v["V"] != v["E"]: computed.add((v["member_id"],v["series_id"],"INCORRECT_ENCODING"))
        check(events==computed, "error_events_match_values", failures, checks)
        size=gt["geometry"].get("image_size_px") or [0,0]
        label_boxes=[]
        for label_key,label in gt["geometry"].get("labels",{}).items():
            box=label.get("bbox_px")
            if box is None:
                continue
            x0,y0,x1,y1=box
            check(x0>=0 and y0>=0 and x1<=size[0] and y1<=size[1], "label_bbox_inside_canvas", failures, checks)
            label_boxes.append((label_key,box))
        for i,(key_a,a) in enumerate(label_boxes):
            for key_b,b in label_boxes[i+1:]:
                overlap=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
                # Treat >1 px^2 as visible collision; vector and PNG are still subject to human review.
                check(overlap<=1.0, "numeric_label_boxes_nonoverlap", failures, checks)
        legend_box=gt["geometry"].get("legend_bbox_px")
        if legend_box:
            for label_key,box in label_boxes:
                overlap=max(0,min(box[2],legend_box[2])-max(box[0],legend_box[0]))*max(0,min(box[3],legend_box[3])-max(box[1],legend_box[1]))
                check(overlap<=1.0, "numeric_label_not_overlapping_legend", failures, checks)
        if kind in ("pie","donut"):
            check(sum(gt["expected_matrix"].values())==100, "pie_E_sum_100", failures, checks)
            check(sum(x for x in gt["text_matrix"].values() if x is not None)==100 if all(x is not None for x in gt["text_matrix"].values()) else row["diagnostic_condition"]=="no_label", "pie_T_sum_100_or_no_label", failures, checks)
            check(sum(gt["visual_matrix"].values())==100, "pie_V_sum_100", failures, checks)
            for member, sector in gt["geometry"]["sectors"].items():
                check(abs(sector["share_percent"]-gt["visual_matrix"][member])<1e-5, "sector_share_matches_V", failures, checks)
            if row["state"] in ("S1","S2","S3"):
                band=gt["base_parameters"]["angle_exchange_window_pp"];diff=gt["base_parameters"]["angle_exchange_difference_pp"]
                check(band[0]<=diff<=band[1],"angle_exchange_difference_in_band",failures,checks)
                for member in gt["base_parameters"]["target_pair"]:
                    if gt["text_matrix"][member]!=gt["expected_matrix"][member]: check(abs(gt["text_matrix"][member]-gt["expected_matrix"][member])>2*gt["injected_error"]["audit_tolerance"],"angle_label_shift_over_2x_audit",failures,checks)
                    if gt["visual_matrix"][member]!=gt["expected_matrix"][member]: check(abs(gt["visual_matrix"][member]-gt["expected_matrix"][member])>2*gt["injected_error"]["audit_tolerance"],"angle_geometry_shift_over_2x_audit",failures,checks)
        else:
            e,t,v=gt["expected_matrix"],gt["text_matrix"],gt["visual_matrix"]
            base=gt["base_parameters"]; target=base["target_member"]; series=base["target_series"]
            state=row["state"]
            if state in STATES:
                check((state in ("S0","S2")) == all(t[s][m]==e[s][m] for s in e for m in e[s]), "state_T_relation", failures, checks)
                check((state in ("S0","S1")) == all(v[s][m]==e[s][m] for s in e for m in e[s]), "state_V_relation", failures, checks)
                check(t[series][target]==v[series][target] if state in ("S0","S3") else t[series][target]!=v[series][target], "state_target_TV_relation", failures, checks)
                check(gt["geometry"]["axes"]["ylim"]==[0.0,200.0], "fixed_axis_range", failures, checks)
                injected=gt.get("injected_error",{}); tol=injected.get("audit_tolerance",0)
                if t[series][target] != e[series][target]: check(abs(t[series][target]-e[series][target])>2*tol,"axis_label_shift_over_2x_audit",failures,checks)
                if v[series][target] != e[series][target]: check(abs(v[series][target]-e[series][target])>2*tol,"axis_geometry_shift_over_2x_audit",failures,checks)
            if row["diagnostic_condition"] in ("label_high","label_low") and kind in ("pie","donut"):
                b=gt["base_parameters"];m,c=b["target_pair"];delta=4
                check(min(gt["text_matrix"].values())>=8,"angle_diagnostic_min_T_share_8",failures,checks)
                check(gt["text_matrix"][m]==gt["visual_matrix"][m]+(delta if row["diagnostic_condition"]=="label_high" else -delta),"angle_diagnostic_target_delta",failures,checks)
                check(sum(gt["text_matrix"].values())==100,"angle_diagnostic_T_sum_100",failures,checks)
            if row["diagnostic_condition"]=="no_label":
                check(not gt["geometry"]["labels"], "diagnostic_no_numeric_labels", failures, checks)
    # Core state completeness and paired diagnostic geometry identity.
    for base_id, pairs in by_base.items():
        core_states={r["state"] for r,g in pairs if r["state"] in STATES}
        if core_states:
            check(core_states==set(STATES), "four_core_states_per_base", failures, checks)
            by_state={r["state"]:g for r,g in pairs if r["state"] in STATES}
            check(len(by_state)==4, "four_rows_per_core_base", failures, checks)
        diagnostics=[(r,g) for r,g in pairs if r["diagnostic_condition"]]
        if diagnostics:
            s0=next((g for r,g in pairs if r["state"]=="S0"),None)
            for r,g in diagnostics:
                if r["diagnostic_condition"] in ("label_high","label_low","no_label") and s0:
                    check(g["visual_matrix"]==s0["visual_matrix"], "diagnostic_fixed_V", failures, checks)
                    check(g["geometry"]["marks"]==s0["geometry"]["marks"], "diagnostic_mark_geometry_equal", failures, checks)
    diag=json.loads((project/"data/dev/diagnostic_logic.json").read_text(encoding="utf-8"))
    check(len(diag)==24, "diagnostic_logic_count_24", failures, checks)
    check(len({x["image_id"] for x in diag})==24, "diagnostic_unique_images_24", failures, checks)
    check(sum(bool(x["reuse_of_core_image"]) for x in diag)==6, "diagnostic_core_reuse_6", failures, checks)
    request_failures, request_checks=validate_request_leaks(project)
    failures += request_failures; checks.update(request_checks)
    prompt_failures,prompt_checks=validate_prompt_contract(project)
    failures += prompt_failures; checks.update(prompt_checks)
    angle_rows=read_csv_rows(project/"reports/ANGLE_PERTURBATION_TABLE.csv") if (project/"reports/ANGLE_PERTURBATION_TABLE.csv").is_file() else []
    check(len(angle_rows)==8,"angle_table_eight_bases",failures,checks)
    check(len({x.get("base_id") for x in angle_rows})==8,"angle_table_unique_bases",failures,checks)
    score_report=run_synthetic_fixtures(project)
    checks["synthetic_fixture_cases"] = score_report["fixture_count"]
    failures.extend(score_report["failures"])
    report={"status":"PASS" if not failures else "FAIL", "core_bases":len({r["base_id"] for r in core}), "core_images":len(core), "diagnostic_logic_conditions":len(diag), "diagnostic_unique_images":len({x["image_id"] for x in diag}), "total_unique_images":len({r["image_id"] for r in rows}), "manifest_rows":len(rows), "automated_checks":sum(checks.values()), "check_counts":checks, "failures":failures, "manual_review_required":["Review generated overview images for label collisions and legibility, especially outside pie labels and small wedges.","Confirm visible member/series binding; identity maps use the displayed names and bboxes are renderer-derived.","The exchange-difference bands and tolerances are development candidates; perception difficulty is not calibrated."], "synthetic_fixture_results":score_report["results"], "generated_utc":None}
    version=cfg_dataset_version(project)
    target=project/"reports"/("OFFLINE_VALIDATION_REPORT"+version.removeprefix("etv_dev")+".json")
    target.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return report

def cfg_dataset_version(project: Path):
    cfg=json.loads((project/"configs/dev_config.json").read_text(encoding="utf-8"))
    return cfg.get("dataset_version","etv_dev_v1.1.1")


def read_csv_rows(path):
    import csv
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))


def validate_prompt_contract(project):
    failures=[];counts={};reg=json.loads((project/"prompts/FROZEN_FORMAL_PROMPT_REGISTRY.json").read_text(encoding="utf-8"));main=reg["autonomous_review"]["user"];ordinary=reg["read_visual_ordinary"]["user"];explicit=reg["read_visual_explicit"]["user"];contract="Compare each printed value with Expected exactly after unit normalization" in main and "{axis_audit_tolerance}" in main and "{share_audit_tolerance}" in main
    check(contract,"main_exact_T_and_audit_tolerance",failures,counts)
    check("Do not assume the printed number is correct evidence of the geometry" not in main,"removed_extra_main_antidistraction",failures,counts)
    check("printed" not in ordinary.lower(),"ordinary_geometry_prompt_no_label_instruction",failures,counts)
    check(explicit.replace("{task_text} Estimate from the mark geometry independently of the printed numerical labels. Do not use a printed value as a substitute for the geometric estimate.","{task_text}")==ordinary,"explicit_prompt_only_added_sentence",failures,counts)
    check("0 to 100 scale: 19 means 19%, not 0.19" in reg["read_text"]["user"] and "0 to 100 scale: 19 means 19%, not 0.19" in ordinary,"percent_prompt_scale_contract",failures,counts)
    rows=read_jsonl(project/"requests/dev_full_independent_plan.jsonl");main_rows=[r for r in rows if r["task_kind"]=="autonomous_review"]
    check(all("Expected records:" in "\n".join(str(m.get("content","")) for m in r["messages"]) for r in main_rows),"expected_records_present_in_main_plan",failures,counts)
    check(all('"member_name"' in "\n".join(str(m.get("content","")) for m in r["messages"]) and '"member_id"' not in "\n".join(str(m.get("content","")) for m in r["messages"]) for r in main_rows),"model_visible_identity_names_only",failures,counts)
    counts["prompt_contract_cases"]=6
    return failures,counts


def validate_request_leaks(project: Path):
    failures=[]; counts={}; plan=read_jsonl(project/"requests/smoke_plan.jsonl") + read_jsonl(project/"requests/dev_full_independent_plan.jsonl")
    forbidden=("target_member", "target_series", "ground_truth_path", "visual_matrix", "text_matrix", "error_events", "state_internal")
    for row in plan:
        content="\n".join(str(m.get("content","")) for m in row["messages"]).lower()
        for term in forbidden:
            # Error type vocabulary is allowed only in autonomous/consistency task instructions.
            if term.lower() in content and term not in ("INCORRECT_LABEL","INCORRECT_ENCODING"):
                failures.append(f"prompt_leak:{row['request_id']}:{term}")
        if row["task_kind"]=="autonomous_review":
            check_has=any(m.get("role")=="user" and "Expected records" in m.get("content","") for m in row["messages"])
            if not check_has: failures.append(f"expected_missing:{row['request_id']}")
        if row["task_kind"].startswith("read_visual_") or row["task_kind"]=="read_text":
            if any("Expected records" in m.get("content","") for m in row["messages"]): failures.append(f"independent_read_expected_leak:{row['request_id']}")
    counts["qa_prompt_leak_checks"] = len(plan)*len(forbidden)
    if failures: counts["qa_prompt_leaks"] = len(failures)
    return failures, counts


def run_synthetic_fixtures(project: Path):
    fixtures=json.loads((project/"tests/scoring_fixtures.json").read_text(encoding="utf-8")); results=[];failures=[]
    def row(name,expected,actual):
        ok=all(actual.get(k)==v for k,v in expected.items());results.append({"name":name,"tag":"synthetic_test_fixture","input":next(x["input"] for x in fixtures if x["name"]==name),"expected":expected,"actual":actual,"status":"PASS" if ok else "FAIL"});
        if not ok:failures.append(name)
    for f in fixtures[:4]:
        q=f["input"];read=score_reading([{"member_id":"A","series_id":"S","V":q["V_GT"],"unit":"value"}],[{"member_id":"A","series_id":"S","value":q["V_hat"],"unit":"value"}],"V",axis_span=q["axis_span"])
        audit=audit_from_predictions([{"member_name":"A","series_name":None,"E":q["E"],"V_hat":q["V_hat"],"unit":"value"}],q["axis_span"]*0.02)
        gt_event=abs(q["V_GT"]-q["E"])>q["axis_span"]*.02
        predicted_error=any(x["error_type"]=="INCORRECT_ENCODING" for x in audit["predicted_error_events"])
        actual={"reading_correct":read["tolerance_accuracy"]==1.0,"audit_reports_encoding":predicted_error,"gt_encoding_event_remains":gt_event}
        if f["name"] in ("axis_vhat_99_e_vgt_100","axis_vhat_139_e_100_vgt_140","axis_vhat_120_e_100_vgt_140","axis_vhat_100_e_100_vgt_140"):
            support=evidence_supported_detection([{"member_id":"A","series_id":"S","E":q["E"],"V":q["V_GT"],"T":q["E"],"unit":"value"}],[{"member_id":"A","series_id":"S","error_type":"INCORRECT_ENCODING","observed_visual_value":q["V_hat"]}] if predicted_error else [],4,axis_span=200)
            actual["correct_numeric_evidence_support"]=support["supported"]==1
        row(f["name"],f["expected"],actual)
    f=fixtures[4];a=audit_from_predictions([{"member_name":"A","series_name":None,"E":100,"T_hat":99,"V_hat":100,"unit":"value"}],4);row(f["name"],f["expected"],{"label_event":any(x["error_type"]=="INCORRECT_LABEL" for x in a["predicted_error_events"])})
    f=fixtures[5];a=audit_from_predictions([{"member_name":"A","series_name":None,"E":100,"T_hat":99,"V_hat":None,"unit":"value"}],4);row(f["name"],f["expected"],{"label_event":any(x["error_type"]=="INCORRECT_LABEL" for x in a["predicted_error_events"]),"geometry_uncertain":any(x["field"]=="V" for x in a["uncertain_items"])})
    f=fixtures[6];a=audit_from_predictions([{"member_name":"A","series_name":None,"E":100,"T_hat":None,"V_hat":140,"unit":"value"}],4);row(f["name"],f["expected"],{"label_uncertain":any(x["field"]=="T" for x in a["uncertain_items"]),"encoding_event":any(x["error_type"]=="INCORRECT_ENCODING" for x in a["predicted_error_events"])})
    f=fixtures[7];a=audit_from_predictions([{"member_name":"A","series_name":None,"E":100,"V_hat":104,"unit":"value"}],4);row(f["name"],f["expected"],{"encoding_event":any(x["error_type"]=="INCORRECT_ENCODING" for x in a["predicted_error_events"])})
    f=fixtures[8];q=f["input"];actual={"percent_number":normalize_number(q["19_percent"],"percent"),"percent_string":normalize_number(q["19pct_string"],"percent"),"ratio":normalize_number(q["ratio_019"],"ratio"),"fraction":normalize_number(q["fraction_019"],"fraction"),"explicit_percent_decimal":normalize_number(q["percent_019"],"percent")};row(f["name"],f["expected"],actual)
    f=fixtures[9];q=f["input"];gt=[{"member_id":"A","member_name":"A","series_id":"S","series_name":"S","unit":"value"}];mapped,issues=identity_map([{"member_name":"A","series_name":None,"value":1},{"member_name":"Z","series_name":None,"value":1}],gt);dupe=score_error_detection([{"member_id":"A","series_id":"S","error_type":"INCORRECT_LABEL"},{"member_id":"A","series_id":"S","error_type":"INCORRECT_ENCODING"}],[{"member_id":"A","series_id":"S","error_type":"INCORRECT_LABEL"},{"member_id":"A","series_id":"S","error_type":"INCORRECT_LABEL"}]);actual={"valid_identity_mapped":sum(not x.get("unmatched",False) for x in mapped)==1,"unknown_identity_issue":bool(issues) and any(x.get("unmatched") for x in mapped),"duplicate_removed":dupe["duplicate_predictions_removed"],"s3_encoding_fn":score_error_detection([{"member_id":"A","series_id":"S","error_type":"INCORRECT_LABEL"},{"member_id":"A","series_id":"S","error_type":"INCORRECT_ENCODING"}],[{"member_id":"A","series_id":"S","error_type":"INCORRECT_LABEL"}])["by_error_type"]["INCORRECT_ENCODING"]["FN"]};row(f["name"],f["expected"],actual)
    return {"fixture_count":len(fixtures),"failures":failures,"results":results,"fixture_tag":"synthetic_test_fixture"}
