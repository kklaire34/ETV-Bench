"""ETV versioned scoring: GT truth, numeric reading, and evidence audit are separate."""
from __future__ import annotations
import json, math, re
from collections import Counter
from typing import Any
TYPES=("INCORRECT_LABEL","INCORRECT_ENCODING")

def _event_key(x): return (str(x.get("member_id","")),str(x.get("series_id","")),str(x.get("error_type","")))
def _metric(tp,fp,fn):
 p=tp/(tp+fp) if tp+fp else None;r=tp/(tp+fn) if tp+fn else None
 return {"TP":tp,"FP":fp,"FN":fn,"precision":p,"recall":r,"f1":None if p is None and r is None else (2*p*r/(p+r) if p is not None and r is not None and p+r else 0.0)}
def score_error_detection(gt_events,predicted,valid=True):
 gt={_event_key(x) for x in gt_events if x.get("error_type") in TYPES}; raw=[]; unmatched=[]
 for i,x in enumerate(predicted):
  if x.get("error_type") not in TYPES: continue
  if x.get("unmatched") or not x.get("member_id") or not x.get("series_id"):
   norm=lambda value:" ".join(str(value or "").strip().casefold().split())
   raw.append(("__UNMATCHED__"+norm(x.get("member_name_raw",x.get("member_name"))),"__UNMATCHED__"+norm(x.get("series_name_raw",x.get("series_name"))),str(x["error_type"])))
   unmatched.append({"raw_index":x.get("raw_index",i),"member_name_raw":x.get("member_name_raw",x.get("member_name")),"series_name_raw":x.get("series_name_raw",x.get("series_name")),"error_type":x.get("error_type"),"identity_issue":x.get("identity_issue"),"unmatched_reason":x.get("unmatched_reason","unknown_or_ambiguous_identity")})
  else: raw.append(_event_key(x))
 counts=Counter(raw);pred=set(raw)
 return {"status":"valid" if valid else "invalid_or_unparsed","gt_event_count":len(gt),"predicted_unique_event_count":len(pred),"duplicate_predictions_removed":sum(n-1 for n in counts.values() if n>1),"unmatched_predictions":unmatched,"by_error_type":{et:_metric(len({x for x in gt if x[2]==et}&{x for x in pred if x[2]==et}),len({x for x in pred if x[2]==et}-{x for x in gt if x[2]==et}),len({x for x in gt if x[2]==et}-{x for x in pred if x[2]==et})) for et in TYPES},"image_has_error_gt":bool(gt),"image_has_error_pred":bool(pred),"image_error_presence_correct":bool(gt)==bool(pred) if valid else None,"exact_error_set_correct":gt==pred and not unmatched if valid else None,"gt_keys":sorted(gt),"predicted_keys":sorted(pred)}

def normalize_number(value:Any,unit:str|None=None,default_unit:str|None=None):
 """Convert explicitly declared proportion/fraction to pp; never infer scale from GT."""
 if value is None or isinstance(value,bool):return None
 u=(unit or default_unit or "").strip().lower()
 if isinstance(value,(int,float)): n=float(value)
 elif isinstance(value,str):
  s=value.strip().replace(",","")
  if not s or s.lower() in {"null","n/a","unknown"}:return None
  has_pct=s.endswith("%");s=s[:-1].strip() if has_pct else s
  if not re.fullmatch(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?",s):return None
  n=float(s)
  if has_pct:return n
 else:return None
 if not math.isfinite(n):return None
 if u in {"ratio","proportion","fraction"}:n*=100
 return n

def score_reading(gt_items,predicted_items,task,axis_span=None,tolerance_axis_ratio=0.02,tolerance_share_pp=2.0,default_unit_by_truth=True):
 # Caller supplies identity-resolved items. Missing unit uses task contract and is reported as a format issue.
 pred={(str(x.get("member_id")),str(x.get("series_id"))):x for x in predicted_items};rows=[]
 for truth in gt_items:
  key=(str(truth.get("member_id")),str(truth.get("series_id")));field="T" if task=="T" else "V";unit=truth.get("unit");p=pred.get(key,{})
  expected=normalize_number(truth.get(field),unit); pred_unit=p.get("unit"); default=unit if default_unit_by_truth else None
  actual=normalize_number(p.get("value"),pred_unit,default)
  format_issue="missing_unit_assumed_task_contract" if p and pred_unit is None and p.get("value") is not None else None
  diff=abs(actual-expected) if actual is not None and expected is not None else None
  tolerance=(1e-9 if task=="T" else (tolerance_share_pp if unit=="percent" else (axis_span or 0)*tolerance_axis_ratio))
  within=None if diff is None else (diff<=tolerance if task!="T" else diff<=1e-9)
  rows.append({"member_id":key[0],"series_id":key[1],"truth":expected,"prediction":actual,"absolute_error":diff,"normalized_axis_error":diff/axis_span if diff is not None and axis_span else None,"within_tolerance":within,"tolerance":tolerance,"missing_or_unparseable":actual is None,"format_issue":format_issue})
 valid=[x for x in rows if x["absolute_error"] is not None]
 return {"task":task,"planned":len(gt_items),"returned_valid":len(valid),"coverage":len(valid)/len(gt_items) if gt_items else 0.0,"mae":sum(x["absolute_error"] for x in valid)/len(valid) if valid else None,"tolerance_accuracy":sum(x["within_tolerance"] is True for x in valid)/len(valid) if valid else None,"items":rows}

def audit_from_predictions(values,audit_tolerance,unit="value"):
 """Apply E-vs-T/V audit independently. Null/unparseable evidence stays uncertain."""
 events=[];uncertain=[];rows=[]
 for x in values:
  name=x.get("member_name",x.get("member_id"));series=x.get("series_name",x.get("series_id"));e=normalize_number(x.get("E"),x.get("unit",unit));t=normalize_number(x.get("T_hat",x.get("T")),x.get("unit",unit));v=normalize_number(x.get("V_hat",x.get("V")),x.get("unit",unit))
  if e is None:
   uncertain.append({"member_name":name,"series_name":series,"field":"E","reason":"expected value missing or unparsable"});rows.append({"member_name":name,"series_name":series,"status":"missing_E"});continue
  if t is None: uncertain.append({"member_name":name,"series_name":series,"field":"T","reason":"printed value missing or unparsable"})
  elif abs(t-e)>1e-9: events.append({"member_name":name,"series_name":series,"error_type":"INCORRECT_LABEL"})
  if v is None: uncertain.append({"member_name":name,"series_name":series,"field":"V","reason":"visual value missing or unparsable"})
  elif abs(v-e)>audit_tolerance+1e-12: events.append({"member_name":name,"series_name":series,"error_type":"INCORRECT_ENCODING"})
  rows.append({"member_name":name,"series_name":series,"E":e,"T_hat":t,"V_hat":v,"audit_tolerance":audit_tolerance,"label_judgment":"uncertain" if t is None else ("correct" if abs(t-e)<=1e-9 else "incorrect"),"geometry_judgment":"uncertain" if v is None else ("correct" if abs(v-e)<=audit_tolerance+1e-12 else "incorrect")})
 return {"predicted_error_events":events,"uncertain_items":uncertain,"comparisons":rows}

def deterministic_consistency(values,audit_tolerance=0.0):
 return {"comparison_basis":"supplied_values_with_exact_T_and_tolerance_V","audit_result":audit_from_predictions(values,audit_tolerance),"input_values":values}

def identity_map(predictions,gt_items):
 """Map visible output names to IDs exactly after deterministic whitespace/case normalization."""
 norm=lambda x:" ".join(str(x or "").strip().casefold().split())
 member_names={norm(x["member_name"]):set() for x in gt_items};series_names={norm(x["series_name"]):set() for x in gt_items}
 for x in gt_items:member_names.setdefault(norm(x["member_name"]),set()).add(x["member_id"]);series_names.setdefault(norm(x["series_name"]),set()).add(x["series_id"])
 single=len(series_names)==1;out=[];issues=[]
 for i,row in enumerate(predictions):
  mn=norm(row.get("member_name"));sn=norm(row.get("series_name"))
  mids=member_names.get(mn,set());sids=(set(next(iter(series_names.values()))) if single and row.get("series_name") is None else series_names.get(sn,set()))
  if len(mids)!=1 or len(sids)!=1:
   issue={"row_index":i,"member_name_raw":row.get("member_name"),"series_name_raw":row.get("series_name"),"issue":"unknown_or_ambiguous_identity","member_matches":sorted(mids),"series_matches":sorted(sids)};issues.append(issue)
   out.append({**row,"member_id":None,"series_id":None,"raw_index":i,"raw_identity":{"member_name":row.get("member_name"),"series_name":row.get("series_name")},"unmatched":True,"identity_issue":issue["issue"],"unmatched_reason":"member_unknown_or_ambiguous" if len(mids)!=1 else "series_unknown_or_ambiguous"})
   continue
  out.append({**row,"member_id":next(iter(mids)),"series_id":next(iter(sids)),"raw_index":i,"raw_identity":{"member_name":row.get("member_name"),"series_name":row.get("series_name")}})
 # Same-identity equal values are deduped; conflicting values invalidate that field.
 bykey={};clean=[]
 for x in out:
  if x.get("unmatched"): clean.append(x);continue
  if "value" not in x: clean.append(x);continue
  key=(x["member_id"],x["series_id"]); bykey.setdefault(key,[]).append(x)
 for key,items in bykey.items():
  if len(items)==1: clean.append(items[0]);continue
  truth_unit=next((g.get("unit") for g in gt_items if (g.get("member_id"),g.get("series_id"))==key),None)
  vals={(normalize_number(z.get("value"),z.get("unit"),truth_unit),"unparseable" if normalize_number(z.get("value"),z.get("unit"),truth_unit) is None else "numeric") for z in items}
  if len(vals)==1: clean.append({**items[0],"duplicate_count":len(items)-1})
  else:
   conflict={**items[0],"value":None,"unit":items[0].get("unit"),"conflict":True,"conflict_raw_values":[{"value":z.get("value"),"unit":z.get("unit"),"raw_index":z.get("raw_index")} for z in items]};clean.append(conflict);issues.append({"issue":"conflicting_duplicate_values","member_id":key[0],"series_id":key[1],"raw_values":conflict["conflict_raw_values"]})
 return clean,issues

def evidence_supported_detection(gt_values,predicted_errors,audit_tolerance,axis_span=None,read_tolerance_ratio=.02,read_tolerance_share_pp=2.0):
 lookup={(x["member_id"],x["series_id"]):x for x in gt_values};rows=[]
 for p in predicted_errors:
  key=(str(p.get("member_id")),str(p.get("series_id")));truth=lookup.get(key);et=p.get("error_type");field="T" if et=="INCORRECT_LABEL" else "V" if et=="INCORRECT_ENCODING" else None;obskey="observed_text_value" if field=="T" else "observed_visual_value"
  if not truth or not field:rows.append({"key":key,"error_type":et,"status":"unmatched_event_or_type","supported":False});continue
  actual=normalize_number(p.get(obskey),truth.get("unit"));truth_obs=normalize_number(truth.get(field),truth.get("unit"));e=normalize_number(truth.get("E"),truth.get("unit"));tol=read_tolerance_share_pp if truth.get("unit")=="percent" else (axis_span or 0)*read_tolerance_ratio
  if actual is None or truth_obs is None or e is None:rows.append({"key":key,"error_type":et,"status":"missing_evidence_value","supported":None});continue
  actual_event=(abs(actual-e)>1e-9) if field=="T" else abs(actual-e)>audit_tolerance+1e-12
  gt_event=(abs(truth_obs-e)>1e-9) if field=="T" else abs(truth_obs-e)>audit_tolerance+1e-12
  read_correct=abs(actual-truth_obs)<= (1e-9 if field=="T" else tol)
  rows.append({"key":key,"error_type":et,"status":"scored","supported":bool(actual_event and gt_event and read_correct),"predicted_rule_finds_error":actual_event,"gt_has_error":gt_event,"numeric_observation_matches_gt":read_correct,"absolute_error_to_gt_observation":abs(actual-truth_obs),"read_tolerance":tol,"audit_tolerance":audit_tolerance})
 scored=[x for x in rows if x["supported"] is not None]
 return {"predicted_error_events":len(predicted_errors),"evidence_values_scored":len(scored),"supported":sum(x["supported"] is True for x in scored),"unsupported":sum(x["supported"] is False for x in scored),"unscorable":len(rows)-len(scored),"support_rate":sum(x["supported"] is True for x in scored)/len(scored) if scored else None,"items":rows}

def score_response_record(record,gt,axis_span=None):
 status=record.get("parse_status","unknown")
 if not is_structured_response_valid(record) or not isinstance(record.get("parsed_result"),dict):return {"planned":1,"returned":int(record.get("event_type")=="response"),"valid":0,"failure_class":status}
 parsed=record["parsed_result"];kind=record.get("task_kind")
 if kind.startswith("read_"):
  mapped,issues=identity_map(parsed.get("items",[]),gt["values"]);reading=score_reading(gt["values"],mapped,"T" if kind=="read_text" else "V",axis_span)
  return {"valid":1,"identity_issues":issues,"reading":reading}
 mapped,issues=identity_map(parsed.get("errors",[]),gt["values"])
 det=score_error_detection(gt.get("error_events",[]),mapped)
 return {"valid":1,"identity_issues":issues,"error_detection":det}

def aggregate_detection(scored_images):
 valid=[x for x in scored_images if x.get("valid") and x.get("error_detection")];by_type={}
 for et in TYPES:
  tp=sum(x["error_detection"]["by_error_type"][et]["TP"] for x in valid);fp=sum(x["error_detection"]["by_error_type"][et]["FP"] for x in valid);fn=sum(x["error_detection"]["by_error_type"][et]["FN"] for x in valid);by_type[et]=_metric(tp,fp,fn)
 normals=[x for x in valid if not x["error_detection"]["image_has_error_gt"]];false=sum(x["error_detection"]["image_has_error_pred"] for x in normals)
 return {"planned":len(scored_images),"valid":len(valid),"coverage":len(valid)/len(scored_images) if scored_images else 0.0,"by_error_type":by_type,"normal_images":len(normals),"normal_image_false_positives":false,"normal_image_false_positive_rate":false/len(normals) if normals else None,"image_error_presence_accuracy":sum(x["error_detection"]["image_error_presence_correct"] is True for x in valid)/len(valid) if valid else None,"exact_error_set_accuracy":sum(x["error_detection"]["exact_error_set_correct"] is True for x in valid)/len(valid) if valid else None}

def parse_json_response(text):
 if text is None:return None,"empty_output"
 if not isinstance(text,str):text=json.dumps(text,ensure_ascii=False)
 if not text.strip():return None,"empty_output"
 try:
  obj=json.loads(text)
  return obj,"valid"
 except json.JSONDecodeError:pass
 m=re.search(r"```(?:json)?\s*(\{.*?\})\s*```",text,flags=re.S|re.I)
 if m:
  try:
   obj=json.loads(m.group(1))
   return obj,"valid"
  except json.JSONDecodeError:pass
 return None,"invalid_json"

def validate_task_payload(task_kind,obj):
 if not isinstance(obj,dict):return False,"top_level_not_object"
 if task_kind.startswith("read_"):
  if not isinstance(obj.get("items"),list):return False,"missing_items_array"
  return (True,None) if all(isinstance(x,dict) and "member_name" in x and "series_name" in x and "value" in x for x in obj["items"]) else (False,"read_item_schema_error")
 if task_kind=="autonomous_review" or task_kind in {"oracle_t_v","predicted_t_v_consistency","predicted_t_oracle_v_consistency"}:
  if not isinstance(obj.get("errors"),list):return False,"missing_errors_array"
  if task_kind in {"autonomous_review","oracle_t_v","predicted_t_v_consistency","predicted_t_oracle_v_consistency"} and not isinstance(obj.get("uncertain_items"),list):return False,"missing_uncertain_items_array"
  for row in obj["errors"]:
   required=("member_name","series_name","error_type","observed_text_value","observed_visual_value","brief_evidence") if task_kind=="autonomous_review" else ("member_name","series_name","error_type")
   if not isinstance(row,dict) or row.get("error_type") not in TYPES or any(k not in row for k in required):return False,"error_item_schema_error"
  if task_kind in {"autonomous_review","oracle_t_v","predicted_t_v_consistency","predicted_t_oracle_v_consistency"} and any(not isinstance(x,dict) or any(k not in x for k in ("member_name","series_name","reason")) for x in obj["uncertain_items"]):return False,"uncertain_item_schema_error"
  return True,None
 return False,"unknown_task_kind"

def parse_task_response(task_kind, content, finish_reason=None):
 """Return parsed value, explicit completion/parse status, and schema detail."""
 truncated=finish_reason=="length"
 if content is None or (isinstance(content,str) and not content.strip()):
  return None,"truncated_invalid" if truncated else "empty_output",None
 text=content if isinstance(content,str) else json.dumps(content,ensure_ascii=False)
 parsed,status=parse_json_response(text)
 if status!="valid":
  return None,"truncated_invalid" if truncated else "invalid_json",None
 valid,schema_error=validate_task_payload(task_kind,parsed)
 if not valid:
  return parsed,"truncated_invalid" if truncated else "schema_error",schema_error
 return parsed,"truncated_parse_valid" if truncated else "clean_valid",None

def is_structured_response_valid(record):
 """Backward-compatible predicate for parsed/schema-valid response records."""
 return record.get("parse_status") in {"valid","clean_valid","truncated_parse_valid"} and record.get("schema_validity",True) is not False

def response_quality_stats(records):
 """Report parse success and clean completion separately; truncation is never hidden."""
 returned=[x for x in records if x.get("event_type", "response")=="response"]
 parse_ok=[x for x in returned if is_structured_response_valid(x)]
 clean=[x for x in parse_ok if x.get("parse_status") in {"valid","clean_valid"} and x.get("finish_reason")!="length" and not x.get("truncation_risk")]
 risks=[x for x in returned if x.get("truncation_risk") or x.get("finish_reason")=="length"]
 counts=Counter(x.get("parse_status","unknown") for x in returned)
 return {"structured_response_parse_success":{"count":len(parse_ok),"denominator_returned":len(returned),"rate":len(parse_ok)/len(returned) if returned else None},"clean_completion":{"count":len(clean),"denominator_returned":len(returned),"rate":len(clean)/len(returned) if returned else None},"parse_status_counts":dict(counts),"truncation_risk_count":len(risks),"truncation_risk_samples":[{"request_id":x.get("request_id"),"request_key":x.get("request_key"),"model_id":x.get("model_id"),"finish_reason":x.get("finish_reason"),"parse_status":x.get("parse_status"),"completion_tokens":x.get("completion_tokens"),"reasoning_tokens":x.get("reasoning_tokens")} for x in risks]}
