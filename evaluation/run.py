"""Score external predictions against the packaged synthetic image-level JSONL."""
import argparse, csv, json
from pathlib import Path
from .evaluate import parse_task_response, score_response_record, aggregate_detection

def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metadata",required=True,help="synthetic metadata_dev.jsonl or metadata_test.jsonl")
    ap.add_argument("--predictions",required=True,help="JSONL with model_id, image_id, task_kind and response")
    ap.add_argument("--output",required=True,help="output directory")
    args=ap.parse_args()
    truth=read_jsonl(args.metadata); gt={r["image_id"]:r for r in truth}
    if len(gt)!=len(truth): raise ValueError("duplicate ground-truth image_id")
    predictions=read_jsonl(args.predictions); seen=set(); rows=[]; groups={}
    for p in predictions:
        key=(p["model_id"],p["image_id"],p["task_kind"])
        if key in seen: raise ValueError("duplicate model/image/task: "+repr(key))
        seen.add(key)
        if p["image_id"] not in gt: raise ValueError("unknown image_id: "+p["image_id"])
        g=gt[p["image_id"]]; obj,status,error=parse_task_response(p["task_kind"],p.get("response"),p.get("finish_reason"))
        # Restrict to clean-valid: never score truncated responses.
        record={"event_type":"response","task_kind":p["task_kind"],"parsed_result":obj,"parse_status":status,"schema_validity":error is None}
        limits=g.get("axis_limits")
        if isinstance(limits,dict):
            bounds=limits.get(str(limits.get("numeric_axis", ""))+"lim")
        else:
            bounds=limits
        span=(abs(float(bounds[1])-float(bounds[0])) if isinstance(bounds,list) and len(bounds)==2 else None)
        if p["task_kind"].startswith("read_") and p["task_kind"]!="read_text" and any(v.get("unit")!="percent" for v in g.get("values",[])) and not span:
            raise ValueError("numeric axis span unavailable for "+p["image_id"])
        scored=score_response_record(record,g,span) if status=="clean_valid" else {"valid":0,"failure_class":status}
        row={"model_id":key[0],"image_id":key[1],"task_kind":key[2],"subtype":g.get("chart_type"),"state":g.get("state"),"parse_status":status,"result":scored}
        rows.append(row);groups.setdefault((key[0],key[2],g.get("chart_type")),[]).append(scored)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    with (out/"per_image.jsonl").open("w",encoding="utf-8") as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False)+"\n")
    with (out/"detection_by_subtype.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f);w.writerow(["model_id","task_kind","subtype","submitted","valid","error_type","TP","FP","FN","precision","recall","f1"])
        for (model,task,subtype),values in sorted(groups.items()):
            if task!="autonomous_review":continue
            a=aggregate_detection(values)
            for et,metrics in a["by_error_type"].items():w.writerow([model,task,subtype,len(values),a["valid"],et,*[metrics[k] for k in ("TP","FP","FN","precision","recall","f1")]])
    print(json.dumps({"records":len(rows),"valid":sum(r["result"].get("valid",0) for r in rows),"output":str(out)}))

if __name__=="__main__":main()
