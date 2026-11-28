"""Verify dataset files against the bundled SHA-256 inventory."""
import argparse,csv,hashlib
from pathlib import Path
def main():
 p=argparse.ArgumentParser();p.add_argument("dataset");p.add_argument("--manifest",default=str(Path(__file__).resolve().parents[1]/"docs/dataset_sha256.csv"));a=p.parse_args();root=Path(a.dataset);errors=[];count=0
 with open(a.manifest,encoding="utf-8",newline="") as f:
  for r in csv.DictReader(f):
   q=root/r["relative_path"];count+=1
   if not q.is_file():errors.append("missing "+r["relative_path"]);continue
   if q.stat().st_size!=int(r["bytes"]) or hashlib.sha256(q.read_bytes()).hexdigest()!=r["sha256"]:errors.append("mismatch "+r["relative_path"])
 print("checked",count,"errors",len(errors));[print(x) for x in errors]
 if errors:raise SystemExit(1)
if __name__=="__main__":main()
