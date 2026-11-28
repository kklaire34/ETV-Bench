"""Preparation and guarded rendering entry for the formal 12-chart ETV benchmark.

This module builds deterministic multi-base manifests and validates their E/T/V
semantics. It reuses chart_pilot's already-reviewed renderer functions when the
explicit render mode is eventually enabled.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import random
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "formal_benchmark" / "preparation_v2"
STATES = ("S0", "S1", "S2", "S3")
CHARTS = ("L1", "L2", "L3", "L4", "L5", "L6", "P1", "P2", "P3", "P4", "A1", "A2")
LEVELS = ("Small", "Medium", "Large")
DIRECTIONS = ("Positive", "Negative")
COMPLEXITIES = ("Low", "High")
DISTROS = ("well_separated", "near_equal", "outlier")
AXIS_MAG = {"Small": 0.10, "Medium": 0.20, "Large": 0.30}
ANGLE_MAG = {"Small": 0.30, "Medium": 0.60, "Large": 1.00}
AXIS = (0, 200)
MAX_ATTEMPTS = 500
MIN_WEDGE_SHARE = 3
ANGLE_SHARE_RANGES = {"Low":(15,30),"High":(15,24)}
NEAR_DUP_THRESHOLD = 0.005
DISTRIBUTION_RULES = {}
_ANGLE_DISTRIBUTION_RULES = {}
_HISTORICAL_VALUE_IDS: set[str] | None = None


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def get_registry() -> dict[str, dict]:
    pilot = read_json(ROOT / "calibration/chart_generation_pilot_v1/config/pilot_config.json")
    angle = read_json(ROOT / "calibration/angle_magnitude_pilot_v2/config/angle_pilot_config.json")
    out = {x["type_id"]: dict(x) for x in pilot["chart_subtypes"] if x["type_id"] not in ("A1", "A2")}
    out.update({x["type_id"]: dict(x) for x in angle["chart_subtypes"]})
    return out


STRUCTURE_RANGES = {}

def shape(chart: str, complexity: str, rng: random.Random) -> tuple[int, int]:
    aliases={"L1":"L1_L2","L2":"L1_L2","L3":"L3_L4","L4":"L3_L4","L5":"L5_L6","L6":"L5_L6","P1":"P1_P2","P2":"P1_P2","P3":"P3_P4","P4":"P3_P4","A1":"A1_A2","A2":"A1_A2"}
    ranges=STRUCTURE_RANGES
    if chart in ranges:
        lo=ranges[chart]["high" if complexity=="High" else "low"]
    else:
        fallback={"L1_L2":{"low":[3,5],"high":[7,10]},"L3_L4":{"low":[3,4,2],"high":[5,7,3]},"L5_L6":{"low":[3,4,2],"high":[5,6,3]},"P1_P2":{"low":[4,5],"high":[8,10]},"P3_P4":{"low":[3,4,2],"high":[5,7,3]},"A1_A2":{"low":[4,5],"high":[6,8]}}
        lo=fallback[aliases[chart]]["high" if complexity=="High" else "low"]
    if len(lo)==3:
        n=rng.randint(lo[0],lo[1]); k=lo[2]
    else:
        n=rng.randint(lo[0],lo[1]); k=1
    if len(lo)==3:return n,int(lo[2])
    return n,1


def target_vector(n: int, kind: str, rng: random.Random, stack: bool = False, outlier_target_value: int | None = None, outlier_target_index: int | None = None) -> list[int]:
    """Sample genuinely varied, non-index-ordered vectors for the requested empirical class."""
    if kind == "near_equal":
        center=rng.randint(72,105) if not stack else rng.randint(60,76)
        span=12 if stack else 18
        vals=rng.sample(range(max(1,center-span//2),center+span//2+1),n)
    elif kind == "outlier":
        center=rng.randint(88,100) if not stack else rng.randint(62,72)
        vals=[rng.randint(center-5,center+5) for _ in range(n)]
        ix=(outlier_target_index if outlier_target_value is not None else rng.randrange(n))
        if outlier_target_value is not None: vals[ix]=outlier_target_value
        else: vals[ix]=(rng.randint(145,178) if not stack else rng.randint(92,110)) if rng.random()<0.5 else (rng.randint(8,15) if not stack else rng.randint(40,45))
    else:
        # Draw irregular gaps, then independently permute values over member identity.
        for _ in range(500):
            lo,hi=(54,126) if stack else (58,174)
            vals=sorted(rng.sample(range(lo,hi+1),n))
            min_gap=8 if stack else 12
            if min(b-a for a,b in zip(vals,vals[1:]))>=min_gap and vals[-1]-vals[0]>= (20 if stack else 30):
                break
        else: raise ValueError("well-separated sampling exhausted")
    if kind=="outlier" and outlier_target_value is not None:
        fixed=vals[outlier_target_index];rest=[v for i,v in enumerate(vals) if i!=outlier_target_index];rng.shuffle(rest);it=iter(rest);vals=[fixed if i==outlier_target_index else next(it) for i in range(n)]
    else:
        rng.shuffle(vals)
        if kind=="well_separated":
            tries=0
            while (vals==sorted(vals) or vals==sorted(vals,reverse=True)) and tries<50:
                rng.shuffle(vals);tries+=1
            if vals==sorted(vals) or vals==sorted(vals,reverse=True):raise ValueError("could not avoid monotonic member ordering")
    if distribution_label(vals,stack)!=kind: raise ValueError(f"empirical distribution mismatch: {kind}")
    return vals

def distribution_label(vals: list[float], stack: bool = False, family: str | None = None) -> str:
    ordered = sorted(vals)
    if family=="angle":
        rule=_ANGLE_DISTRIBUTION_RULES or {"near_equal_max_span":22,"high_outlier_min_share":40,"low_outlier_max_share":4,"outlier_remainder_max_span":18,"well_separated_min_span":30,"well_separated_min_gap":12}
        span=ordered[-1]-ordered[0]
        if span<=rule["near_equal_max_span"]:return "near_equal"
        for i,value in enumerate(vals):
            rest=vals[:i]+vals[i+1:]
            low_cut=rule["low_outlier_max_share"]
            low_gap=rule.get("low_outlier_min_gap",0)
            if rest and max(rest)-min(rest)<=rule["outlier_remainder_max_span"] and ((value<=low_cut and min(rest)-value>=low_gap) or (value>=rule["high_outlier_min_share"])):return "outlier"
        if span>=rule["well_separated_min_span"] and min(b-a for a,b in zip(ordered,ordered[1:]))>=rule["well_separated_min_gap"]:return "well_separated"
        return "unclassified"
    span = ordered[-1] - ordered[0]
    rules=DISTRIBUTION_RULES or {"near_equal":{"max_span_axis":22,"max_span_stack":18},"outlier":{"compact_span_axis":18,"compact_span_stack":12,"min_separation_axis":20,"min_separation_stack":18},"well_separated":{"min_span_axis":30,"min_span_stack":20,"min_gap_axis":12,"min_gap_stack":8,"min_iqr_axis":12,"min_iqr_stack":8}}
    near_cut=rules["near_equal"]["max_span_stack" if stack else "max_span_axis"]
    if span <= near_cut:
        return "near_equal"
    for i in range(len(vals)):
        rest = vals[:i] + vals[i+1:]
        if rest and max(rest)-min(rest) <= rules["outlier"]["compact_span_stack" if stack else "compact_span_axis"] and min(abs(vals[i]-v) for v in rest) >= rules["outlier"]["min_separation_stack" if stack else "min_separation_axis"]:
            return "outlier"
    q25=ordered[len(ordered)//4];q75=ordered[(3*len(ordered))//4]
    if len(ordered)<4:
        if span >= rules["well_separated"]["min_span_stack" if stack else "min_span_axis"] and min(b-a for a,b in zip(ordered,ordered[1:])) >= rules["well_separated"]["min_gap_stack" if stack else "min_gap_axis"]:
            return "well_separated"
    elif span >= rules["well_separated"]["min_span_stack" if stack else "min_span_axis"] and q75-q25 >= rules["well_separated"]["min_iqr_stack" if stack else "min_iqr_axis"]:
        return "well_separated"
    return "unclassified"


def angle_values(n: int, dist: str, target_ix: int, rng: random.Random, level: str, complexity: str) -> list[int]:
    comp_ix=(target_ix+1)%n
    lo,hi=ANGLE_SHARE_RANGES[complexity]
    for _ in range(30000):
        if dist=="near_equal":
            target=rng.randint(lo,min(hi,18)); comp=rng.randint(target+3,target+7)
            restn=n-2; rem=100-target-comp
            weights=[rng.randint(8,12) for _ in range(restn)]; den=sum(weights)
            rest=[max(1,round(rem*w/den)) for w in weights]
            while sum(rest)>rem: rest[max(range(len(rest)),key=lambda j:rest[j])]-=1
            while sum(rest)<rem: rest[rng.randrange(restn)]+=1
            vals=[0]*n; vals[target_ix]=target; vals[comp_ix]=comp
            for j,ix in enumerate([i for i in range(n) if i not in (target_ix,comp_ix)]): vals[ix]=rest[j]
        elif dist=="outlier":
            out_ix=(comp_ix+1)%n;low_outlier=rng.random()<0.5
            target=rng.randint(lo,min(hi,20));comp=rng.randint(target+4,target+8)
            out=rng.randint(3,4) if low_outlier else rng.randint(40,47)
            rest_ix=[i for i in range(n) if i not in (target_ix,comp_ix,out_ix)]
            rem=100-target-comp-out
            if rem < len(rest_ix)*5:continue
            weights=[rng.randint(1,4) for _ in rest_ix];den=sum(weights)
            rest=[max(1,int(rem*w/den)) for w in weights]
            while sum(rest)>rem:rest[max(range(len(rest)),key=lambda j:rest[j])]-=1
            while sum(rest)<rem:rest[rng.randrange(len(rest))]+=1
            vals=[0]*n;vals[target_ix]=target;vals[comp_ix]=comp;vals[out_ix]=out
            for j,ix in enumerate(rest_ix):vals[ix]=rest[j]
        else:
            target=rng.randint(lo,hi); comp=rng.randint(target+5,min(38,target+15))
            rest_ix=[i for i in range(n) if i not in (target_ix,comp_ix)];rem=100-target-comp
            weights=[rng.randint(1,5) for _ in rest_ix];den=sum(weights)
            rest=[max(1,int(rem*w/den)) for w in weights]
            while sum(rest)>rem: rest[max(range(len(rest)),key=lambda j:rest[j])]-=1
            while sum(rest)<rem: rest[rng.randrange(len(rest))]+=1
            vals=[0]*n;vals[target_ix]=target;vals[comp_ix]=comp
            for j,ix in enumerate(rest_ix):vals[ix]=rest[j]
        if sum(vals)!=100 or min(vals)<MIN_WEDGE_SHARE or distribution_label(vals,family="angle")!=dist: continue
        ep=vals[target_ix]; ec=vals[comp_ix]
        legal=True
        for r in ANGLE_MAG.values():
            vp=ep*(1+r) if r>0 else ep
            if ec-(vp-ep)<MIN_WEDGE_SHARE: legal=False;break
        if legal:return vals
    raise ValueError(f"angle constraints rejected n={n} dist={dist}")

def matrix_for(chart: str, complexity: str, n: int, k: int, target_ix: int, target_series_ix: int,
               dist: str, rng: random.Random, target_outlier_value: int | None = None) -> tuple[list[str], list[str], dict]:
    members=[chr(ord("A")+i) for i in range(n)]
    if chart in ("A1", "A2"):
        vals=angle_values(n,dist,target_ix,rng,"Large",complexity)
        return members,["shares"],{"shares":dict(zip(members,vals))}
    if chart in ("L5", "L6"):
        series=[f"Segment {chr(ord('A')+i)}" for i in range(k)]
    else:
        series=[f"Series {chr(ord('A')+i)}" for i in range(k)]
    stack=chart in ("L5","L6")
    target_s=series[target_series_ix]
    matrix={}
    for si,s in enumerate(series):
        if si==target_series_ix:
            vals=target_vector(n,dist,rng,stack,target_outlier_value,target_ix if target_outlier_value is not None else None)
            max_delta=max(AXIS_MAG.values())*(AXIS[1]-AXIS[0])
            safe_min=math.floor(AXIS[0]+max_delta)+1
            safe_max=AXIS[1]-max_delta-((k-1)*20 if stack else 0)
            safe_indices=[i for i,value in enumerate(vals) if safe_min <= value <= safe_max]
            if not safe_indices: raise ValueError("no safe target value remains after magnitude bounds")
            chosen=target_ix if target_outlier_value is not None else rng.choice(safe_indices)
            vals[target_ix],vals[chosen]=vals[chosen],vals[target_ix]
            if dist=="well_separated" and (vals==sorted(vals) or vals==sorted(vals,reverse=True)):
                movable=[i for i in range(n) if i!=target_ix]
                repaired=False
                for a in range(len(movable)):
                    for b in range(a+1,len(movable)):
                        vals[movable[a]],vals[movable[b]]=vals[movable[b]],vals[movable[a]]
                        if vals!=sorted(vals) and vals!=sorted(vals,reverse=True):
                            repaired=True;break
                        vals[movable[a]],vals[movable[b]]=vals[movable[b]],vals[movable[a]]
                    if repaired:break
                if not repaired: raise ValueError("could not preserve non-monotonic well-separated ordering after target placement")
        elif stack:
            vals=[rng.randint(18,20) for _ in range(n)]
        else:
            vals=target_vector(n,"near_equal",rng,stack)
        matrix[s]=dict(zip(members,vals))
    # Stacked totals must remain on the fixed 0..200 axis under +60.
    if stack:
        for m in members:
            total=sum(matrix[s][m] for s in series)
            if total>AXIS[1]: raise ValueError("stack total exceeds configured axis maximum")
    return members,series,matrix


def near_duplicate_distance(a: dict, b: dict) -> float:
    if a["chart_type"] != b["chart_type"]: return 1.0
    av=a["expected_matrix"]; bv=b["expected_matrix"]
    keys=[(s,m) for s in av for m in av[s]]
    if [(s,m) for s in bv for m in bv[s]] != keys: return 1.0
    values=[abs(float(av[s][m])-float(bv[s][m]))/float(AXIS[1]-AXIS[0]) for s,m in keys]
    return sum(values)/len(values) if values else 1.0


def value_matrix_id(matrix: dict) -> str:
    return sha(canonical(matrix).encode())[:16]


def value_id(chart: str, matrix: dict) -> str:
    return sha(canonical({"chart_type":chart,"matrix":matrix}).encode())[:16]


def historical_value_ids() -> set[str]:
    """Read only existing S0 development GT matrices for exact-match rejection."""
    global _HISTORICAL_VALUE_IDS
    if _HISTORICAL_VALUE_IDS is not None:
        return _HISTORICAL_VALUE_IDS
    found=set()
    manifest=ROOT/"data/dev/manifest.jsonl"
    if manifest.exists():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            try: row=json.loads(line)
            except Exception: continue
            if row.get("state",row.get("variant"))!="S0": continue
            gt_path=ROOT/row.get("ground_truth_path","")
            if not gt_path.is_file(): continue
            try: gt=read_json(gt_path)
            except Exception: continue
            matrix=gt.get("expected_matrix")
            if not isinstance(matrix,dict): continue
            try: found.add(value_matrix_id(matrix))
            except Exception: pass
    _HISTORICAL_VALUE_IDS=found
    return found


def build_plan(config: dict) -> tuple[list[dict], list[dict], list[dict]]:
    global AXIS_MAG, ANGLE_MAG, AXIS, MAX_ATTEMPTS, STRUCTURE_RANGES, MIN_WEDGE_SHARE, ANGLE_SHARE_RANGES, NEAR_DUP_THRESHOLD, DISTRIBUTION_RULES, _ANGLE_DISTRIBUTION_RULES
    validate_config(config)
    AXIS=(config["axis"]["min"],config["axis"]["max"])
    AXIS_MAG=config["axis"]["magnitude_parameters"]; ANGLE_MAG=config["angle"]["magnitude_parameters"]
    MAX_ATTEMPTS=int(config["max_attempts"]); STRUCTURE_RANGES=config["structure_ranges"]
    MIN_WEDGE_SHARE=float(config["min_wedge_share"]);ANGLE_SHARE_RANGES={k:tuple(v) for k,v in config["angle_target_share_constraints"]["target_share_by_complexity"].items()}
    NEAR_DUP_THRESHOLD=float(config["near_duplicate_thresholds"]["mean_normalized_distance"]);DISTRIBUTION_RULES=config["value_distribution_rules"];_ANGLE_DISTRIBUTION_RULES=config["value_distribution_rules"]["angle"]
    registry=get_registry(); config_sha=config.get("_config_sha256") or sha(canonical(config).encode())
    bases=[]; images=[]; rejects=[]; prior=[]
    assignments={}
    for chart in config["chart_types"]:
        for split,nslots in config["split_allocation"].items():
            combos=[(d,p) for d in config["value_distributions"] for p in config["target_position_levels"]]
            slots=combos*(nslots//9)+combos[:nslots%9]
            random.Random(int(config["seed"])+int(chart[1:])*777+(1 if split=="dev" else 2)).shuffle(slots)
            assignments[(chart,split)]=slots
    slot_index={c:{"dev":0,"test":0} for c in config["chart_types"]}
    for chart in config["chart_types"]:
        subtype=registry[chart]
        cell_factors=itertools.product(config["core_factors"]["complexity"],config["core_factors"]["magnitude"],config["core_factors"]["direction"])
        for cell_i,(complexity,level,direction) in enumerate(cell_factors):
            for rep in range(int(config["core_factors"]["replicates_per_cell"])):
                split="dev" if rep+1 in config["splits"]["dev_replicates"] else "test"
                slot=slot_index[chart][split];slot_index[chart][split]+=1
                distro,pos_label=assignments[(chart,split)][slot]
                success=None
                for attempt in range(1,MAX_ATTEMPTS+1):
                    seed=int(config["seed"])+int(chart[1:])*100000+cell_i*100+rep*MAX_ATTEMPTS+attempt
                    rng=random.Random(seed)
                    n,k=shape(chart,complexity,rng)
                    target_ix={"front":0,"middle":n//2,"back":n-1}[pos_label]
                    target_series_ix=(cell_i+rep)%k
                    try:
                        target_outlier_value=None
                        if distro=="outlier" and chart not in ("A1","A2","L5","L6") and rng.random()<0.25:
                            target_outlier_value=140 if direction=="Positive" else 61
                        members,series,e_mat=matrix_for(chart,complexity,n,k,target_ix,target_series_ix,distro,rng,target_outlier_value)
                        target_member=members[target_ix]
                        target_series=series[target_series_ix]
                        comp_member=members[(target_ix+1)%n] if chart in ("A1","A2") else None
                        if chart not in ("A1","A2"):
                            base_value=e_mat[target_series][target_member]
                            delta=AXIS_MAG[level]*(AXIS[1]-AXIS[0])
                            vval=base_value+(delta if direction=="Positive" else -delta)
                            if vval<AXIS[0] or vval>AXIS[1]: raise ValueError("axis perturbation outside configured limits")
                            if chart in ("L5","L6"):
                                total=sum(e_mat[s][target_member] for s in series)
                                if total+(delta if direction=="Positive" else -delta)>AXIS[1] or total+( -delta if direction=="Positive" else delta)<AXIS[0]:
                                    raise ValueError("stack cumulative extent outside fixed axis")
                        else:
                            ep=e_mat["shares"][target_member]; ec=e_mat["shares"][comp_member]
                            r=ANGLE_MAG[level]
                            vp=ep*(1+r) if direction=="Positive" else ep/(1+r)
                            vc=ec-(vp-ep)
                            if vc<=0: raise ValueError("angle compensation nonpositive")
                        candidate={"chart_type":chart,"expected_matrix":e_mat,"split":split}
                        if split == "test" and value_matrix_id(e_mat) in historical_value_ids():
                            rejects.append({"chart_type":chart,"cell":f"{complexity}|{level}|{direction}","replicate":rep+1,"attempt":attempt,"reason":"historical_dev_exact_value_config"})
                            continue
                        duplicate=False;near_group=None
                        candidate_value_id=value_id(chart,e_mat)
                        for old in prior:
                            d=near_duplicate_distance(candidate,old)
                            if d<NEAR_DUP_THRESHOLD:
                                if old["split"]!=split:
                                    rejects.append({"chart_type":chart,"cell":f"{complexity}|{level}|{direction}","replicate":rep+1,"attempt":attempt,"reason":"cross_split_near_duplicate","distance":round(d,6)})
                                    duplicate=True;break
                                if candidate_value_id==old.get("value_config_id"):
                                    rejects.append({"chart_type":chart,"cell":f"{complexity}|{level}|{direction}","replicate":rep+1,"attempt":attempt,"reason":"exact_duplicate_value_config","distance":0})
                                    duplicate=True;break
                                near_group=near_group or old.get("near_duplicate_group_id")
                        if duplicate: continue
                        # Verify the requested diversity class describes generated values.
                        focus=list(e_mat[target_series].values()) if chart not in ("A1","A2") else list(e_mat["shares"].values())
                        if distribution_label(focus,chart in ("L5","L6"),"angle" if chart in ("A1","A2") else None)!=distro:
                            raise ValueError("generated values do not satisfy distribution label")
                        success=(seed,n,k,members,series,e_mat,target_member,target_series,comp_member,pos_label,attempt)
                        break
                    except Exception as exc:
                        rejects.append({"chart_type":chart,"cell":f"{complexity}|{level}|{direction}","replicate":rep+1,"attempt":attempt,"reason":str(exc)})
                if success is None:
                    recent=[r.get("reason") for r in rejects if r.get("chart_type")==chart and r.get("cell")==f"{complexity}|{level}|{direction}" and r.get("replicate")==rep+1][-5:]
                    raise RuntimeError(f"sampling cap exceeded for {chart}/{complexity}/{level}/{direction}/rep{rep+1}; recent={recent}")
                seed,n,k,members,series,e_mat,target_member,target_series,comp_member,pos_label,attempt=success
                base_id=f"FORMAL-{chart}-B{cell_i*int(config['core_factors']['replicates_per_cell'])+rep+1:04d}"
                cfg_id=value_id(chart,e_mat)
                group_id=cfg_id
                mag=ANGLE_MAG[level] if chart in ("A1","A2") else AXIS_MAG[level]
                v_mat={s:dict(vals) for s,vals in e_mat.items()}
                if chart in ("A1","A2"):
                    e0=e_mat["shares"][target_member]; ec=e_mat["shares"][comp_member]
                    vp=e0*(1+mag) if direction=="Positive" else e0/(1+mag)
                    v_mat["shares"][target_member]=vp; v_mat["shares"][comp_member]=ec-(vp-e0)
                    primary_pp=vp-e0
                    actual_rel=primary_pp/e0
                    angle_deg=primary_pp*3.6
                    stack_level=None
                else:
                    e0=e_mat[target_series][target_member]
                    delta=mag*(AXIS[1]-AXIS[0])*(1 if direction=="Positive" else -1)
                    v_mat[target_series][target_member]=e0+delta
                    primary_pp=None;actual_rel=delta/e0;angle_deg=None
                    stack_level=(series.index(target_series)+1) if chart in ("L5","L6") else None
                stack_e=[];stack_v=[]
                focus_values=e_mat["shares"] if chart in ("A1","A2") else e_mat[target_series]
                med=sorted(focus_values.values())[len(focus_values)//2]
                outlier_member=max(focus_values,key=lambda m:abs(focus_values[m]-med)) if distro=="outlier" else None
                outlier_direction=("high" if focus_values[outlier_member]>med else "low") if outlier_member else None
                if chart in ("L5","L6"):
                    for mm in members:
                        start_e=start_v=0
                        for ss in series:
                            ve=e_mat[ss][mm];vv=v_mat[ss][mm]
                            stack_e.append({"member_id":mm,"series_id":ss,"segment_value":ve,"cumulative_start":start_e,"cumulative_end":start_e+ve})
                            stack_v.append({"member_id":mm,"series_id":ss,"segment_value":vv,"cumulative_start":start_v,"cumulative_end":start_v+vv})
                            start_e+=ve;start_v+=vv
                base={"base_id":base_id,"chart_type":chart,"encoding_family":subtype["encoding_family"],"split":split,
                      "complexity_level":complexity,"magnitude_level":level,"error_direction":direction,
                      "magnitude_parameter":mag,"magnitude_unit":"relative_to_primary_E" if chart in ("A1","A2") else "axis_span_fraction",
                      "axis_min":AXIS[0] if chart not in ("A1","A2") else None,"axis_max":AXIS[1] if chart not in ("A1","A2") else None,
                      "member_count":n,"series_count":k,"stack_level":stack_level,"wedge_count":n if chart in ("A1","A2") else None,
                      "target_member_id":target_member,"target_series_id":target_series,"target_position":pos_label,
                      "compensation_member_id":comp_member,"value_distribution":distro,"distribution_evidence":distribution_label(focus,chart in ("L5","L6"),"angle" if chart in ("A1","A2") else None),
                      "outlier_member_id":outlier_member,"outlier_direction":outlier_direction,"target_is_outlier":bool(outlier_member and target_member==outlier_member),
                      "expected_values":canonical(e_mat),"visual_values_planned":canonical(v_mat),"render_style_id":"matplotlib_fixed_v1",
                      "template_id":subtype["renderer"],"value_config_id":cfg_id,"near_duplicate_group_id":near_group or group_id,
                      "random_seed":seed,"config_hash":config_sha,"perturbation_plan_id":f"{base_id}-PLAN",
                      "nominal_magnitude_level":level,"magnitude_parameter":mag,"direction":direction,
                      "actual_relative_error":actual_rel,"absolute_percentage_point_error":abs(primary_pp) if primary_pp is not None else None,
                      "angular_error_degrees":angle_deg,"rank_reversal":bool(chart in ("A1","A2") and ((e_mat["shares"][target_member]-e_mat["shares"][comp_member])*(v_mat["shares"][target_member]-v_mat["shares"][comp_member])<0)),
                      "geometry_pair_ids":canonical({"S0":"GEO-CORRECT","S1":"GEO-CORRECT","S2":"GEO-PERTURBED","S3":"GEO-PERTURBED"}),
                      "member_ids":canonical(members),"series_ids":canonical(series),"member_order":canonical(members),
                      "target_series_position":series.index(target_series),"target_stack_layer_position":("bottom" if stack_level==1 else "top" if stack_level==k else "middle") if stack_level else None,
                      "angle_start_deg":90 if chart in ("A1","A2") else None,"angle_compensation_adjacent":bool(comp_member),
                      "angle_E_shares":canonical(e_mat["shares"]) if chart in ("A1","A2") else None,
                      "angle_V_shares":canonical(v_mat["shares"]) if chart in ("A1","A2") else None,
                      "expected_stack_segment_positions":canonical(stack_e) if stack_e else None,
                      "visual_stack_segment_positions_planned":canonical(stack_v) if stack_v else None,
                      "attempts_used":attempt}
                bases.append(base);prior.append({"chart_type":chart,"expected_matrix":e_mat,"split":split,"value_config_id":cfg_id,"near_duplicate_group_id":base["near_duplicate_group_id"]})
                for state in STATES:
                    e={s:dict(vals) for s,vals in e_mat.items()}
                    v={s:dict(vals) for s,vals in (e_mat if state in ("S0","S1") else v_mat).items()}
                    t={s:dict(vals) for s,vals in e_mat.items()}
                    if state in ("S1","S3"):
                        t={s:dict(vals) for s,vals in v_mat.items()}
                    events=[]
                    for ss in e:
                        for mm in e[ss]:
                            if t[ss][mm] != e[ss][mm]: events.append({"member_id":mm,"series_id":ss,"error_type":"INCORRECT_LABEL"})
                            if v[ss][mm] != e[ss][mm]: events.append({"member_id":mm,"series_id":ss,"error_type":"INCORRECT_ENCODING","coupling_group_id":f"{base_id}-ANGLE-PAIR" if chart in ("A1","A2") else None})
                    image_id=f"IMG-{base_id}-{state}-{sha((base_id+'|'+state+'|'+config_sha).encode())[:12]}"
                    pair="correct_geometry" if state in ("S0","S1") else "perturbed_geometry"
                    images.append({"image_id":image_id,"base_id":base_id,"split":split,"state":state,"chart_type":chart,
                                   "planned_E":canonical(e),"planned_T":canonical(t),"planned_V":canonical(v),"planned_error_events":canonical(events),
                                   "planned_perturbation":canonical({"level":level,"direction":direction,"parameter":mag,"unit":base["magnitude_unit"]}),
                                   "applied_perturbation":canonical({"geometry":0 if state in ("S0","S1") else (abs(float(v[target_series][target_member])-float(e[target_series][target_member])) if chart not in ("A1","A2") else abs(float(v["shares"][target_member])-float(e["shares"][target_member]))),"label":0 if state in ("S0","S2") else (abs(float(t[target_series][target_member])-float(e[target_series][target_member])) if chart not in ("A1","A2") else abs(float(t["shares"][target_member])-float(e["shares"][target_member])))}),
                                   "geometry_pair_id":f"{base_id}-{pair}","perturbation_plan_id":base["perturbation_plan_id"],"state_id":f"{base_id}-{state}",
                                   "future_output_path":f"formal_benchmark/preparation_v2/render_validation_only/images/{chart}/{split}/{image_id}.png","generation_status":"planned",
                                   "image_sha256":"","bbox":"","is_selected_target":True,"config_hash":config_sha,
                                   "absolute_delta":abs(float(v[target_series][target_member])-float(e[target_series][target_member])) if chart not in ("A1","A2") else abs(float(v["shares"][target_member])-float(e["shares"][target_member])),
                                   "signed_delta":float(v[target_series][target_member])-float(e[target_series][target_member]) if chart not in ("A1","A2") else float(v["shares"][target_member])-float(e["shares"][target_member]),
                                   "relative_delta":actual_rel if state in ("S2","S3") else 0,
                                   "normalized_axis_delta":((float(v[target_series][target_member])-float(e[target_series][target_member]))/(AXIS[1]-AXIS[0])) if chart not in ("A1","A2") and state in ("S2","S3") else (0 if chart not in ("A1","A2") else None),
                                   "angle_delta_degrees":angle_deg if state in ("S2","S3") else (0 if chart in ("A1","A2") else None),
                                   "magnitude_parameter":mag,"magnitude_unit":base["magnitude_unit"],
                                   "has_encoding_error":any(ev["error_type"]=="INCORRECT_ENCODING" and ev["member_id"]==target_member and ev["series_id"]==target_series for ev in events),
                                   "has_label_error":any(ev["error_type"]=="INCORRECT_LABEL" and ev["member_id"]==target_member and ev["series_id"]==target_series for ev in events),
                                   "planned_value_records":canonical([{"member_id":mm,"series_id":ss,"E":e[ss][mm],"T":t[ss][mm],"V":v[ss][mm],"is_selected_target":mm==target_member and ss==target_series,"has_encoding_error":v[ss][mm]!=e[ss][mm],"has_label_error":t[ss][mm]!=e[ss][mm],"absolute_delta":abs(float(v[ss][mm])-float(e[ss][mm])),"signed_delta":float(v[ss][mm])-float(e[ss][mm]),"relative_delta":(float(v[ss][mm])-float(e[ss][mm]))/float(e[ss][mm]) if e[ss][mm] else None,"normalized_axis_delta":(float(v[ss][mm])-float(e[ss][mm]))/(AXIS[1]-AXIS[0]) if chart not in ("A1","A2") else None,"angle_delta_degrees":(float(v[ss][mm])-float(e[ss][mm]))*3.6 if chart in ("A1","A2") else None,"magnitude_parameter":mag,"magnitude_unit":base["magnitude_unit"]} for ss in e for mm in e[ss]])})
    return bases,images,rejects


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def load_config(path: Path | None = None) -> dict:
    if path and path.exists(): return read_json(path)
    p=ROOT/"formal_benchmark/preparation_v2/config/formal_sampling_config.json"
    if p.exists(): return read_json(p)
    pilot_path=ROOT/"calibration/chart_generation_pilot_v1/config/pilot_config.json"
    angle_path=ROOT/"calibration/angle_magnitude_pilot_v2/config/angle_pilot_config.json"
    pilot=read_json(pilot_path);angle=read_json(angle_path)
    return {"dataset_version":"etv_formal_benchmark_v2","config_version":"formal_sampling_v2.0.0","schema_version":"etv_gt_additive_v2",
            "seed":20261022,"max_attempts":MAX_ATTEMPTS,"chart_types":list(CHARTS),"core_factors":{"complexity":list(COMPLEXITIES),"magnitude":list(LEVELS),"direction":list(DIRECTIONS),"replicates_per_cell":4},
            "splits":{"dev_replicates":[1],"test_replicates":[2,3,4],"dev_bases":144,"test_bases":432},
            "axis":{"min":0,"max":200,"magnitude_parameters":AXIS_MAG},"angle":{"magnitude_parameters":ANGLE_MAG,"start_angle_deg":90,"compensation_rule":"V_comp=E_comp-(V_primary-E_primary)"},
            "structure_ranges":{"L1_L2":{"low":[3,5],"high":[7,10]},"L3_L4":{"low":[3,4,2],"high":[5,7,3]},"L5_L6":{"low":[3,4,2],"high":[5,6,3]},"P1_P2":{"low":[4,5],"high":[8,10]},"P3_P4":{"low":[3,4,2],"high":[5,7,3]},"A1_A2":{"low":[4,5],"high":[6,8]}},
            "near_duplicate_mean_normalized_distance_threshold":0.005,"source_config_paths":[pilot_path.relative_to(ROOT).as_posix(),angle_path.relative_to(ROOT).as_posix()],
            "source_config_sha256":{"pilot_v1":sha(pilot_path.read_bytes()),"angle_v2":sha(angle_path.read_bytes())},"render_style_id":"matplotlib_fixed_v1","safety":{"render_requires_explicit_confirmation":True,"preparation_modes_do_not_render":True}}


def validate(bases: list[dict], images: list[dict], config: dict | None = None) -> dict:
    config=config or load_config()
    charts=config["chart_types"]; complexities=config["core_factors"]["complexity"]; levels=config["core_factors"]["magnitude"]; directions=config["core_factors"]["direction"]
    reps=int(config["core_factors"]["replicates_per_cell"]); cells_per_chart=len(complexities)*len(levels)*len(directions)
    dev_per_cell=len(config["splits"]["dev_replicates"]);test_per_cell=reps-dev_per_cell
    expected_bases=len(charts)*int(config["base_count_per_type"]);expected_images=expected_bases*len(STATES)
    errors=[]; per=Counter(); cells=Counter(); split=Counter(); seen_ids=set(); value_splits=defaultdict(set);group_splits=defaultdict(set);value_counts=Counter()
    bmap={b["base_id"]:b for b in bases}
    if len(bases)!=expected_bases: errors.append(f"base count {len(bases)} !={expected_bases}")
    if len(images)!=expected_images: errors.append(f"image row count {len(images)} !={expected_images}")
    for b in bases:
        per[b["chart_type"]]+=1;cells[(b["chart_type"],b["complexity_level"],b["magnitude_level"],b["error_direction"],b["split"])] +=1;split[b["split"]]+=1
        value_splits[b["value_config_id"]].add(b["split"]);group_splits[b["near_duplicate_group_id"]].add(b["split"]);value_counts[b["value_config_id"]]+=1
        e=json.loads(b["expected_values"]);v=json.loads(b["visual_values_planned"]);chart=b["chart_type"]
        if chart in ("A1","A2"):
            if abs(sum(e["shares"].values())-100)>1e-8 or abs(sum(v["shares"].values())-100)>1e-8: errors.append(f"angle sum: {b['base_id']}")
            if min(v["shares"].values())<=0: errors.append(f"angle nonpositive share: {b['base_id']}")
            changed=[m for m in e["shares"] if e["shares"][m]!=v["shares"][m]]
            if len(changed)!=2: errors.append(f"angle changed sectors {b['base_id']}: {changed}")
            if changed[0] not in (b["target_member_id"],b["compensation_member_id"]): errors.append(f"angle target mismatch {b['base_id']}")
            ep=e["shares"][b["target_member_id"]];ec=e["shares"][b["compensation_member_id"]];r=float(b["magnitude_parameter"])
            expected=ep*(1+r) if b["direction"]=="Positive" else ep/(1+r)
            if abs(v["shares"][b["target_member_id"]]-expected)>1e-8: errors.append(f"angle formula mismatch {b['base_id']}")
            if abs(v["shares"][b["compensation_member_id"]]-(ec-(expected-ep)))>1e-8: errors.append(f"angle compensation mismatch {b['base_id']}")
        else:
            e0=e[b["target_series_id"]][b["target_member_id"]];v0=v[b["target_series_id"]][b["target_member_id"]]
            if abs(abs(v0-e0)/(AXIS[1]-AXIS[0])-AXIS_MAG[b["magnitude_level"]])>1e-8: errors.append(f"axis magnitude mismatch {b['base_id']}")
            if v0<AXIS[0] or v0>AXIS[1]: errors.append(f"axis target out of bounds {b['base_id']}")
            if b["chart_type"] in ("L5","L6") and any(sum(v[s][m] for s in v)>AXIS[1] for m in e[next(iter(e))]): errors.append(f"stack total exceeds axis {b['base_id']}")
        if b["distribution_evidence"]!=b["value_distribution"]: errors.append(f"distribution label mismatch {b['base_id']}")
    for chart in charts:
        if per[chart]!=int(config["base_count_per_type"]): errors.append(f"chart count {chart}={per[chart]}")
        for complexity,level,direction in itertools.product(complexities,levels,directions):
            if cells[(chart,complexity,level,direction,"dev")]!=dev_per_cell or cells[(chart,complexity,level,direction,"test")]!=test_per_cell:
                errors.append(f"cell/split imbalance {chart}/{complexity}/{level}/{direction}")
    bybase=defaultdict(list)
    for row in images: bybase[row["base_id"]].append(row)
    for row in images:
        if row["image_id"] in seen_ids: errors.append(f"duplicate image_id {row['image_id']}")
        seen_ids.add(row["image_id"])
    if any(len(v)>1 for v in value_splits.values()): errors.append("value_config_id crosses split")
    if any(v>1 for v in value_counts.values()): errors.append("duplicate value_config_id exists")
    if any(len(v)>1 for v in group_splits.values()): errors.append("near_duplicate_group_id crosses split")
    historical_ids=historical_value_ids()
    historical_test_matches=[b["base_id"] for b in bases if b["split"]=="test" and value_matrix_id(json.loads(b["expected_values"])) in historical_ids]
    if historical_test_matches: errors.append("historical development value configuration appears in test")
    for bid,rows in bybase.items():
        if set(r["state"] for r in rows)!=set(STATES) or len(rows)!=4: errors.append(f"state coverage {bid}")
        for row in rows:
            if row["generation_status"]!="planned" or row["image_sha256"] or row["bbox"]: errors.append(f"planned image has rendered metadata {row['image_id']}")
            e=json.loads(row["planned_E"]);t=json.loads(row["planned_T"]);v=json.loads(row["planned_V"]);events=json.loads(row["planned_error_events"]);state=row["state"]
            if state=="S0" and not (e==t==v): errors.append(f"S0 ETV mismatch {row['image_id']}")
            if state=="S1" and not (e==v and t!=e): errors.append(f"S1 ETV mismatch {row['image_id']}")
            if state=="S2" and not (e==t and v!=e): errors.append(f"S2 ETV mismatch {row['image_id']}")
            if state=="S3" and not (t==v and t!=e): errors.append(f"S3 ETV mismatch {row['image_id']}")
            expected_events=[]
            for ss in e:
                for mm in e[ss]:
                    if t[ss][mm]!=e[ss][mm]: expected_events.append((mm,ss,"INCORRECT_LABEL"))
                    if v[ss][mm]!=e[ss][mm]: expected_events.append((mm,ss,"INCORRECT_ENCODING"))
            actual={(x["member_id"],x["series_id"],x["error_type"]) for x in events}
            if actual!=set(expected_events): errors.append(f"event set mismatch {row['image_id']}")
            if row["state"]=="S0" and events: errors.append(f"S0 has events {row['image_id']}")
            if row["state"] in ("S1","S2","S3") and len(events)!=(4 if row["chart_type"] in ("A1","A2") and state=="S3" else 2 if row["chart_type"] in ("A1","A2") else 2 if state=="S3" else 1): errors.append(f"event count mismatch {row['image_id']}")
            if row["chart_type"] in ("L5","L6"):
                enc=[x for x in events if x["error_type"]=="INCORRECT_ENCODING"]
                if any(x["member_id"]!=bmap[bid]["target_member_id"] or x["series_id"]!=bmap[bid]["target_series_id"] for x in enc): errors.append(f"non-target stack encoding event {row['image_id']}")
    return {"status":"PASS" if not errors else "FAIL","expected_base_count":expected_bases,"expected_image_state_count":expected_images,"base_count":len(bases),"base_rows_checked":len(bases),"image_rows":len(images),"image_state_rows_checked":len(images),"dev_bases":split["dev"],"test_bases":split["test"],"historical_dev_value_configs_checked":len(historical_ids),"historical_exact_test_matches":historical_test_matches,"duplicate_value_configs_cross_split":sum(len(v)>1 for v in value_splits.values()),"duplicate_near_groups_cross_split":sum(len(v)>1 for v in group_splits.values()),"errors":errors}


def export(config_path: Path | None = None) -> tuple[list[dict],list[dict],list[dict],dict]:
    config=load_config(config_path)
    if config_path is None:
        write_json(OUT/"config/formal_sampling_config.json",config)
        config_path=OUT/"config/formal_sampling_config.json"
    config["_config_sha256"]=sha(config_path.read_bytes())
    bases,images,rejects=build_plan(config)
    config_export={k:v for k,v in config.items() if k!="_config_sha256"}
    write_json(OUT/"config/formal_sampling_config.json",config_export)
    config["_config_sha256"]=sha((OUT/"config/formal_sampling_config.json").read_bytes())
    # Rebuild once against the actual exported config-file hash recorded in rows.
    bases,images,rejects=build_plan(config)
    schema={
      "$schema":"https://json-schema.org/draft/2020-12/schema", "title":"E-T-V Formal Benchmark Ground Truth v2",
      "schema_version":"etv_gt_additive_v2", "backward_compatibility":"additive; historical GT unchanged", "type":"object",
      "required":["schema_version","dataset_version","config_sha256","image_id","base_id","state","chart_type","encoding_family","expected_matrix","text_matrix","visual_matrix","values","error_events","planned_perturbation","applied_perturbation"],
      "properties":{
        "schema_version":{"const":"etv_gt_additive_v2"}, "dataset_version":{"type":"string"},
        "config_sha256":{"type":"string","pattern":"^[0-9a-f]{64}$"}, "state":{"enum":["S0","S1","S2","S3"]},
        "chart_type":{"enum":list(CHARTS)}, "encoding_family":{"enum":["length","position","angle"]},
        "expected_matrix":{"type":"object","description":"E: expected values indexed by series then member"},
        "text_matrix":{"type":"object","description":"T: printed numeric labels"}, "visual_matrix":{"type":"object","description":"V: geometric encodings"},
        "values":{"type":"array","items":{"type":"object","required":["member_id","series_id","E","T","V","unit","is_selected_target","has_encoding_error","has_label_error"],
          "properties":{"member_id":{"type":"string"},"series_id":{"type":"string"},"E":{"type":"number"},"T":{"type":"number"},"V":{"type":"number"},
            "unit":{"enum":["value","percent"]},"absolute_delta":{"type":"number","description":"|V-E| in native unit"},"signed_delta":{"type":"number","description":"V-E in native unit"},
            "relative_delta":{"type":["number","null"],"description":"(V-E)/E"},"normalized_axis_delta":{"type":["number","null"],"description":"(V-E)/(axis_max-axis_min)"},
            "angle_delta_degrees":{"type":["number","null"],"description":"(V-E)*3.6 degrees, angle charts only"},"magnitude_parameter":{"type":"number"},"magnitude_unit":{"enum":["axis_span_fraction","relative_to_primary_E"]}}}},
        "error_events":{"type":"array","items":{"type":"object","required":["member_id","series_id","error_type"],"properties":{"member_id":{"type":"string"},"series_id":{"type":"string"},"error_type":{"enum":["INCORRECT_ENCODING","INCORRECT_LABEL"]},"coupling_group_id":{"type":["string","null"]}}}},
        "planned_perturbation":{"type":"object"}, "applied_perturbation":{"type":"object"}
      },
      "metadata_policy":"future_output_path is planned; image hashes and bboxes are empty until rendering",
      "state_rules":{"S0":"E=T=V","S1":"E=V!=T","S2":"E=T!=V","S3":"T=V!=E"}
    }
    write_json(OUT/"config/schema_definition.json",schema)
    write_csv(OUT/"manifests/formal_base_manifest.csv",bases);write_csv(OUT/"manifests/formal_image_manifest.csv",images)
    write_csv(OUT/"manifests/split_manifest.csv",[{"base_id":b["base_id"],"split":b["split"],"chart_type":b["chart_type"],"value_config_id":b["value_config_id"],"near_duplicate_group_id":b["near_duplicate_group_id"]} for b in bases])
    write_csv(OUT/"reports/sampling_rejections.csv",rejects)
    result=validate(bases,images,config);write_json(OUT/"reports/VALIDATION_RESULTS.json",result)
    write_json(OUT/"reports/GENERATOR_DRY_RUN.json",{"status":"PASS" if result["status"]=="PASS" else "FAIL","images_rendered":0,"renderer_invoked":False,"planned_bases":len(bases),"planned_states":len(images),"api_calls":0,"network":False,"details":"manifest-level values and state matrices constructed in memory; no image outputs written"})
    write_reports(config,bases,images,rejects,result)
    return bases,images,rejects,result


def write_reports(config,bases,images,rejects,result):
    rd=OUT/"reports";rd.mkdir(parents=True,exist_ok=True)
    chart_counts=Counter(b["chart_type"] for b in bases);cell=Counter((b["chart_type"],b["complexity_level"],b["magnitude_level"],b["direction"],b["split"]) for b in bases)
    dist=Counter((b["chart_type"],b["split"],b["value_distribution"]) for b in bases)
    write_csv(OUT/"distributions/chart_complexity.csv",[{"chart_type":c,"complexity":l,"bases":sum(1 for b in bases if b["chart_type"]==c and b["complexity_level"]==l)} for c in CHARTS for l in COMPLEXITIES])
    write_csv(OUT/"distributions/value_distribution.csv",[{"chart_type":c,"split":s,"distribution":d,"count":dist[(c,s,d)]} for c in CHARTS for s in ("dev","test") for d in DISTROS])
    write_csv(OUT/"distributions/target_positions.csv",[{"chart_type":c,"split":s,"position":p,"count":sum(1 for b in bases if b["chart_type"]==c and b["split"]==s and b["target_position"]==p)} for c in CHARTS for s in ("dev","test") for p in ("front","middle","back")])
    write_csv(OUT/"distributions/stack_target_layers.csv",[{"chart_type":c,"split":s,"layer_position":p,"count":sum(1 for b in bases if b["chart_type"]==c and b["split"]==s and b["target_stack_layer_position"]==p)} for c in ("L5","L6") for s in ("dev","test") for p in ("bottom","middle","top")])
    target_freq=Counter((b["chart_type"],b["target_member_id"],json.loads(b["expected_values"])[b["target_series_id"]][b["target_member_id"]]) for b in bases)
    write_csv(OUT/"distributions/target_value_frequency.csv",[{"chart_type":c,"target_member":m,"target_E":v,"count":n} for (c,m,v),n in target_freq.items()])
    write_csv(OUT/"distributions/shape_counts.csv",[{"chart_type":c,"split":s,"member_count":n,"series_count":k,"count":sum(1 for b in bases if b["chart_type"]==c and b["split"]==s and b["member_count"]==n and b["series_count"]==k)} for c in CHARTS for s in ("dev","test") for n in sorted({b["member_count"] for b in bases if b["chart_type"]==c}) for k in sorted({b["series_count"] for b in bases if b["chart_type"]==c})])
    rejection_counts=Counter((r["chart_type"],r["reason"]) for r in rejects)
    docs={
      "IMPLEMENTATION_REPORT.md":"# 实现报告\n\n新增独立正式采样入口 `src/formal_benchmark.py` 与 CLI `scripts/build_formal_benchmark.py`。采样注册复用 Pilot v1 的十种笛卡尔图表配置及 Angle Magnitude Pilot v2 的 A1/A2；未来 Render 分支调用 `src.chart_pilot` 的共用 draw 函数，不复制 renderer。此轮只生成计划、验证与无图 dry-run。\n",
      "GT_SCHEMA_FIX_REPORT.md":"# GT Schema 修复\n\n仅为后续数据定义 additive schema `etv_gt_additive_v2`；历史 GT 未修改。分别记录 `absolute_delta`、`signed_delta`、`relative_delta`、`normalized_axis_delta`、`angle_delta_degrees`、`magnitude_parameter`、`magnitude_unit`。计划方案与当前状态实际应用值分开；S0/S1 几何应用量为 0，S2/S3 按计划应用。选中目标、标签错误和编码错误为独立字段。S0/S1 与 S2/S3 使用不同 geometry_pair_id。\n\n兼容性是 additive 设计承诺；本轮旧评分器未被改动，待真实 GT 落盘后需做读取兼容回归。\n",
      "SAMPLING_BALANCE_REPORT.md":"# 采样平衡\n\n计划 12 类 × 48 Base=576 Base，扩展为 2,304 个状态行。每类 12 个核心单元各 4 Base，其中每格 Dev 1、Test 3；Dev 144、Test 432。\n\n`VALIDATION_RESULTS.json` 和 manifests 为机器可复核来源。\n",
      "DIVERSITY_REPORT.md":"# 数据多样性\n\n输出 chart_complexity、value_distribution、target_positions、shape_counts 分布。值分布标签由目标系列实际值分类器计算并与计划标签核对；每类计划中三种类别按 16 Base/类平衡。目标成员位置按前/中/后轮换，series/stack layer 在可用范围轮换；两层堆叠仅 bottom/top。Angle 记录固定顺序下相邻补偿、E/V shares、真实角度变化与 rank reversal。\n\n渲染风格沿用 Matplotlib 固定布局和配色，尚无渲染后可读性判断。\n",
      "DATA_LEAKAGE_AUDIT.md":"# 数据泄漏审计\n\nSplit 按 Base 固定；每个 Base 的四状态共用同一 split。value_config_id 为完整矩阵规范化哈希；near_duplicate_group_id 为该配置哈希。采样时计算同图型完整 E 矩阵的平均归一化 L1 距离，跨 split 距离低于 0.005 的候选被拒绝并重新采样。另检查历史 dev S0 GT 的矩阵与新计划完全相同的情况，历史 image/base 清单没有被改动。\n\n局限：阈值过滤的是数值矩阵近重复，不处理视觉上不同数值但相同轮廓、成员顺序重排或类似排序结构；应在冻结前审阅近重复算法是否足够。\n",
      "SAMPLING_REJECTION_REPORT.md":f"# 采样拒绝报告\n\n总拒绝候选：{len(rejects)}。拒绝原因计数：\n\n"+"\n".join(f"- {reason}: {count}" for reason,count in rejection_counts.items())+"\n\n每一条候选原因和 cell/replicate/attempt 见 `sampling_rejections.csv`。超出每 Base 的 {MAX_ATTEMPTS} 次上限会抛错停止，不会静默缺格。\n",
      "GENERATOR_READINESS_REPORT.md":"# 生成器就绪状态\n\nManifest/Validate/Dry-run 通过且四状态矩阵在内存中按同一 State Builder 构造。未来 Render 设计复用 `chart_pilot.draw_*` renderer。\n\n**当前状态：CONDITIONAL PASS（进入正式渲染前需先做少量渲染试样和像素/标签 QA；本轮未渲染且不能声称 2,304 张图可视质量通过）。** Render CLI 有显式确认开关和非空目录保护。\n",
      "REGRESSION_TEST_REPORT.md":"# 回归测试报告\n\n离线专项测试覆盖：幅度单位区分、S0 实际无几何扰动、目标/事件分离、几何配对 ID、角度 v2 公式、严格因素平衡、分割、可复现性、planned image 不伪造 hash/bbox。历史 renderer、Pilot v1、Angle v2 配置均为只读输入。旧 12 类一致性审计输入哈希在运行前后复核。\n",
      "REVIEW_SUMMARY.md":f"# 审阅摘要\n\n**状态：{'PASS' if result['status']=='PASS' else 'BLOCKED'}（采样与计划验收） / CONDITIONAL PASS（正式渲染就绪）**\n\n- Base：{len(bases)}；状态条目：{len(images)}。\n- Dev/Test：144/432。\n- 图像生成：0；API：0。\n- 自动计划验证：{result['status']}；逐行检查 {result['base_rows_checked']} 个 Base、{result['image_state_rows_checked']} 个状态行；错误 {len(result['errors'])}。\n- 正式批量渲染须先审阅本包并另行授权。\n"
    }
    for name,text in docs.items(): (rd/name).write_text(text,encoding="utf-8")


def render_formal(output_root: Path, subset: bool = True) -> None:
    """Render the frozen manifest through the shared Pilot renderer helpers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import generation.chart_pilot as chart_renderer
    import generation.generate as formal_renderer
    from generation.chart_pilot import (build_renderer_config, draw_angle_shared, draw_horizontal,
                                 draw_stacked_vertical, draw_vertical_shared)
    pilot=read_json(ROOT/"calibration/chart_generation_pilot_v1/config/pilot_config.json")
    angle=read_json(ROOT/"calibration/angle_magnitude_pilot_v2/config/angle_pilot_config.json")
    registry=get_registry()
    cfg=build_renderer_config(pilot)
    sample_config=read_json(OUT/"config/formal_sampling_config.json")
    cfg["dataset_version"]="etv_formal_benchmark_v2"
    cfg["renderer"].update(sample_config["render_style_overrides"])
    cfg["color_palette"]=list(sample_config["color_style"]["palette"])
    formal_renderer.COLORS[:]=sample_config["color_style"]["palette"]
    chart_renderer.COLORS=formal_renderer.COLORS
    cfg["axes"]["y_min"]=config_axis_min=sample_config["axis"]["min"]
    cfg["axes"]["y_max"]=sample_config["axis"]["max"]
    cfg["axes"]["y_ticks"]=sample_config["axis"]["ticks"]
    cfg["structures"]["pie"]["start_angle"]=angle["angle"]["start_angle_deg"]
    cfg["structures"]["donut"]["start_angle"]=angle["angle"]["start_angle_deg"]
    with (OUT/"manifests/formal_base_manifest.csv").open(encoding="utf-8-sig",newline="") as f: bases={x["base_id"]:x for x in csv.DictReader(f)}
    with (OUT/"manifests/formal_image_manifest.csv").open(encoding="utf-8-sig",newline="") as f: images=list(csv.DictReader(f))
    if subset:
        selected_path=OUT/"manifests/render_validation_subset.csv"
        selected_ids={r["base_id"] for r in csv.DictReader(selected_path.open(encoding="utf-8-sig",newline=""))}
        images=[r for r in images if r["base_id"] in selected_ids]
        if len(selected_ids)!=24 or len(images)!=96: raise RuntimeError("subset renderer requires 24 bases x four states = 96 rows")
    elif len(images)!=2304:
        raise RuntimeError("full renderer requires the validated 2,304 state manifest")
    rows=[]
    total_started=time.perf_counter();total_images=len(images)
    print(f"[render] starting {total_images} images; output={output_root}",flush=True)
    for image_index,row in enumerate(images,1):
        image_started=time.perf_counter()
        print(f"[render] {image_index}/{total_images} started image_id={row['image_id']} chart={row['chart_type']} state={row['state']}",flush=True)
        b=bases[row["base_id"]]; chart=row["chart_type"]; subtype=dict(registry[chart])
        subtype["members"]=json.loads(b["member_ids"]);subtype["series"]=json.loads(b["series_ids"])
        subtype["expected"]=json.loads(b["expected_values"])
        subtype["target_member"]=b["target_member_id"];subtype["target_series"]=b["target_series_id"]
        if chart in ("A1","A2"): subtype["compensation_member"]=b["compensation_member_id"]
        e=json.loads(row["planned_E"]);t=json.loads(row["planned_T"]);v=json.loads(row["planned_V"])
        if chart in ("A1","A2"): fig,geometry=draw_angle_shared(subtype,e["shares"],t["shares"],v["shares"],cfg)
        elif subtype["renderer"] in ("vertical_stacked_bar",): fig,geometry=draw_stacked_vertical(subtype,e,t,v,cfg)
        elif subtype["renderer"] in ("horizontal_bar","horizontal_dot","horizontal_stacked_bar"): fig,geometry=draw_horizontal(subtype,e,t,v,cfg)
        else: fig,geometry=draw_vertical_shared(subtype,e,t,v,cfg)
        image_path=output_root/"images"/chart/row["split"]/(row["image_id"]+".png")
        vector_path=output_root/"vectors"/chart/row["split"]/(row["image_id"]+".svg")
        gt_path=output_root/"ground_truth"/chart/row["split"]/(row["image_id"]+".json")
        for p in (image_path,vector_path,gt_path): p.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(image_path,dpi=cfg["renderer"]["dpi"],facecolor="white",metadata={"Title":row["image_id"],"Description":"ETV formal benchmark generated from frozen sampling manifest"})
        with matplotlib.rc_context({"svg.hashsalt":row["image_id"]}): fig.savefig(vector_path,format="svg",facecolor="white",metadata={"Title":row["image_id"],"Date":None})
        plt.close(fig)
        events=json.loads(row["planned_error_events"])
        records=[]
        for series,member_values in e.items():
            for member,ev in member_values.items():
                tv=t[series][member];vv=v[series][member];delta=float(vv)-float(ev)
                records.append({"member_id":member,"member_name":member,"series_id":series,"series_name":series,"E":ev,"T":tv,"V":vv,"unit":"percent" if chart in ("A1","A2") else "value","is_selected_target":member==b["target_member_id"] and series==b["target_series_id"],"has_encoding_error":vv!=ev,"has_label_error":tv!=ev,"absolute_delta":abs(delta),"signed_delta":delta,"relative_delta":delta/float(ev) if ev else None,"normalized_axis_delta":delta/(AXIS[1]-AXIS[0]) if chart not in ("A1","A2") else None,"angle_delta_degrees":delta*3.6 if chart in ("A1","A2") else None,"magnitude_parameter":float(b["magnitude_parameter"]),"magnitude_unit":b["magnitude_unit"]})
        stack_segments=[]
        if chart in ("L5","L6"):
            for member in subtype["members"]:
                start=0
                for series in subtype["series"]:
                    value=v[series][member];stack_segments.append({"member_id":member,"series_id":series,"segment_value":value,"cumulative_start":start,"cumulative_end":start+value,"stack_level":subtype["series"].index(series)+1});start+=value
        applied_state=row["state"] in ("S2","S3")
        gt={"schema_version":"etv_gt_additive_v2","dataset_version":"etv_formal_benchmark_v2","split":row["split"],"config_sha256":row["config_hash"],"image_id":row["image_id"],"base_id":row["base_id"],"state":row["state"],"state_id":row["state_id"],"chart_type":chart,"encoding_family":b["encoding_family"],"member_id":b["target_member_id"],"series_id":b["target_series_id"],"target":{"member_id":b["target_member_id"],"series_id":b["target_series_id"]},"target_member":b["target_member_id"],"target_series":b["target_series_id"],"compensation_member":b["compensation_member_id"] or None,"expected_matrix":e,"text_matrix":t,"visual_matrix":v,"values":records,"error_events":events,"label_error_events":[x for x in events if x["error_type"]=="INCORRECT_LABEL"],"encoding_error_events":[x for x in events if x["error_type"]=="INCORRECT_ENCODING"],"is_selected_target":True,"has_encoding_error":any(x["error_type"]=="INCORRECT_ENCODING" and x["member_id"]==b["target_member_id"] and x["series_id"]==b["target_series_id"] for x in events),"has_label_error":any(x["error_type"]=="INCORRECT_LABEL" and x["member_id"]==b["target_member_id"] and x["series_id"]==b["target_series_id"] for x in events),"planned_perturbation":json.loads(row["planned_perturbation"]),"applied_perturbation":json.loads(row["applied_perturbation"]),"magnitude_parameter":float(b["magnitude_parameter"]),"magnitude_unit":b["magnitude_unit"],"actual_relative_error":float(b["actual_relative_error"]) if applied_state else 0.0,"planned_actual_relative_error":float(b["actual_relative_error"]),"absolute_percentage_point_error":(float(b["absolute_percentage_point_error"]) if applied_state and b["absolute_percentage_point_error"] not in (None,"") else (0.0 if chart in ("A1","A2") else None)),"angular_error_degrees":(float(b["angular_error_degrees"]) if applied_state and b["angular_error_degrees"] not in (None,"") else (0.0 if chart in ("A1","A2") else None)),"geometry_pair_id":row["geometry_pair_id"],"perturbation_plan_id":row["perturbation_plan_id"],"geometry":geometry,"plot_bbox":geometry.get("plot_area_bbox_px"),"mark_bbox":{k:x.get("bbox_px") for k,x in geometry.get("marks",{}).items()},"label_bbox":{k:x.get("bbox_px") for k,x in geometry.get("labels",{}).items()},"stack_segments":stack_segments,"image_path":image_path.relative_to(output_root).as_posix(),"vector_path":vector_path.relative_to(output_root).as_posix()}
        unit="percent" if chart in ("A1","A2") else "value"
        gt.update({"synthetic":True,"pilot_version":"formal_benchmark_v1","renderer_version":"etv_fixed_layout_candidate_v1","state_internal":row["state"],"variant_id":row["state"],
                  "expected_values":[{"member_id":x["member_id"],"series_id":x["series_id"],"value":x["E"],"unit":x["unit"]} for x in records],
                  "printed_text_values":[{"member_id":x["member_id"],"series_id":x["series_id"],"value":x["T"],"unit":x["unit"]} for x in records],
                  "visual_values":[{"member_id":x["member_id"],"series_id":x["series_id"],"value":x["V"],"unit":x["unit"]} for x in records],
                  "affected_members":[b["target_member_id"]]+([b["compensation_member_id"]] if chart in ("A1","A2") else []),
                  "perturbation_level":b["magnitude_level"],"intended_magnitude_level":b["magnitude_level"],"perturbation_direction":b["error_direction"],"error_direction":b["error_direction"],"perturbation_unit":b["magnitude_unit"],
                  "delta_requested":abs(float(v["shares"][b["target_member_id"]])-float(e["shares"][b["target_member_id"]])) if chart in ("A1","A2") else float(b["magnitude_parameter"])*(AXIS[1]-AXIS[0]),
                  "delta_realized":(float(v["shares"][b["target_member_id"]])-float(e["shares"][b["target_member_id"]])) if chart in ("A1","A2") else (float(v[b["target_series_id"]][b["target_member_id"]])-float(e[b["target_series_id"]][b["target_member_id"]])),
                  "absolute_error":abs(float(v[b["target_series_id"]][b["target_member_id"]])-float(e[b["target_series_id"]][b["target_member_id"]])) if chart not in ("A1","A2") else abs(float(v["shares"][b["target_member_id"]])-float(e["shares"][b["target_member_id"]])),
                  "relative_error":abs((float(v[b["target_series_id"]][b["target_member_id"]])-float(e[b["target_series_id"]][b["target_member_id"]]))/float(e[b["target_series_id"]][b["target_member_id"]])) if chart not in ("A1","A2") and applied_state else (abs(float(v["shares"][b["target_member_id"]])-float(e["shares"][b["target_member_id"]]))/float(e["shares"][b["target_member_id"]])) if chart in ("A1","A2") and applied_state else 0.0,
                  "normalized_axis_error":abs(float(v[b["target_series_id"]][b["target_member_id"]])-float(e[b["target_series_id"]][b["target_member_id"]]))/(AXIS[1]-AXIS[0]) if chart not in ("A1","A2") and applied_state else (0.0 if chart not in ("A1","A2") else None),
                  "axis_limits":geometry.get("axes"),"paired_reference_id":None if row["state"]=="S0" else next((x["image_id"] for x in images if x["base_id"]==row["base_id"] and x["state"]=="S0"),None),
                  "angle_geometry":{"primary_target":b["target_member_id"],"compensation_target":b["compensation_member_id"],"start_angle_deg":90,"member_order":subtype["members"],"sector_geometry":geometry.get("sectors"),"coupling_group_id":f"{row['base_id']}-ANGLE-PAIR"} if chart in ("A1","A2") else None,
                  "rounding":{"rounding_applied":False,"normalized_axis_delta_signed":(float(v[b["target_series_id"]][b["target_member_id"]])-float(e[b["target_series_id"]][b["target_member_id"]]))/(AXIS[1]-AXIS[0]) if chart not in ("A1","A2") else None}})
        gt_path.write_text(json.dumps(gt,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        row.update({"generation_status":"rendered","image_sha256":sha(image_path.read_bytes()),"bbox":canonical(geometry.get("plot_area_bbox_px")),"future_output_path":image_path.relative_to(ROOT).as_posix(),"vector_path":vector_path.relative_to(ROOT).as_posix(),"ground_truth_path":gt_path.relative_to(ROOT).as_posix()})
        rows.append(row)
        elapsed=time.perf_counter()-total_started
        average=elapsed/image_index
        eta=max(0.0,average*(total_images-image_index))
        print(f"[render] {image_index}/{total_images} completed image_id={row['image_id']} image_elapsed={time.perf_counter()-image_started:.1f}s total_elapsed={elapsed:.1f}s eta={eta:.1f}s",flush=True)
    write_csv(output_root/"manifests/formal_image_manifest.csv",rows)
    shutil.copy2(OUT/"manifests/formal_base_manifest.csv",output_root/"manifests/formal_base_manifest.csv")
    shutil.copy2(OUT/"manifests/split_manifest.csv",output_root/"manifests/split_manifest.csv")
    write_json(output_root/"config/render_config.json",cfg)


def validate_config(c: dict) -> None:
    required=("dataset_version","config_version","seed","max_attempts","chart_types","core_factors","splits","axis","angle","structure_ranges","near_duplicate_thresholds","output_root","render_mode","angle_target_share_constraints","min_wedge_share","base_count_per_type","split_allocation","target_position_levels","value_distribution_rules","value_distributions","color_style","render_style_overrides")
    missing=[x for x in required if x not in c]
    if missing: raise ValueError(f"config missing required fields: {missing}")
    if not c["chart_types"] or len(c["chart_types"])!=len(set(c["chart_types"])) or any(x not in CHARTS for x in c["chart_types"]): raise ValueError("chart_types must be a unique supported subset of the frozen registry")
    reps=int(c["core_factors"]["replicates_per_cell"]); core_cells=len(c["core_factors"]["complexity"])*len(c["core_factors"]["magnitude"])*len(c["core_factors"]["direction"])
    if int(c.get("base_count_per_type",0))!=core_cells*reps or sum(int(x) for x in c["split_allocation"].values())!=int(c["base_count_per_type"]): raise ValueError("base_count_per_type and core/split allocation inconsistent")
    dev_reps=c["splits"].get("dev_replicates",[]);test_reps=c["splits"].get("test_replicates",[])
    if sorted(dev_reps+test_reps)!=list(range(1,reps+1)) or set(dev_reps)&set(test_reps): raise ValueError("replicate split allocation must partition all replicate IDs")
    if c["split_allocation"].get("dev")!=core_cells*len(dev_reps) or c["split_allocation"].get("test")!=core_cells*len(test_reps): raise ValueError("split counts must match per-cell replicate allocation")
    if c["splits"].get("dev_bases")!=len(c["chart_types"])*c["split_allocation"]["dev"] or c["splits"].get("test_bases")!=len(c["chart_types"])*c["split_allocation"]["test"]: raise ValueError("global split totals inconsistent")
    if int(c["seed"])<0 or int(c["max_attempts"])<1: raise ValueError("seed/max_attempts invalid")
    if sum(c["splits"].get(k,0) for k in ("dev_bases","test_bases"))!=len(c["chart_types"])*int(c["base_count_per_type"]): raise ValueError("split totals inconsistent with chart/base counts")
    if set(c["angle"]["magnitude_parameters"])!={"Small","Medium","Large"}: raise ValueError("angle magnitude levels invalid")
    if any(not 0< float(x)<=1 for x in c["angle"]["magnitude_parameters"].values()): raise ValueError("angle magnitude parameters must be in (0,1]")
    if c["axis"]["max"]<=c["axis"]["min"] or len(c["axis"].get("ticks",[]))<2: raise ValueError("axis range/ticks invalid")
    if c["axis"]["min"]!=0: raise ValueError("stacked renderer protocol requires an axis minimum of zero")
    if not set(c["core_factors"]["magnitude"]).issubset(c["axis"]["magnitude_parameters"]): raise ValueError("axis magnitude parameters must cover every selected core magnitude level")
    if c["target_position_levels"]!=["front","middle","back"]: raise ValueError("target_position_levels must preserve front/middle/back protocol")
    if c["value_distributions"]!=list(DISTROS): raise ValueError("value_distributions must preserve all three empirical classes")
    if len(c["color_style"].get("palette",[]))<7: raise ValueError("color/style palette must provide at least 10 colors for all structures")
    if c["angle_target_share_constraints"]["candidate_range"][0]>=c["angle_target_share_constraints"]["candidate_range"][1]: raise ValueError("angle candidate target-share range invalid")
    if c["render_mode"]!="manifest_and_validation_subset": raise ValueError("only manifest + validation subset render mode is allowed")
    for rel,digest in c.get("source_config_sha256",{}).items():
        source=ROOT/("calibration/chart_generation_pilot_v1/config/pilot_config.json" if rel=="pilot_v1" else "calibration/angle_magnitude_pilot_v2/config/angle_pilot_config.json")
        if not source.is_file() or sha(source.read_bytes())!=digest: raise ValueError(f"source renderer config hash mismatch: {rel}")

def main(argv=None):
    global ROOT, OUT
    ap=argparse.ArgumentParser();ap.add_argument("--project-root",default=str(ROOT));ap.add_argument("--mode",choices=("manifest","validate","dry-run","render-subset","render-full"),required=True);ap.add_argument("--config-file",type=Path);ap.add_argument("--output-dir",type=Path,default=None,help="manifest/config root (defaults to config output_root)");ap.add_argument("--render-output-dir",type=Path,default=None,help="image/SVG/GT output root; useful when the default full-render directory already contains files");ap.add_argument("--confirm-full-render-2304",action="store_true")
    a=ap.parse_args(argv);ROOT=Path(a.project_root).resolve()
    default_cfg=Path(a.config_file).resolve() if a.config_file else ROOT/"formal_benchmark/preparation_v2/config/formal_sampling_config.json"
    preview=read_json(default_cfg);OUT=(Path(a.output_dir).resolve() if a.output_dir else ROOT/preview.get("output_root","formal_benchmark/preparation_v2"))
    cfg_path=a.config_file or OUT/"config/formal_sampling_config.json"
    if a.mode=="manifest":
        bases,images,rejects,result=export(cfg_path);print(json.dumps({"mode":"manifest","bases":len(bases),"image_rows":len(images),"validation":result["status"],"output_dir":str(OUT)},ensure_ascii=False));return
    bp=OUT/"manifests/formal_base_manifest.csv";ip=OUT/"manifests/formal_image_manifest.csv"
    if not bp.exists() or not ip.exists():
        bases,images,_,result=export(cfg_path)
    else:
        with bp.open(encoding="utf-8-sig",newline="") as f:bases=list(csv.DictReader(f))
        with ip.open(encoding="utf-8-sig",newline="") as f:images=list(csv.DictReader(f))
        config=load_config(cfg_path);validate_config(config);result=validate(bases,images,config)
    if a.mode=="render-full":
        if not a.confirm_full_render_2304: raise SystemExit("Full render blocked; pass --confirm-full-render-2304 after review")
        target=(a.render_output_dir.resolve() if a.render_output_dir else ROOT/"data/formal_benchmark_v2")
        if target.exists() and any(target.iterdir()): raise SystemExit(f"Full render output must be empty: {target}")
        target.mkdir(parents=True,exist_ok=True);render_formal(target,subset=False)
        print(json.dumps({"mode":a.mode,"bases":576,"images":2304,"output_dir":str(target)},ensure_ascii=False));return
    if a.mode=="render-subset":
        subset=select_render_subset(bases,OUT)
        write_csv(OUT/"manifests/render_validation_subset.csv",subset)
        target=(a.render_output_dir.resolve() if a.render_output_dir else OUT/"render_validation_only")
        render_formal(target)
        print(json.dumps({"mode":a.mode,"bases":len(subset),"images":96,"output_dir":str(target)},ensure_ascii=False));return
    write_json(OUT/"reports/VALIDATION_RESULTS.json",result)
    if a.mode=="dry-run":write_json(OUT/"reports/GENERATOR_DRY_RUN.json",{"status":result["status"],"images_rendered":0,"renderer_invoked":False,"api_calls":0,"network":False,"bases":len(bases),"states":len(images)})
    print(json.dumps({"mode":a.mode,"validation":result["status"],"bases":len(bases),"states":len(images),"errors":result["errors"][:10]},ensure_ascii=False))
    if result["status"]!="PASS":raise SystemExit(2)


def select_render_subset(bases: list[dict], out: Path) -> list[dict]:
    chosen=[]; level_cycle=("Small","Medium","Large");dist_cycle=("well_separated","near_equal","outlier")
    for ci,chart in enumerate(CHARTS):
        rows=[b for b in bases if b["chart_type"]==chart]
        if chart in ("A1","A2"):
            high=next(b for b in rows if b["complexity_level"]=="High" and b["magnitude_level"]=="Large" and b["direction"]=="Positive" and b["value_distribution"]=="outlier")
            low=next(b for b in rows if b["complexity_level"]=="Low" and b["magnitude_level"]=="Large" and b["direction"]=="Negative" and b["value_distribution"] in ("near_equal","well_separated"))
        else:
            hdir="Positive" if ci%2==0 else "Negative";ldir="Negative" if hdir=="Positive" else "Positive"
            hdist=dist_cycle[ci%3];ldist=dist_cycle[(ci+1)%3]
            high=next((b for b in rows if b["complexity_level"]=="High" and b["magnitude_level"]=="Large" and b["direction"]==hdir and b["value_distribution"]==hdist),None)
            if high is None:high=next(b for b in rows if b["complexity_level"]=="High" and b["magnitude_level"]=="Large" and b["direction"]==hdir)
            lm=level_cycle[ci%3]
            low=next((b for b in rows if b["complexity_level"]=="Low" and b["magnitude_level"]==lm and b["direction"]==ldir and b["value_distribution"]==ldist),None)
            if low is None:low=next(b for b in rows if b["complexity_level"]=="Low" and b["magnitude_level"]==lm and b["direction"]==ldir)
        chosen.extend([high,low])
    return [{"base_id":b["base_id"],"chart_type":b["chart_type"],"complexity_level":b["complexity_level"],"magnitude_level":b["magnitude_level"],"direction":b["direction"],"value_distribution":b["value_distribution"],"target_position":b["target_position"],"purpose":"render_validation_only"} for b in chosen]

if __name__=="__main__":main()
