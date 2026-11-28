"""Isolated 12-subtype ETV chart-generation calibration pilot.

This module leaves the v1.1.1 formal dataset builder untouched and writes only
under calibration/chart_generation_pilot_v1 (or an explicit isolated root).
It reuses the fixed-layout production helpers for vertical bar/dot and angle
charts, and adds horizontal and stacked Cartesian renderers.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import Affine2D

from generation import generate as formal

LEVEL_VARIANTS = [
    ("Small", "Positive"), ("Small", "Negative"),
    ("Medium", "Positive"), ("Medium", "Negative"),
    ("Large", "Positive"), ("Large", "Negative"),
]
COLORS = formal.COLORS


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def image_identity(pilot: dict, config_sha: str, renderer_sha: str, subtype: dict, variant_id: str) -> tuple[str, int]:
    seed=int(pilot["seed"])+int(subtype["type_id"][1:])
    base_id=f"PILOT-{subtype['type_id']}-BASE-01"
    identity=f"{pilot['dataset_version']}|{config_sha}|{renderer_sha}|{base_id}|{variant_id}|{seed}"
    return f"IMG-{base_id}-{variant_id}-{hashlib.sha256(identity.encode()).hexdigest()[:12]}",seed


def dump_json(path: Path, value: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def build_renderer_config(pilot: dict) -> dict:
    source = json.loads((Path(__file__).resolve().parents[1] / "configs" / "dev_config.json").read_text(encoding="utf-8"))
    source["dataset_version"] = pilot["dataset_version"]
    source["renderer"] = dict(pilot["renderer"])
    source["axes"] = {"y_min": pilot["numeric_axis"]["min"], "y_max": pilot["numeric_axis"]["max"], "y_ticks": pilot["numeric_axis"]["ticks"], "x_margin": 0.08}
    source["structures"].update({
        "single_bar": {"bar_width": 0.58}, "grouped_bar": {"bar_width": 0.34},
        "single_dot": {"marker_size": 78, "markers": ["o"]}, "multi_dot": {"marker_size": 68, "markers": ["o", "D"]},
        "pie": {"start_angle": pilot["angle"]["start_angle_deg"], "outside_label_radius": 1.28},
        "donut": {"start_angle": pilot["angle"]["start_angle_deg"], "outside_label_radius": 1.28, "hole_radius": 0.48},
    })
    return source


def axes_variant(subtype: dict, level: str | None, direction: str | None, pilot: dict):
    e = {s: dict(v) for s, v in subtype["expected"].items()}
    t = {s: dict(v) for s, v in e.items()}
    v = {s: dict(vs) for s, vs in e.items()}
    if level is not None:
        delta_requested = pilot["axis_span_magnitudes"][level] * (pilot["numeric_axis"]["max"]-pilot["numeric_axis"]["min"])
        sign = 1 if direction == "Positive" else -1
        m, s = subtype["target_member"], subtype["target_series"]
        value = e[s][m]
        # All chosen values/deltas are integral; retain pre/post rounding fields
        # so any future fractional configuration is auditable.
        unrounded = value + sign*delta_requested
        realized = int(round(unrounded))
        v[s][m] = realized
        delta_realized = realized-value
    else:
        delta_requested = delta_realized = 0
    return e, t, v, delta_requested, delta_realized


def angle_variant(subtype: dict, level: str | None, direction: str | None, pilot: dict):
    e = dict(subtype["expected"])
    t, v = dict(e), dict(e)
    primary, comp = subtype["target_member"], subtype["compensation_member"]
    delta = 0 if level is None else int(pilot["angle_percentage_point_magnitudes"][level])
    sign = 1 if direction == "Positive" else -1
    if level is not None:
        v[primary] += sign*delta
        v[comp] -= sign*delta
    return e, t, v, delta, sign*delta


def values_for_state(subtype: dict, state: str, level: str | None, direction: str | None, pilot: dict):
    """Four-state extension retained for future compatibility; pilot emits S0/S2 only."""
    if subtype["encoding_family"] == "angle":
        e, t, v, req, real = angle_variant(subtype, level, direction, pilot)
        affected = [subtype["target_member"], subtype["compensation_member"]]
        target = subtype["target_member"]
        if state == "S1": t = dict(v); v = dict(e)
        elif state == "S3": t = dict(v)
        elif state == "S0": t = dict(e); v = dict(e)
        elif state == "S2": t = dict(e)
        return e, t, v, req, real, affected, target
    e, t, v, req, real = axes_variant(subtype, level, direction, pilot)
    target, series = subtype["target_member"], subtype["target_series"]
    affected = [target]
    if state == "S1":
        t[series][target] = v[series][target]; v = {s: dict(vs) for s, vs in e.items()}
    elif state == "S3":
        t[series][target] = v[series][target]
    elif state == "S0":
        t = {s: dict(vs) for s, vs in e.items()}; v = {s: dict(vs) for s, vs in e.items()}
    elif state == "S2":
        t = {s: dict(vs) for s, vs in e.items()}
    return e, t, v, req, real, affected, target


def map_matrix_values(matrix: dict, unit="value"):
    return [{"member_id":m,"member_name":m,"series_id":s,"series_name":s,"value":value,"unit":unit} for s, values in matrix.items() for m, value in values.items()]


def matrix_events(e: dict, t: dict, v: dict):
    events=[]
    for s in e:
        for m in e[s]:
            if t[s][m] is not None and t[s][m] != e[s][m]: events.append({"member_id":m,"series_id":s,"error_type":"INCORRECT_LABEL"})
            if v[s][m] != e[s][m]: events.append({"member_id":m,"series_id":s,"error_type":"INCORRECT_ENCODING"})
    return events


def angle_events(e: dict, t: dict, v: dict):
    events=[]
    for m in e:
        if t[m] is not None and t[m] != e[m]: events.append({"member_id":m,"series_id":"shares","error_type":"INCORRECT_LABEL"})
        if v[m] != e[m]: events.append({"member_id":m,"series_id":"shares","error_type":"INCORRECT_ENCODING"})
    return events


def top_left_bbox(artist, height):
    return formal.pixel_bbox(artist, height)


def draw_horizontal(subtype, e, t, v, cfg):
    r=cfg["renderer"]; fig,ax=plt.subplots(figsize=tuple(r["figsize_inches"]),dpi=r["dpi"])
    fig.patch.set_facecolor("white");ax.set_facecolor("white")
    members=subtype["members"];series=list(e);n=len(members);k=len(series);ys=np.arange(n,dtype=float)
    marks={};labels={};artists={};renderer=subtype["renderer"]
    if renderer=="horizontal_stacked_bar":
        left=np.zeros(n)
        for si,s in enumerate(series):
            vals=np.array([v[s][m] for m in members],dtype=float)
            bars=ax.barh(ys,vals,left=left,height=.58,color=COLORS[si],edgecolor="#303030",linewidth=.55,label=s,zorder=3)
            for i,m in enumerate(members):
                key=f"{m}|{s}";start=float(left[i]);end=start+float(vals[i]);artists[key]=(bars[i],float(vals[i]),start,end,si)
                labels[key]=ax.text((start+end)/2,ys[i],str(t[s][m]),ha="center",va="center",fontsize=r["label_font_size"],color="#111111",zorder=5)
            left+=vals
        ax.set_xlim(cfg["axes"]["y_min"],cfg["axes"]["y_max"]);ax.set_xticks(cfg["axes"]["y_ticks"])
    else:
        for si,s in enumerate(series):
            offset=(si-(k-1)/2)*.24
            color=COLORS[si]
            if renderer=="horizontal_bar":
                vals=[v[s][m] for m in members]
                bars=ax.barh(ys+offset,vals,height=.22 if k>1 else .42,color=color,edgecolor="#303030",linewidth=.55,label=s,zorder=3)
                for i,m in enumerate(members):
                    key=f"{m}|{s}";artists[key]=(bars[i],float(vals[i]),None,None,si)
                    labels[key]=ax.annotate(str(t[s][m]),(float(vals[i]),ys[i]+offset),xytext=(4,0),textcoords="offset points",ha="left",va="center",fontsize=r["label_font_size"],color="#222222",annotation_clip=False)
            elif renderer=="horizontal_dot":
                vals=[v[s][m] for m in members]
                marker=("o","D")[si%2]
                scatter=ax.scatter(vals,ys+offset,s=78 if k==1 else 68,marker=marker,c=color,edgecolors="#303030",linewidths=.55,label=s,zorder=4)
                for i,m in enumerate(members):
                    key=f"{m}|{s}";artists[key]=(float(vals[i]),float(ys[i]+offset),scatter,None,None)
                    labels[key]=ax.annotate(str(t[s][m]),(float(vals[i]),float(ys[i]+offset)),xytext=(5,0),textcoords="offset points",ha="left",va="center",fontsize=r["label_font_size"],annotation_clip=False)
            else: raise ValueError(renderer)
        ax.set_xlim(cfg["axes"]["y_min"],cfg["axes"]["y_max"]);ax.set_xticks(cfg["axes"]["y_ticks"])
    ax.set_yticks(ys,members);ax.invert_yaxis();ax.set_xlabel("Value");ax.set_ylabel("Member")
    ax.grid(axis="x",alpha=r["grid_alpha"],zorder=0);ax.set_axisbelow(True)
    legend=ax.legend(frameon=False,loc="lower center",bbox_to_anchor=(0.5,1.15),ncols=k) if k>1 else None
    ax.set_title(f"{cfg['dataset_version']} · {subtype['name']}")
    layout=dict(r["fixed_subplot"])
    if k>1: layout["top"]=0.78
    fig.subplots_adjust(**layout);fig.canvas.draw();w,h=fig.canvas.get_width_height()
    for key,item in artists.items():
        if renderer in ("horizontal_bar","horizontal_stacked_bar"):
            bar,val,start,end,si=item
            record={"bbox_px":top_left_bbox(bar,h),"value":val,"geometry_reliability":"renderer_bbox","mark_type":"bar"}
            if start is not None: record.update({"segment_value":val,"segment_start":start,"segment_end":end,"stack_level":si+1})
            marks[key]=record
        else:
            x,y,sc,_,_=item;center=ax.transData.transform((x,y));path=sc.get_paths()[0];box=path.transformed(Affine2D(sc.get_transforms()[0])).get_extents()
            marks[key]={"center_px":[round(center[0],2),round(h-center[1],2)],"bbox_px":[round(center[0]+box.x0,2),round(h-(center[1]+box.y1),2),round(center[0]+box.x1,2),round(h-(center[1]+box.y0),2)],"value":x,"geometry_reliability":"renderer_marker_path_bbox","mark_type":"point"}
    label_geom={}
    for key,art in labels.items():
        pos=art.xy if hasattr(art,"xy") else art.get_position();anchor=ax.transData.transform(pos)
        label_geom[key]={"bbox_px":top_left_bbox(art,h),"text":art.get_text(),"anchor_px":[round(anchor[0],2),round(h-anchor[1],2)],"anchor_data":[float(pos[0]),float(pos[1])]}
    tr=ax.transData;p0,px,py=tr.transform((0,0)),tr.transform((1,0)),tr.transform((0,1))
    geom={"image_size_px":[w,h],"plot_area_bbox_px":top_left_bbox(ax,h),"marks":marks,"labels":label_geom,"legend_bbox_px":top_left_bbox(legend,h),"orientation":"horizontal","axes":{"numeric_axis":"x","category_axis":"y","xlim":[float(x) for x in ax.get_xlim()],"ylim":[float(x) for x in ax.get_ylim()],"xticks":[float(x) for x in ax.get_xticks()],"coordinate_transform":{"origin":"top_left_pixels","x_data_to_px":[round(px[0]-p0[0],6),round(px[1]-p0[1],6)],"y_data_to_px":[round(py[0]-p0[0],6),round(py[1]-p0[1],6)],"zero_px":[round(p0[0],3),round(h-p0[1],3)]}}}
    return fig,geom


def draw_stacked_vertical(subtype,e,t,v,cfg):
    r=cfg["renderer"];fig,ax=plt.subplots(figsize=tuple(r["figsize_inches"]),dpi=r["dpi"])
    fig.patch.set_facecolor("white");ax.set_facecolor("white")
    members=subtype["members"];series=list(e);x=np.arange(len(members));bottom=np.zeros(len(members));marks={};labels={};bar_artists={}
    for si,s in enumerate(series):
        vals=np.array([v[s][m] for m in members],dtype=float)
        bars=ax.bar(x,vals,bottom=bottom,width=.62,color=COLORS[si],edgecolor="#303030",linewidth=.55,label=s,zorder=3)
        for i,m in enumerate(members):
            key=f"{m}|{s}";start=float(bottom[i]);end=start+float(vals[i]);bar=bars[i]
            bar_artists[key]=bar
            marks[key]={"bbox_px":top_left_bbox(bar,int(fig.bbox.height)),"value":float(vals[i]),"segment_value":float(vals[i]),"segment_start":start,"segment_end":end,"stack_level":si+1,"total_stack_value":float(sum(v[ss][m] for ss in series)),"geometry_reliability":"renderer_bbox","mark_type":"stack_segment"}
            labels[key]=ax.text(x[i],start+vals[i]/2,str(t[s][m]),ha="center",va="center",fontsize=r["label_font_size"],color="#111111",zorder=5)
        bottom+=vals
    ax.set_ylim(cfg["axes"]["y_min"],cfg["axes"]["y_max"]);ax.set_yticks(cfg["axes"]["y_ticks"]);ax.set_xticks(x,members)
    ax.set_ylabel("Value");ax.set_xlabel("Member");ax.grid(axis="y",alpha=r["grid_alpha"],zorder=0);ax.set_axisbelow(True)
    legend=ax.legend(frameon=False,loc="lower center",bbox_to_anchor=(0.5,1.15),ncols=len(series));ax.set_title(f"{cfg['dataset_version']} · {subtype['name']}")
    ax.set_ylim(cfg["axes"]["y_min"],cfg["axes"]["y_max"]);layout=dict(r["fixed_subplot"]);layout["top"]=0.78;fig.subplots_adjust(**layout);fig.canvas.draw();w,h=fig.canvas.get_width_height()
    for key,bar in bar_artists.items(): marks[key]["bbox_px"]=top_left_bbox(bar,h)
    for key,art in labels.items():
        pos=art.get_position();anchor=ax.transData.transform(pos);marks[key]["label_bbox_px"]=top_left_bbox(art,h);marks[key]["label_anchor_px"]=[round(anchor[0],2),round(h-anchor[1],2)]
    tr=ax.transData;p0,px,py=tr.transform((0,0)),tr.transform((1,0)),tr.transform((0,1))
    geom={"image_size_px":[w,h],"plot_area_bbox_px":top_left_bbox(ax,h),"marks":marks,"labels":{key:{"bbox_px":top_left_bbox(a,h),"text":a.get_text(),"anchor_px":marks[key]["label_anchor_px"],"anchor_data":[float(x) for x in a.get_position()]} for key,a in labels.items()},"legend_bbox_px":top_left_bbox(legend,h),"orientation":"vertical","axes":{"numeric_axis":"y","category_axis":"x","xlim":[float(q) for q in ax.get_xlim()],"ylim":[float(q) for q in ax.get_ylim()],"yticks":[float(q) for q in ax.get_yticks()],"coordinate_transform":{"origin":"top_left_pixels","x_data_to_px":[round(px[0]-p0[0],6),round(px[1]-p0[1],6)],"y_data_to_px":[round(py[0]-p0[0],6),round(py[1]-p0[1],6)],"zero_px":[round(p0[0],3),round(h-p0[1],3)]}}}
    return fig,geom


def draw_vertical_shared(subtype,e,t,v,cfg):
    renderer=subtype["renderer"]
    kind={"vertical_bar":"grouped_bar" if len(subtype["series"])>1 else "single_bar","vertical_dot":"multi_dot" if len(subtype["series"])>1 else "single_dot"}[renderer]
    base={"members":subtype["members"],"chart_type_label":subtype["name"]}
    return formal.draw_axis_chart(kind,base,"S2",e,t,v,cfg)


def draw_angle_shared(subtype,e,t,v,cfg):
    renderer=subtype["renderer"]
    base={"chart_type_label":subtype["name"],"label_layout":subtype["label_layout"],"target_pair":[subtype["target_member"],subtype["compensation_member"]]}
    return formal.draw_pie(renderer,base,e,t,v,cfg)


def render_variant(out_root: Path, pilot: dict, cfg: dict, subtype: dict, variant_id: str, level: str|None, direction: str|None, config_sha: str, renderer_sha: str):
    state="S0" if level is None else "S2"
    e,t,v,delta_requested,delta_realized,affected,target=values_for_state(subtype,state,level,direction,pilot)
    if subtype["encoding_family"]=="angle":
        if subtype["renderer"] not in ("pie","donut"): raise ValueError("unknown angle renderer")
        fig,geometry=draw_angle_shared(subtype,e,t,v,cfg)
        values=[{"member_id":m,"member_name":m,"series_id":"shares","series_name":"Shares","E":e[m],"T":t[m],"V":v[m],"unit":"percent","segment_value":v[m]} for m in e]
        events=angle_events(e,t,v)
    else:
        if subtype["renderer"]=="vertical_stacked_bar": fig,geometry=draw_stacked_vertical(subtype,e,t,v,cfg)
        elif subtype["renderer"] in ("horizontal_bar","horizontal_dot","horizontal_stacked_bar"): fig,geometry=draw_horizontal(subtype,e,t,v,cfg)
        else: fig,geometry=draw_vertical_shared(subtype,e,t,v,cfg)
        values=[{"member_id":m,"member_name":m,"series_id":s,"series_name":s,"E":e[s][m],"T":t[s][m],"V":v[s][m],"unit":"value","segment_value":v[s][m] if "Segment" in s else None} for s in e for m in e[s]]
        events=matrix_events(e,t,v)
    if len(subtype["series"])>1 and subtype["encoding_family"]!="angle" and subtype["renderer"]!="vertical_stacked_bar" and subtype["renderer"]!="horizontal_stacked_bar":
        pass
    base_id=f"PILOT-{subtype['type_id']}-BASE-01"
    image_id,seed=image_identity(pilot,config_sha,renderer_sha,subtype,variant_id)
    subtype_dir=out_root/"images"/subtype["type_id"]
    png=subtype_dir/f"{image_id}.png";svg=subtype_dir/f"{image_id}.svg"
    png.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(png,dpi=cfg["renderer"]["dpi"],facecolor="white",metadata={"Title":image_id,"Description":"ETV calibration pilot; not a held-out benchmark image"})
    with matplotlib.rc_context({"svg.hashsalt":image_id}):
        fig.savefig(svg,format="svg",facecolor="white",metadata={"Title":image_id,"Description":"ETV calibration pilot; not a held-out benchmark image","Date":None})
    plt.close(fig)
    gt_path=out_root/"ground_truth"/subtype["type_id"]/f"{image_id}.json"
    span=pilot["numeric_axis"]["max"]-pilot["numeric_axis"]["min"]
    primary_key=(subtype["target_member"],subtype.get("target_series","shares"))
    primary_value=next(x for x in values if (x["member_id"],x["series_id"])==primary_key)
    abs_err=abs(primary_value["V"]-primary_value["E"]) if state=="S2" else 0
    relative=abs_err/abs(primary_value["E"]) if primary_value["E"] else None
    normalized=abs_err/span if subtype["encoding_family"]!="angle" else None
    axis_limits=geometry.get("axes")
    angle_metadata=None
    if subtype["encoding_family"]=="angle":
        sec=geometry["sectors"];primary=subtype["target_member"];comp=subtype["compensation_member"]
        angle_metadata={"primary_target":primary,"compensation_target":comp,"original_share":{"primary":e[primary],"compensation":e[comp]},"perturbed_share":{"primary":v[primary],"compensation":v[comp]},"start_angle":pilot["angle"]["start_angle_deg"],"end_angle_by_member":{m:sec[m]["theta_end_deg"] for m in sec},"wedge_angle_by_member":{m:round(sec[m]["theta_end_deg"]-sec[m]["theta_start_deg"],4) for m in sec},"adjacency_relation":"adjacent_in_fixed_member_order","coupling_group_id":f"{base_id}-ANGLE-PAIR"}
    stack_metadata=None
    if subtype["renderer"] in ("vertical_stacked_bar","horizontal_stacked_bar"):
        stack_metadata=[]
        for m in subtype["members"]:
            start=0
            for si,s in enumerate(subtype["series"]):
                value=v[s][m];stack_metadata.append({"member_id":m,"segment_id":s,"segment_value":value,"segment_start":start,"segment_end":start+value,"stack_level":si+1,"total_stack_value":sum(v[ss][m] for ss in subtype["series"])});start+=value
    orientation=geometry.get("orientation", "angle" if subtype["encoding_family"]=="angle" else ("horizontal" if "horizontal" in subtype["renderer"] else "vertical"))
    paired_reference_id=None if state=="S0" else image_identity(pilot,config_sha,renderer_sha,subtype,"S0")[0]
    gt={"synthetic":True,"pilot_version":pilot["pilot_version"],"dataset_version":pilot["dataset_version"],"split":"calibration_pilot","config_sha256":config_sha,"renderer_sha256":renderer_sha,"renderer_version":pilot["renderer_version"],"random_seed":seed,"image_id":image_id,"base_id":base_id,"variant_id":variant_id,"chart_type":subtype["type_id"],"chart_name":subtype["name"],"encoding_family":subtype["encoding_family"],"orientation":orientation,"state":state,"state_internal":state,"member_id":primary_key[0],"series_id":primary_key[1],"E_target":primary_value["E"],"T_target":primary_value["T"],"V_target":primary_value["V"],"expected_values":map_matrix_values(e) if subtype["encoding_family"]!="angle" else [{"member_id":m,"series_id":"shares","value":e[m],"unit":"percent"} for m in e],"printed_text_values":map_matrix_values(t) if subtype["encoding_family"]!="angle" else [{"member_id":m,"series_id":"shares","value":t[m],"unit":"percent"} for m in t],"visual_values":map_matrix_values(v) if subtype["encoding_family"]!="angle" else [{"member_id":m,"series_id":"shares","value":v[m],"unit":"percent"} for m in v],"values":values,"expected_matrix":e,"text_matrix":t,"visual_matrix":v,"target":{"member_id":target,"series_id":primary_key[1]},"target_member":target,"target_series":primary_key[1],"affected_members":affected,"compensation_member":subtype.get("compensation_member"),"perturbation_level":level,"intended_magnitude_level":level,"perturbation_direction":direction,"error_direction":direction,"perturbation_unit":"percentage_points" if subtype["encoding_family"]=="angle" else "axis_span_fraction","magnitude_parameter":pilot["angle_percentage_point_magnitudes"].get(level) if subtype["encoding_family"]=="angle" and level else (pilot["axis_span_magnitudes"].get(level) if level else 0),"delta_requested":delta_requested,"delta_realized":delta_realized,"absolute_error":abs_err,"relative_error":relative,"normalized_axis_error":normalized,"realized_magnitude":abs(delta_realized),"rounding":{"unrounded_target_v":primary_value["E"]+delta_realized if subtype["encoding_family"]!="angle" else None,"rounding_applied":False},"axis_limits":axis_limits,"plot_bbox":geometry.get("plot_area_bbox_px"),"mark_bbox":{k:x.get("bbox_px") for k,x in geometry.get("marks",{}).items()},"label_bbox":{k:x.get("bbox_px") for k,x in geometry.get("labels",{}).items()},"encoding_error_events":[x for x in events if x["error_type"]=="INCORRECT_ENCODING"],"label_error_events":[x for x in events if x["error_type"]=="INCORRECT_LABEL"],"error_events":events,"geometry":geometry,"paired_reference_id":paired_reference_id,"angle_geometry":angle_metadata,"stack_segments":stack_metadata,"image_path":png.relative_to(out_root).as_posix(),"vector_path":svg.relative_to(out_root).as_posix()}
    dump_json(gt_path,gt)
    return {"pilot_version":pilot["pilot_version"],"dataset_version":pilot["dataset_version"],"chart_type":subtype["type_id"],"chart_name":subtype["name"],"encoding_family":subtype["encoding_family"],"orientation":orientation,"base_id":base_id,"variant_id":variant_id,"state":state,"perturbation_level":level,"perturbation_direction":direction,"image_id":image_id,"paired_reference_id":paired_reference_id,"image_path":png.relative_to(out_root).as_posix(),"vector_path":svg.relative_to(out_root).as_posix(),"ground_truth_path":gt_path.relative_to(out_root).as_posix(),"image_sha256":sha256_file(png),"vector_sha256":sha256_file(svg),"target_member":target,"target_series":primary_key[1],"E_target":primary_value["E"],"T_target":primary_value["T"],"V_target":primary_value["V"],"delta_requested":delta_requested,"delta_realized":delta_realized,"absolute_error":abs_err,"relative_error":relative,"normalized_axis_error":normalized,"config_sha256":config_sha,"renderer_sha256":renderer_sha}


def build_pilot(output_root: Path, config_path: Path):
    output_root=output_root.resolve();config_path=config_path.resolve()
    pilot=json.loads(config_path.read_text(encoding="utf-8"))
    config_sha=sha256_file(config_path)
    renderer_sha=sha256_bytes(Path(__file__).read_bytes()+Path(formal.__file__).read_bytes())
    cfg=build_renderer_config(pilot)
    manifest=[]
    for subtype in pilot["chart_subtypes"]:
        base_variants=[("S0",None,None)]+[(f"S2_{level.upper()}_{direction.upper()}",level,direction) for level,direction in LEVEL_VARIANTS]
        for variant_id,level,direction in base_variants:
            manifest.append(render_variant(output_root,pilot,cfg,subtype,variant_id,level,direction,config_sha,renderer_sha))
    out=output_root/"manifests";out.mkdir(parents=True,exist_ok=True)
    with (out/"image_manifest.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(manifest[0]));w.writeheader();w.writerows(manifest)
    (out/"image_manifest.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n" for r in manifest),encoding="utf-8")
    dump_json(out/"pilot_summary.json",{"pilot_version":pilot["pilot_version"],"dataset_version":pilot["dataset_version"],"count":len(manifest),"S0":sum(r["state"]=="S0" for r in manifest),"S2":sum(r["state"]=="S2" for r in manifest),"subtypes":len(pilot["chart_subtypes"]),"config_sha256":config_sha,"renderer_sha256":renderer_sha,"status":"generated_for_calibration_review_only"})
    return manifest,pilot,cfg
