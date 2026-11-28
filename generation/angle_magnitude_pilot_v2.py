"""Isolated A1/A2 magnitude-calibration pilot v2.

This module only writes to calibration/angle_magnitude_pilot_v2. It reuses
Pilot v1's reviewed pie/donut renderer and does not modify or render its other
ten chart subtypes.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from generation import chart_pilot as v1pilot
from generation.chart_pilot import build_renderer_config, draw_angle_shared, sha256_file
from generation import generate as formal
import matplotlib
matplotlib.use("Agg")

LEVELS = ("Small", "Medium", "Large")
DIRECTIONS = ("Positive", "Negative")
VARIANT_ORDER = ("S0", "S2_SMALL_POSITIVE", "S2_SMALL_NEGATIVE", "S2_MEDIUM_POSITIVE", "S2_MEDIUM_NEGATIVE", "S2_LARGE_POSITIVE", "S2_LARGE_NEGATIVE")


def dump_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def values_for_state(subtype: dict, state: str, level: str | None, direction: str | None, pilot: dict):
    """Return E/T/V and magnitude metadata; S1/S3 are retained for compatibility."""
    e = dict(subtype["expected"])
    t, v = dict(e), dict(e)
    primary, comp = subtype["target_member"], subtype["compensation_member"]
    r = 0.0 if level is None else float(pilot["angle"]["relative_magnitude_parameters"][level])
    sign = 1 if direction != "Negative" else -1
    if level is not None:
        vp = e[primary] * (1.0 + r) if direction == "Positive" else e[primary] / (1.0 + r)
        delta = vp - e[primary]
        v[primary] = vp
        v[comp] = e[comp] - delta
    if state == "S0":
        t, v = dict(e), dict(e)
    elif state == "S1":
        t, v = dict(v), dict(e)
    elif state == "S2":
        t = dict(e)
    elif state == "S3":
        t = dict(v)
    else:
        raise ValueError(f"Unsupported ETV state: {state}")
    return e, t, v, r, sign


def identity(pilot: dict, config_sha: str, renderer_sha: str, subtype: dict, variant: str):
    base_id = f"ANGLE-PILOT-{subtype['type_id']}-BASE-V2"
    seed = int(pilot["seed"]) + (1 if subtype["type_id"] == "A1" else 2)
    token = hashlib.sha256(f"{pilot['dataset_version']}|{config_sha}|{renderer_sha}|{base_id}|{variant}|{seed}".encode()).hexdigest()[:12]
    return f"IMG-{base_id}-{variant}-{token}", base_id, seed


def render_one(root: Path, pilot: dict, cfg: dict, subtype: dict, variant: str, level: str | None,
               direction: str | None, config_sha: str, renderer_sha: str):
    state = "S0" if level is None else "S2"
    e, t, v, r, _ = values_for_state(subtype, state, level, direction, pilot)
    fig, geometry = draw_angle_shared(subtype, e, t, v, cfg)
    image_id, base_id, seed = identity(pilot, config_sha, renderer_sha, subtype, variant)
    out_dir = root / "images" / subtype["type_id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{image_id}.png"
    svg = out_dir / f"{image_id}.svg"
    fig.savefig(png, dpi=cfg["renderer"]["dpi"], facecolor="white", metadata={"Title": image_id, "Description": "Angle magnitude calibration pilot v2; not a formal benchmark image"})
    with matplotlib.rc_context({"svg.hashsalt": image_id}):
        fig.savefig(svg, format="svg", facecolor="white", metadata={"Title": image_id, "Description": "Angle magnitude calibration pilot v2", "Date": None})
    import matplotlib.pyplot as plt
    plt.close(fig)

    primary, comp = subtype["target_member"], subtype["compensation_member"]
    delta_pp = float(v[primary] - e[primary]) if state == "S2" else 0.0
    actual_relative = delta_pp / float(e[primary]) if e[primary] else None
    angle_delta = delta_pp * 3.6
    events = []
    if state == "S2":
        for member in (primary, comp):
            events.append({"member_id": member, "series_id": "shares", "error_type": "INCORRECT_ENCODING"})
    values = [{"member_id": m, "member_name": m, "series_id": "shares", "series_name": "Shares", "E": e[m], "T": t[m], "V": v[m], "unit": "percent"} for m in e]
    angle_meta = {
        "primary_target": primary,
        "compensation_target": comp,
        "original_share": {"primary": e[primary], "compensation": e[comp]},
        "perturbed_share": {"primary": v[primary], "compensation": v[comp]},
        "start_angle_deg": pilot["angle"]["start_angle_deg"],
        "member_order": list(subtype["members"]),
        "sector_geometry": geometry["sectors"],
        "adjacency_relation": "adjacent_in_fixed_member_order",
        "coupling_group_id": f"{base_id}-A-B-COUPLED",
    }
    gt = {
        "synthetic": True, "pilot_version": pilot["pilot_version"], "dataset_version": pilot["dataset_version"],
        "config_version": pilot["config_version"], "split": pilot["split"], "config_sha256": config_sha,
        "renderer_sha256": renderer_sha, "renderer_version": pilot["renderer_version"], "random_seed": seed,
        "image_id": image_id, "base_id": base_id, "variant_id": variant, "chart_type": subtype["type_id"],
        "chart_name": subtype["name"], "encoding_family": "angle", "state": state, "state_internal": state,
        "target_member": primary, "target_series": "shares", "compensation_member": comp,
        "expected_matrix": e, "text_matrix": t, "visual_matrix": v, "values": values,
        "expected_values": [{"member_id": m, "series_id": "shares", "value": e[m], "unit": "percent"} for m in e],
        "printed_text_values": [{"member_id": m, "series_id": "shares", "value": t[m], "unit": "percent"} for m in t],
        "visual_values": [{"member_id": m, "series_id": "shares", "value": v[m], "unit": "percent"} for m in v],
        "magnitude_parameter": r, "actual_relative_error": actual_relative,
        "absolute_percentage_point_error": abs(delta_pp), "signed_percentage_point_change": delta_pp,
        "angular_error_degrees": angle_delta, "absolute_angular_error_degrees": abs(angle_delta),
        "direction": direction, "perturbation_level": level,
        "magnitude_semantics": "relative_to_primary_E; negative actual relative error is -r/(1+r)",
        "rounding_applied": False, "error_events": events,
        "encoding_error_events": [x for x in events if x["error_type"] == "INCORRECT_ENCODING"],
        "angle_geometry": angle_meta, "geometry": geometry,
        "plot_bbox": geometry["plot_area_bbox_px"], "mark_bbox": {k: x["bbox_px"] for k, x in geometry["marks"].items()},
        "label_bbox": {k: x["bbox_px"] for k, x in geometry["labels"].items()},
        "paired_reference_id": None if state == "S0" else identity(pilot, config_sha, renderer_sha, subtype, "S0")[0],
        "image_path": png.relative_to(root).as_posix(), "vector_path": svg.relative_to(root).as_posix(),
    }
    gt_path = root / "ground_truth" / subtype["type_id"] / f"{image_id}.json"
    dump_json(gt_path, gt)
    row = {
        "pilot_version": pilot["pilot_version"], "dataset_version": pilot["dataset_version"],
        "chart_type": subtype["type_id"], "chart_name": subtype["name"], "base_id": base_id,
        "variant_id": variant, "state": state, "level": level, "direction": direction,
        "image_id": image_id, "paired_reference_id": gt["paired_reference_id"],
        "image_path": png.relative_to(root).as_posix(), "vector_path": svg.relative_to(root).as_posix(),
        "ground_truth_path": gt_path.relative_to(root).as_posix(), "image_sha256": sha256_file(png),
        "vector_sha256": sha256_file(svg), "E_primary": e[primary], "T_primary": t[primary],
        "V_primary": v[primary], "E_compensation": e[comp], "T_compensation": t[comp],
        "V_compensation": v[comp], "magnitude_parameter": r, "actual_relative_error": actual_relative,
        "absolute_percentage_point_error": abs(delta_pp), "angular_error_degrees": angle_delta,
        "absolute_angular_error_degrees": abs(angle_delta), "sum_V": sum(v.values()),
        "config_sha256": config_sha, "renderer_sha256": renderer_sha,
    }
    return row


def build(root: Path, config_path: Path):
    pilot = json.loads(config_path.read_text(encoding="utf-8"))
    config_sha = sha256_file(config_path)
    renderer_sha = hashlib.sha256(Path(__file__).read_bytes() + Path(formal.__file__).read_bytes() + Path(v1pilot.__file__).read_bytes()).hexdigest()
    cfg = build_renderer_config(pilot)
    rows = []
    for subtype in pilot["chart_subtypes"]:
        rows.append(render_one(root, pilot, cfg, subtype, "S0", None, None, config_sha, renderer_sha))
        for level in LEVELS:
            for direction in DIRECTIONS:
                variant = f"S2_{level.upper()}_{direction.upper()}"
                rows.append(render_one(root, pilot, cfg, subtype, variant, level, direction, config_sha, renderer_sha))
    md = root / "manifests"; md.mkdir(parents=True, exist_ok=True)
    with (md / "image_manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (md / "image_manifest.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n" for x in rows), encoding="utf-8")
    dump_json(md / "pilot_summary.json", {"pilot_version": pilot["pilot_version"], "dataset_version": pilot["dataset_version"], "count": len(rows), "S0": sum(x["state"] == "S0" for x in rows), "S2": sum(x["state"] == "S2" for x in rows), "subtypes": 2, "config_sha256": config_sha, "renderer_sha256": renderer_sha, "status": "angle_calibration_review_only"})
    return rows, pilot, cfg
