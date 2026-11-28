"""Deterministic ETV development image and evaluator-GT generator."""
from __future__ import annotations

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

STATES = ("S0", "S1", "S2", "S3")
KINDS = ("single_bar", "grouped_bar", "single_dot", "multi_dot", "pie", "donut")
COLORS = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2", "#FF9DA6"]

# State-independent figure layout. tight_layout() measures the rendered text and
# can move the axes when S2/S3 label strings have different widths. Keep the
# plotting rectangle fixed; label artists may change their own extents only.
FIXED_SUBPLOT = {"left": 0.125, "right": 0.9, "bottom": 0.11, "top": 0.88}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def pixel_bbox(artist, height: int):
    if artist is None:
        return None
    try:
        b = artist.get_window_extent()
        if not np.isfinite([b.x0, b.y0, b.x1, b.y1]).all():
            return None
        return [round(float(b.x0), 2), round(float(height - b.y1), 2), round(float(b.x1), 2), round(float(height - b.y0), 2)]
    except Exception:
        return None


def base_values(rng: np.random.Generator, n: int, series_n: int) -> dict[str, dict[str, int]]:
    members = [chr(ord("A") + i) for i in range(n)]
    out = {}
    for si in range(series_n):
        values = rng.integers(62, 141, size=n).tolist()
        out[f"Series {chr(ord('A') + si)}"] = dict(zip(members, values))
    return out


def pie_shares(rng: np.random.Generator, n: int, minimum: float) -> dict[str, int]:
    # Positive integer compositions summing to 100; reserve min_share for each member.
    reserve = int(math.ceil(minimum))
    if n * reserve >= 100:
        raise ValueError(f"minimum share {minimum} incompatible with {n} members")
    rem = 100 - n * reserve
    raw = rng.dirichlet(np.ones(n) * 3.2) * rem
    ints = np.floor(raw).astype(int)
    for ix in np.argsort(-(raw - ints))[: rem - int(ints.sum())]:
        ints[ix] += 1
    values = (ints + reserve).tolist()
    return {chr(ord("A") + i): int(v) for i, v in enumerate(values)}


def state_values(kind: str, base: dict, state: str, target: tuple[str, str], cfg: dict):
    if kind in ("pie", "donut"):
        e = dict(base["shares"])
        t, v = dict(e), dict(e)
        m1, m2 = base["target_pair"]
        if state in ("S1", "S3"):
            t[m1], t[m2] = t[m2], t[m1]
        if state in ("S2", "S3"):
            v[m1], v[m2] = v[m2], v[m1]
        return e, t, v
    e = base["expected_matrix"]
    t = {s: dict(vals) for s, vals in e.items()}
    v = {s: dict(vals) for s, vals in e.items()}
    member, series = target
    x = e[series][member]
    mag = cfg["error"]["relative_magnitude_candidate"]
    direction = base["direction"]
    changed = int(round(x * (1 + mag if direction == "UP" else 1 - mag)))
    if state in ("S1", "S3"):
        t[series][member] = changed
    if state in ("S2", "S3"):
        v[series][member] = changed
    return e, t, v


def error_events(kind: str, e: dict, t: dict, v: dict, base: dict):
    events = []
    if kind in ("pie", "donut"):
        members = list(e)
        for m in members:
            if t[m] is not None and t[m] != e[m]:
                events.append({"member_id": m, "series_id": "shares", "error_type": "INCORRECT_LABEL"})
            if v[m] != e[m]:
                events.append({"member_id": m, "series_id": "shares", "error_type": "INCORRECT_ENCODING"})
    else:
        for s in e:
            for m in e[s]:
                if t[s][m] is not None and t[s][m] != e[s][m]:
                    events.append({"member_id": m, "series_id": s, "error_type": "INCORRECT_LABEL"})
                if v[s][m] != e[s][m]:
                    events.append({"member_id": m, "series_id": s, "error_type": "INCORRECT_ENCODING"})
    return events


def draw_axis_chart(kind: str, base: dict, state: str, e: dict, t: dict, v: dict, cfg: dict, diagnostic=None):
    r = cfg["renderer"]
    dpi = r["dpi"]
    fig, ax = plt.subplots(figsize=tuple(r["figsize_inches"]), dpi=dpi)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    members = base["members"]
    series = list(e)
    n, k = len(members), len(series)
    x = np.arange(n)
    mark_artists, label_artists = {}, {}
    labels_visible = diagnostic != "no_label"
    if kind in ("single_bar", "grouped_bar"):
        width = cfg["structures"][kind]["bar_width"]
        for si, s in enumerate(series):
            offset = (si - (k - 1) / 2) * width
            vals = [v[s][m] for m in members]
            bars = ax.bar(x + offset, vals, width=width * 0.92 if k > 1 else width, color=COLORS[si], edgecolor="#303030", linewidth=0.55, label=s, zorder=3)
            for i, m in enumerate(members):
                key = f"{m}|{s}"
                mark_artists[key] = bars[i]
                if labels_visible:
                    label_artists[key] = ax.annotate(str(t[s][m]), (x[i] + offset, vals[i]), xytext=(0, r["label_gap_points"]), textcoords="offset points", ha="center", va="bottom", fontsize=r["label_font_size"], color="#222222", annotation_clip=False)
    else:
        for si, s in enumerate(series):
            offset = (si - (k - 1) / 2) * 0.16
            vals = [v[s][m] for m in members]
            sc = ax.scatter(x + offset, vals, s=cfg["structures"][kind]["marker_size"], marker=(cfg["structures"][kind].get("markers") or ["o"])[si % len(cfg["structures"][kind].get("markers") or ["o"])], c=COLORS[si], edgecolors="#303030", linewidths=0.55, label=s, zorder=4)
            for i, m in enumerate(members):
                key = f"{m}|{s}"
                mark_artists[key] = (float(x[i] + offset), float(vals[i]), sc)
                if labels_visible:
                    # Diamond/large point paths can extend farther than their
                    # nominal scalar size; add a small fixed text-only gap so
                    # the rendered glyph clears the marker path bbox.
                    series_label_offset = (r["label_gap_points"] + 2 + 18 * si) if kind == "multi_dot" else (r["label_gap_points"] + 2)
                    label_artists[key] = ax.annotate(str(t[s][m]), (x[i] + offset, vals[i]), xytext=(0, series_label_offset), textcoords="offset points", ha="center", va="bottom", fontsize=r["label_font_size"], annotation_clip=False)
    ax.set_ylim(cfg["axes"]["y_min"], cfg["axes"]["y_max"])
    ax.set_yticks(cfg["axes"]["y_ticks"])
    ax.set_xticks(x, members)
    ax.set_ylabel("Value")
    ax.grid(axis="y", alpha=r["grid_alpha"], zorder=0)
    ax.set_axisbelow(True)
    legend = None
    if k > 1:
        legend = ax.legend(frameon=False, loc="upper left", ncols=k)
    ax.set_title(f"{cfg['dataset_version']} | {base['chart_type_label']}")
    fig.subplots_adjust(**FIXED_SUBPLOT)
    fig.canvas.draw()
    width_px, height_px = fig.canvas.get_width_height()
    marks = {}
    labels = {}
    for key, art in mark_artists.items():
        if kind in ("single_bar", "grouped_bar"):
            marks[key] = {"bbox_px": pixel_bbox(art, height_px), "value": float(art.get_height()), "geometry_reliability": "renderer_bbox"}
        else:
            px = ax.transData.transform((art[0], art[1]))
            path = art[2].get_paths()[0]
            marker_transform = Affine2D(art[2].get_transforms()[0])
            marker_bbox = path.transformed(marker_transform).get_extents()
            marks[key] = {"center_px": [round(px[0], 2), round(height_px - px[1], 2)], "bbox_px": [round(px[0]+marker_bbox.x0,2), round(height_px-(px[1]+marker_bbox.y1),2), round(px[0]+marker_bbox.x1,2), round(height_px-(px[1]+marker_bbox.y0),2)], "value": art[1], "geometry_reliability": "renderer_marker_path_bbox"}
    for key, art in label_artists.items():
        anchor = ax.transData.transform(art.xy)
        labels[key] = {"bbox_px": pixel_bbox(art, height_px), "text": art.get_text(), "anchor_px": [round(float(anchor[0]), 2), round(float(height_px-anchor[1]), 2)], "anchor_data": [float(art.xy[0]), float(art.xy[1])]}
    trans = ax.transData
    p0, px, py = trans.transform((0, 0)), trans.transform((1, 0)), trans.transform((0, 1))
    transform = {"origin": "top_left_pixels", "x_data_to_px": [round(px[0]-p0[0], 6), round(px[1]-p0[1], 6)], "y_data_to_px": [round(py[0]-p0[0], 6), round(py[1]-p0[1], 6)], "zero_px": [round(p0[0], 3), round(height_px-p0[1], 3)]}
    return fig, {"image_size_px": [width_px, height_px], "plot_area_bbox_px": pixel_bbox(ax, height_px), "marks": marks, "labels": labels, "legend_bbox_px": pixel_bbox(legend, height_px), "axes": {"xlim": [float(x) for x in ax.get_xlim()], "ylim": [float(x) for x in ax.get_ylim()], "yticks": [float(x) for x in ax.get_yticks()], "coordinate_transform": transform}}


def draw_pie(kind: str, base: dict, e: dict, t: dict, v: dict, cfg: dict, diagnostic=None):
    r = cfg["renderer"]
    opts = cfg["structures"][kind]
    fig, ax = plt.subplots(figsize=tuple(r["figsize_inches"]), dpi=r["dpi"])
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_aspect("equal")
    members = list(e)
    vals = [v[m] for m in members]
    wedges, _ = ax.pie(vals, startangle=opts["start_angle"], colors=COLORS[:len(members)], radius=1.0, wedgeprops={"edgecolor": "white", "linewidth": 1.4, **({"width": 1 - opts["hole_radius"]} if kind == "donut" else {})})
    fig.canvas.draw()
    labels_visible = diagnostic != "no_label"
    layout = base["label_layout"]
    label_artists, marks, sectors = {}, {}, {}
    for m, w in zip(members, wedges):
        theta1, theta2 = float(w.theta1), float(w.theta2)
        mid = (theta1 + theta2) / 2.0
        rad = math.radians(mid)
        inner = opts.get("hole_radius", 0.0)
        center_r = (1.0 + inner) / 2.0
        wedge_path = w.get_path().transformed(w.get_transform())
        b = wedge_path.get_extents()
        marks[m] = {"bbox_px": pixel_bbox_from_bbox(b, fig.canvas.get_width_height()[1]), "geometry_reliability": "renderer_wedge_path"}
        sectors[m] = {"share_percent": v[m], "theta_start_deg": round(theta1, 4), "theta_end_deg": round(theta2, 4), "theta_center_deg": round(mid, 4), "center_xy_data": [round(center_r*math.cos(rad), 6), round(center_r*math.sin(rad), 6)], "inner_radius": inner, "outer_radius": 1.0}
    # Keep member-name binding in a stable legend; only numeric data labels are removed in no_label.
    leader_lines = {}
    if labels_visible:
        outside = []
        for m, w in zip(members, wedges):
            mid = math.radians((float(w.theta1) + float(w.theta2)) / 2)
            inner = opts.get("hole_radius", 0.0)
            if layout == "inside":
                rr = (1.0 + inner) * 0.53
                artist = ax.text(rr*math.cos(mid), rr*math.sin(mid), f"{format_share(t[m])}%", ha="center", va="center", fontsize=r["label_font_size"], color="#111111")
                label_artists[m] = artist
            else:
                outside.append((m, mid))
        if layout == "outside" and base.get("fixed_angle_label_slots"):
            # A1 v2.1 uses geometry-derived fixed slots. Label text length never
            # participates in line placement, so paired states share identical
            # leader paths even when their printed values have different widths.
            for side in (-1, 1):
                group = [(m, a) for m, a in outside if (math.cos(a) >= 0) == (side > 0)]
                group.sort(key=lambda z: math.sin(z[1]))
                ys = np.linspace(-1.18, 1.18, len(group)) if group else []
                for (m, angle), ytxt in zip(group, ys):
                    anchor = (0.96*math.cos(angle), 0.96*math.sin(angle))
                    tx = side * opts["outside_label_radius"]
                    line_end_x = side * (opts["outside_label_radius"] - 0.055)
                    bend_y = float(ytxt)
                    line_artist, = ax.plot([anchor[0], line_end_x], [anchor[1], bend_y],
                                           color="#666666", linewidth=0.7, zorder=2)
                    leader_lines[m] = {"artist": line_artist,
                                       "points_data": [[float(anchor[0]), float(anchor[1])],
                                                       [float(line_end_x), bend_y]],
                                       "member_id": m}
                    artist = ax.text(tx, bend_y, f"{format_share(t[m])}%",
                                     ha="left" if side > 0 else "right", va="center",
                                     fontsize=r["label_font_size"], color="#222222", zorder=3)
                    label_artists[m] = artist
        elif layout == "outside":
            for side in (-1, 1):
                group = [(m, a) for m, a in outside if (math.cos(a) >= 0) == (side > 0)]
                group.sort(key=lambda z: math.sin(z[1]))
                ys = np.linspace(-1.18, 1.18, len(group)) if group else []
                for (m, angle), ytxt in zip(group, ys):
                    anchor = (0.96*math.cos(angle), 0.96*math.sin(angle))
                    tx = side * opts["outside_label_radius"]
                    artist = ax.annotate(f"{format_share(t[m])}%", xy=anchor, xytext=(tx, float(ytxt)), ha="left" if side > 0 else "right", va="center", fontsize=r["label_font_size"], arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 0.7, "shrinkA": 2, "shrinkB": 2})
                    label_artists[m] = artist
    legend = ax.legend(wedges, members, title="Member", loc="center left", bbox_to_anchor=(1.26, 0.5), frameon=False)
    ax.set_title(f"{cfg['dataset_version']} | {base['chart_type_label']}")
    fig.subplots_adjust(**FIXED_SUBPLOT)
    fig.canvas.draw()
    width_px, height_px = fig.canvas.get_width_height()
    labels = {}
    for member, artist in label_artists.items():
        # For outside annotations, xy is the leader-line anchor on the sector;
        # for inside labels, the artist position is the text anchor itself.
        leader = leader_lines.get(member)
        anchor_data = (leader["points_data"][0] if leader else
                       (artist.xy if hasattr(artist, "xy") else artist.get_position()))
        anchor_px = ax.transData.transform(anchor_data)
        renderer = fig.canvas.get_renderer()
        if leader:
            text_anchor = ax.transData.transform(artist.get_position())
        else:
            text_anchor = artist._get_position_xy(renderer) if layout == "outside" else anchor_px
        text_w, text_h, text_descent = renderer.get_text_width_height_descent(artist.get_text(), artist.get_fontproperties(), ismath=False)
        ha = artist.get_ha(); va = artist.get_va()
        text_x0 = text_anchor[0] - (text_w if ha == "right" else text_w/2 if ha == "center" else 0)
        text_y0 = text_anchor[1] - (text_h/2 if va == "center" else text_h if va == "top" else 0)
        text_bbox = [round(float(text_x0),2), round(float(height_px-(text_y0+text_h)),2), round(float(text_x0+text_w),2), round(float(height_px-text_y0),2)]
        labels[member] = {"bbox_px": pixel_bbox(artist, height_px), "text_bbox_px": text_bbox, "text": artist.get_text(), "leader_line": layout == "outside", "anchor_px": [round(float(anchor_px[0]), 2), round(float(height_px-anchor_px[1]), 2)], "text_anchor_px": [round(float(text_anchor[0]),2),round(float(height_px-text_anchor[1]),2)], "anchor_data": [float(anchor_data[0]), float(anchor_data[1])], "leader_line_points_data": leader["points_data"] if leader else None}
    leader_geometry = {}
    for member, item in leader_lines.items():
        verts = item["artist"].get_path().vertices
        leader_geometry[member] = {"points_data": item["points_data"],
                                   "points_px": [[round(float(x), 4), round(float(height_px-y), 4)]
                                                 for x, y in ax.transData.transform(verts)]}
    return fig, {"image_size_px": [width_px, height_px], "plot_area_bbox_px": pixel_bbox(ax, height_px), "marks": marks, "labels": labels, "leader_lines": leader_geometry, "legend_bbox_px": pixel_bbox(legend, height_px), "sectors": sectors, "axes": {"coordinate_system": "polar_angle_degrees_counterclockwise_from_positive_x_in_rendered_patch", "start_angle": opts["start_angle"], "xlim": [float(x) for x in ax.get_xlim()], "ylim": [float(x) for x in ax.get_ylim()]}}

def format_share(value):
    """Render angle labels at the frozen two-decimal display precision."""
    if value is None: return ""
    return f"{float(value):.2f}"


def pixel_bbox_from_bbox(bbox, height):
    return [round(float(bbox.x0), 2), round(float(height-bbox.y1), 2), round(float(bbox.x1), 2), round(float(height-bbox.y0), 2)]


def create_base(kind: str, index: int, cfg: dict):
    struct = cfg["structures"][kind]
    density = "low" if index in (0, 2) else "moderate"
    n = struct["members_by_density"][density]
    seed = cfg["seed"] + KINDS.index(kind)*100 + index
    rng = np.random.default_rng(seed)
    members = [chr(ord("A")+i) for i in range(n)]
    base_id = f"DEV-{kind.upper()}-{index+1:02d}"
    if kind in ("pie", "donut"):
        window = cfg["angle_exchange_difference_pp"]["instances_0_1" if index < 2 else "instances_2_3"]
        target = members[index % n]
        shares = pair = None
        for _ in range(50000):
            candidate_shares = pie_shares(rng, n, struct["min_share_percent"])
            choices = [m for m in members if m != target and candidate_shares[target] >= 12 and candidate_shares[m] >= 12 and window[0] <= abs(candidate_shares[target]-candidate_shares[m]) <= window[1]]
            if choices:
                # Stable deterministic tie-break: closest to the center of the required difference band.
                center = sum(window)/2
                comp = min(choices, key=lambda m: (abs(abs(candidate_shares[target]-candidate_shares[m])-center), members.index(m)))
                shares, pair = candidate_shares, [target, comp]
                break
        if shares is None:
            raise RuntimeError(f"No angle composition found for {base_id} and difference window {window}")
        diff = abs(shares[pair[0]]-shares[pair[1]])
        base = {"base_id":base_id,"chart_type_label":kind.title(),"members":members,"shares":shares,"target_pair":pair,"target_member":pair[0],"compensation_member":pair[1],"direction":"UP" if index%2==0 else "DOWN","density_level":density,"label_layout":struct["label_layouts"][index%len(struct["label_layouts"])],"seed":seed,"angle_exchange_difference_pp":diff,"angle_exchange_window_pp":window}
    else:
        expected = base_values(rng, n, struct["series"])
        target_member=members[index%n]
        series=list(expected)[(index//2)%len(expected)]
        base={"base_id":base_id,"chart_type_label":kind.replace("_"," ").title(),"members":members,"expected_matrix":expected,"target_member":target_member,"target_series":series,"direction":"UP" if index%2==0 else "DOWN","density_level":density,"seed":seed}
    base["chart_type"]=struct["chart_type"]
    base["encoding_family"]=struct["encoding_family"]
    base["template_id"]=f"{kind}_template_v1_1"
    base["series_ids"]=[f"Series {chr(ord('A')+i)}" for i in range(struct["series"])] if kind not in ("pie","donut") else ["shares"]
    return base


def make_diagnostic_values(kind: str, base: dict, condition: str, cfg: dict):
    if kind in ("pie", "donut"):
        e = dict(base["shares"])
        t, v = dict(e), dict(e)
        m, c = base["target_pair"]
        delta = cfg["diagnostic_label_delta"]["share_percentage_points"]
        if condition == "label_high":
            t[m] += delta; t[c] -= delta
        elif condition == "label_low":
            t[m] -= delta; t[c] += delta
        elif condition == "no_label":
            t = {key: None for key in t}
        return e, t, v
    e = {s: dict(vals) for s, vals in base["expected_matrix"].items()}
    t, v = {s: dict(vals) for s, vals in e.items()}, {s: dict(vals) for s, vals in e.items()}
    m, s = base["target_member"], base["target_series"]
    delta = cfg["diagnostic_label_delta"]["axis_relative"]
    value = e[s][m]
    if condition == "label_high": t[s][m] = int(round(value*(1+delta)))
    elif condition == "label_low": t[s][m] = int(round(value*(1-delta)))
    elif condition == "no_label":
        for series in t:
            for member in t[series]:
                t[series][member] = None
    return e, t, v


def serialize_values(kind, e, t, v):
    if kind in ("pie", "donut"):
        return [{"member_id": m, "member_name": m, "series_id": "shares", "series_name": "Shares", "E": e[m], "T": t[m], "V": v[m], "unit": "percent"} for m in e]
    return [{"member_id": m, "member_name": m, "series_id": s, "series_name": s, "E": e[s][m], "T": t[s][m], "V": v[s][m], "unit": "value"} for s in e for m in e[s]]


def build_one(project: Path, cfg: dict, kind: str, base: dict, variant: str, diagnostic: str | None = None, reuse_image: bool = False):
    opaque = hashlib.sha256(f"{cfg['dataset_version']}|{base['base_id']}|{variant}|{diagnostic or ''}".encode()).hexdigest()[:8]
    image_id = f"IMG-{base['base_id']}-{opaque}"
    image_rel = Path("data/dev/images") / kind / base["base_id"] / f"{image_id}.png"
    vector_rel = Path("data/dev/vectors") / kind / base["base_id"] / f"{image_id}.svg"
    gt_rel = Path("data/dev/ground_truth") / kind / base["base_id"] / f"{image_id}.json"
    if diagnostic == "core_s0_reuse":
        source_id = f"{base['base_id']}__S0"
        source = next((x for x in []), None)
        return None
    if diagnostic:
        e, t, v = make_diagnostic_values(kind, base, diagnostic, cfg)
        state = "DIAGNOSTIC"
    else:
        target = (base.get("target_member"), base.get("target_series")) if kind not in ("pie", "donut") else (base["target_member"], "shares")
        e, t, v = state_values(kind, base, variant, target, cfg)
        state = variant
    if kind in ("pie", "donut"):
        fig, geometry = draw_pie(kind, base, e, t, v, cfg, diagnostic)
    else:
        fig, geometry = draw_axis_chart(kind, base, state, e, t, v, cfg, diagnostic)
    out_png, out_svg = project / image_rel, project / vector_rel
    out_png.parent.mkdir(parents=True, exist_ok=True); out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=cfg["renderer"]["dpi"], facecolor="white", metadata={"Title": image_id, "Description": "E-T-V development chart; state not encoded in visible content"})
    # A stable SVG salt and absent timestamp make vector output reproducible too.
    with matplotlib.rc_context({"svg.hashsalt": image_id}):
        fig.savefig(out_svg, format="svg", facecolor="white", metadata={"Title": image_id, "Description": "E-T-V development chart; state not encoded in visible content", "Date": None})
    plt.close(fig)
    records = serialize_values(kind, e, t, v)
    events = error_events(kind, e, t, v, base)
    gt = {"synthetic": True, "dataset_version": cfg["dataset_version"], "split": "dev", "base_id": base["base_id"], "image_id": image_id, "state_internal": state, "diagnostic_condition": diagnostic, "chart_type": base["chart_type"], "encoding_family": base["encoding_family"], "target": {"member_id": base.get("target_member"), "series_id": base.get("target_series", "shares")}, "affected_members": base.get("target_pair") if kind in ("pie", "donut") else [base.get("target_member")], "compensation_member": base.get("compensation_member"), "direction": base.get("direction"), "error_candidate_relative": cfg["error"]["relative_magnitude_candidate"] if kind not in ("pie", "donut") else None, "read_tolerance_candidate": cfg["error"]["share_read_tolerance_pp"] if kind in ("pie", "donut") else (cfg["axes"]["y_max"]-cfg["axes"]["y_min"])*cfg["error"]["axis_read_tolerance_ratio"], "audit_tolerance_candidate": cfg["error"]["share_audit_tolerance_pp"] if kind in ("pie", "donut") else (cfg["axes"]["y_max"]-cfg["axes"]["y_min"])*cfg["error"]["axis_audit_tolerance_ratio"], "values": records, "error_events": events, "geometry": geometry, "expected_matrix": e, "text_matrix": t, "visual_matrix": v, "base_parameters": base}
    if kind not in ("pie", "donut"):
        em, es = base["target_member"], base["target_series"]
        e0 = e[es][em]
        span = cfg["axes"]["y_max"]-cfg["axes"]["y_min"]
        gt["injected_error"] = {"member_id": em, "series_id": es, "T_absolute_difference": None if t[es][em] is None else abs(t[es][em]-e0), "V_absolute_difference": abs(v[es][em]-e0), "axis_span": span, "T_axis_span_fraction": None if t[es][em] is None else round(abs(t[es][em]-e0)/span,6), "V_axis_span_fraction": round(abs(v[es][em]-e0)/span,6), "read_tolerance":span*cfg["error"]["axis_read_tolerance_ratio"],"audit_tolerance":span*cfg["error"]["axis_audit_tolerance_ratio"]}
    else:
        members=list(e);start=cfg["structures"][kind]["start_angle"];expected_centers={};elapsed=0.0
        for member in members:
            expected_centers[member]=(start+(elapsed+e[member]/2)*3.6)%360;elapsed+=e[member]
        sector_delta={m:round((v[m]-e[m])*3.6,4) for m in base["target_pair"]}
        center_delta={m:round(((geometry["sectors"][m]["theta_center_deg"]-expected_centers[m]+180)%360)-180,4) for m in base["target_pair"]}
        gt["injected_error"] = {"affected_members": base["target_pair"], "T_absolute_differences_pp": {m: abs(t[m]-e[m]) for m in e if t[m] is not None}, "V_absolute_differences_pp": {m: abs(v[m]-e[m]) for m in e}, "angle_exchange_difference_pp":base.get("angle_exchange_difference_pp"),"sector_angle_size_change_deg_by_member":sector_delta,"center_angle_direction_change_deg_by_member":center_delta,"unit": "percentage_points","read_tolerance":cfg["error"]["share_read_tolerance_pp"],"audit_tolerance":cfg["error"]["share_audit_tolerance_pp"]}
    dump_json(project / gt_rel, gt)
    return {"dataset_version": cfg["dataset_version"], "split": "dev", "chart_type": base["chart_type"], "encoding_family": base["encoding_family"], "template_id": base["template_id"], "base_id": base["base_id"], "image_id": image_id, "variant": variant, "state": state, "diagnostic_condition": diagnostic, "random_seed": base["seed"], "image_path": image_rel.as_posix(), "vector_path": vector_rel.as_posix(), "ground_truth_path": gt_rel.as_posix(), "image_sha256": sha256(out_png), "vector_sha256": sha256(out_svg), "diagnostic_logic_ids": [], "reuse_of_core_image": False}


def build_dataset(project: Path, config_path: Path, overwrite_generated: bool = False):
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    manifest_path = project / "data/dev/manifest.jsonl"
    if manifest_path.exists() and not overwrite_generated:
        raise FileExistsError(f"{manifest_path} exists; review it or pass --overwrite-generated")
    if overwrite_generated and manifest_path.exists():
        # Remove only asset files explicitly referenced by the prior generated manifest.
        prior = [json.loads(x) for x in manifest_path.read_text(encoding="utf-8").splitlines() if x.strip()]
        allowed = {"image_path": project/"data/dev/images", "vector_path": project/"data/dev/vectors", "ground_truth_path": project/"data/dev/ground_truth"}
        for row in prior:
            for field, prefix in allowed.items():
                rel = row.get(field)
                if not rel:
                    continue
                path = (project/rel).resolve()
                if path != prefix.resolve() and prefix.resolve() not in path.parents:
                    raise ValueError(f"Refusing to overwrite path outside generated asset tree: {rel}")
                if path.is_file():
                    path.unlink()
    manifest = []
    bases = {}
    for kind in KINDS:
        for i in range(cfg["instances_per_structure"]):
            base = create_base(kind, i, cfg)
            bases[(kind, i)] = base
            for state in STATES:
                row = build_one(project, cfg, kind, base, state)
                manifest.append(row)
    core_rows = list(manifest)
    # Diagnostics are four logical conditions for one preselected base of each structure.
    # The consistent condition reuses that base's S0 image; three additional images share identical V geometry.
    diagnostic_logic = []
    for kind in KINDS:
        base = bases[(kind, cfg["diagnostic_base_index"])]
        s0 = next(r for r in core_rows if r["base_id"] == base["base_id"] and r["state"] == "S0")
        diagnostic_logic.append({"logic_id": f"{base['base_id']}__D_consistent", "base_id": base["base_id"], "condition": "consistent", "image_id": s0["image_id"], "image_path": s0["image_path"], "reuse_of_core_image": True, "ground_truth_path": s0["ground_truth_path"]})
        for condition in ("label_high", "label_low", "no_label"):
            row = build_one(project, cfg, kind, base, f"D_{condition}", diagnostic=condition)
            row["diagnostic_logic_ids"].append(f"{base['base_id']}__D_{condition}")
            manifest.append(row)
            diagnostic_logic.append({"logic_id": f"{base['base_id']}__D_{condition}", "base_id": base["base_id"], "condition": condition, "image_id": row["image_id"], "image_path": row["image_path"], "reuse_of_core_image": False, "ground_truth_path": row["ground_truth_path"]})
    for row in core_rows:
        if row["state"] == "S0" and any(x["image_id"] == row["image_id"] for x in diagnostic_logic):
            row["diagnostic_logic_ids"].append(f"{row['base_id']}__D_consistent")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text("".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in manifest), encoding="utf-8")
    (project / "data/dev/diagnostic_logic.json").write_text(json.dumps(diagnostic_logic, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return {"core_images": len(core_rows), "diagnostic_logic_conditions": len(diagnostic_logic), "unique_diagnostic_images": len({x["image_id"] for x in diagnostic_logic}), "total_unique_images": len({x["image_id"] for x in manifest}), "manifest_rows": len(manifest)}


def build_full_state_consistency_audit(output_root: Path, config_path: Path):
    """Build an isolated 12-subtype, four-state integration audit.

    This is an explicit profile of the official generator module. The default
    v1.1.1 build_dataset path above is intentionally unchanged.
    """
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from generation import chart_pilot
    from generation.angle_magnitude_pilot_v2 import values_for_state as angle_values_for_state

    output_root = output_root.resolve()
    config_path = config_path.resolve()
    generated_dirs = [output_root / "images", output_root / "ground_truth", output_root / "manifests", output_root / "reports", output_root / "tests"]
    if any(path.exists() and any(path.iterdir()) for path in generated_dirs):
        raise FileExistsError(f"Audit output already contains generated artifacts: {output_root}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    pilot = config["cartesian_pilot_config"]
    angle = config["angle_v2_config"]
    config_sha = sha256(config_path)
    renderer_paths = [Path(__file__), Path(chart_pilot.__file__), Path(__import__("src.angle_magnitude_pilot_v2", fromlist=["__file__"]).__file__)]
    renderer_sha = hashlib.sha256(b"".join(p.read_bytes() for p in renderer_paths)).hexdigest()
    cfg = chart_pilot.build_renderer_config(pilot)
    cfg["dataset_version"] = config["audit_dataset_version"]
    cfg["structures"]["pie"].update({"start_angle": angle["angle"]["start_angle_deg"], "outside_label_radius": 1.28})
    cfg["structures"]["donut"].update({"start_angle": angle["angle"]["start_angle_deg"], "outside_label_radius": 1.28, "hole_radius": 0.48})
    out_images = output_root / "images" / "raw"
    out_gt = output_root / "ground_truth"
    manifest = []
    variants = ("S0", "S1", "S2", "S3")
    subtype_specs = [("cartesian", x) for x in pilot["chart_subtypes"] if x["encoding_family"] != "angle"] + [("angle", x) for x in angle["chart_subtypes"]]

    for family, subtype in subtype_specs:
        chart_type = subtype["type_id"]
        base_id = f"AUDIT-{chart_type}-BASE-01"
        for state in variants:
            if family == "angle":
                e, t, v, magnitude, direction_sign = angle_values_for_state(subtype, state, "Medium", "Positive", angle)
                direction = "Positive"
                target_member, target_series = subtype["target_member"], "shares"
                affected = [target_member, subtype["compensation_member"]]
                renderer_subtype = subtype
                fig, geometry = chart_pilot.draw_angle_shared(renderer_subtype, e, t, v, cfg)
                events = []
                for member in e:
                    if t[member] is not None and t[member] != e[member]:
                        events.append({"member_id": member, "series_id": "shares", "error_type": "INCORRECT_LABEL"})
                    if v[member] != e[member]:
                        events.append({"member_id": member, "series_id": "shares", "error_type": "INCORRECT_ENCODING"})
                unit = "percent"
                level = "Medium"
                perturbation = {"magnitude_parameter": magnitude, "direction": direction, "unit": "relative_to_primary_E"}
            else:
                level = None if state == "S0" else "Medium"
                e, t, v, magnitude, realized, affected, target_member = chart_pilot.values_for_state(subtype, state, level, "Positive", pilot)
                direction = "Positive" if state != "S0" else None
                target_series = subtype["target_series"]
                renderer = subtype["renderer"]
                if renderer in ("horizontal_bar", "horizontal_dot", "horizontal_stacked_bar"):
                    fig, geometry = chart_pilot.draw_horizontal(subtype, e, t, v, cfg)
                elif renderer == "vertical_stacked_bar":
                    fig, geometry = chart_pilot.draw_stacked_vertical(subtype, e, t, v, cfg)
                else:
                    fig, geometry = chart_pilot.draw_vertical_shared(subtype, e, t, v, cfg)
                events = chart_pilot.matrix_events(e, t, v)
                unit = "value"
                perturbation = {"magnitude_parameter": magnitude, "direction": direction, "unit": "axis_span_fraction", "realized_delta": realized}

            variant_id = state
            identity = f"{config['audit_dataset_version']}|{config_sha}|{renderer_sha}|{base_id}|{state}|{config['seed']}"
            image_id = f"IMG-{base_id}-{state}-{hashlib.sha256(identity.encode()).hexdigest()[:12]}"
            rel_img = Path("images/raw") / chart_type / f"{image_id}.png"
            rel_svg = Path("images/raw") / chart_type / f"{image_id}.svg"
            png, svg = output_root / rel_img, output_root / rel_svg
            png.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(png, dpi=cfg["renderer"]["dpi"], facecolor="white", metadata={"Title": image_id, "Description": "Four-state consistency audit image; state is not encoded in the image"})
            with matplotlib.rc_context({"svg.hashsalt": image_id}):
                fig.savefig(svg, format="svg", facecolor="white", metadata={"Title": image_id, "Description": "Four-state consistency audit image", "Date": None})
            plt.close(fig)

            records = ([{"member_id": m, "member_name": m, "series_id": "shares", "series_name": "Shares", "E": e[m], "T": t[m], "V": v[m], "unit": unit} for m in e]
                       if family == "angle" else
                       [{"member_id": m, "member_name": m, "series_id": s, "series_name": s, "E": e[s][m], "T": t[s][m], "V": v[s][m], "unit": unit} for s in e for m in e[s]])
            target_rec = next(x for x in records if x["member_id"] == target_member and x["series_id"] == target_series)
            stack_segments = None
            if subtype["renderer"] in ("vertical_stacked_bar", "horizontal_stacked_bar"):
                stack_segments = []
                for member in subtype["members"]:
                    start = 0
                    for idx, series_id in enumerate(subtype["series"]):
                        value = v[series_id][member]
                        stack_segments.append({"member_id": member, "segment_id": series_id, "segment_value": value, "segment_start": start, "segment_end": start + value, "stack_level": idx + 1, "total_stack_value": sum(v[s][member] for s in subtype["series"]), "is_encoding_error_target": member == target_member and series_id == target_series})
                        start += value
            gt = {
                "synthetic": True, "audit_version": config["audit_version"], "dataset_version": config["audit_dataset_version"],
                "config_sha256": config_sha, "renderer_sha256": renderer_sha, "image_id": image_id, "base_id": base_id,
                "variant_id": variant_id, "state": state, "state_internal": state, "chart_type": chart_type,
                "chart_name": subtype["name"], "encoding_family": subtype["encoding_family"], "target": {"member_id": target_member, "series_id": target_series},
                "target_member": target_member, "target_series": target_series, "affected_members": affected,
                "compensation_member": subtype.get("compensation_member"), "expected_matrix": e, "text_matrix": t, "visual_matrix": v,
                "values": records, "E_target": target_rec["E"], "T_target": target_rec["T"], "V_target": target_rec["V"],
                "perturbation": perturbation, "error_events": events, "geometry": geometry,
                "plot_bbox": geometry.get("plot_area_bbox_px"), "mark_bbox": {k: item.get("bbox_px") for k, item in geometry.get("marks", {}).items()},
                "label_bbox": {k: item.get("bbox_px") for k, item in geometry.get("labels", {}).items()},
                "stack_segments": stack_segments,
                "paired_reference_id": None,
                "image_path": rel_img.as_posix(), "vector_path": rel_svg.as_posix(),
            }
            gt["paired_reference_id"] = None if state == "S0" else next(r["image_id"] for r in manifest if r["chart_type"] == chart_type and r["state"] == "S0")
            gt_rel = Path("ground_truth") / chart_type / f"{image_id}.json"
            dump_json(output_root / gt_rel, gt)
            manifest.append({"audit_version": config["audit_version"], "dataset_version": config["audit_dataset_version"], "chart_type": chart_type,
                             "chart_name": subtype["name"], "encoding_family": subtype["encoding_family"], "base_id": base_id,
                             "state": state, "variant_id": variant_id, "image_id": image_id, "paired_reference_id": gt["paired_reference_id"],
                             "image_path": rel_img.as_posix(), "vector_path": rel_svg.as_posix(), "ground_truth_path": gt_rel.as_posix(),
                             "image_sha256": sha256(png), "vector_sha256": sha256(svg), "config_sha256": config_sha, "renderer_sha256": renderer_sha,
                             "target_member": target_member, "target_series": target_series, "E_target": target_rec["E"], "T_target": target_rec["T"], "V_target": target_rec["V"],
                             "error_events": events})

    manifest_dir = output_root / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    (manifest_dir / "image_manifest.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n" for x in manifest), encoding="utf-8")
    with (manifest_dir / "image_manifest.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest[0])); writer.writeheader(); writer.writerows(manifest)
    dump_json(manifest_dir / "build_summary.json", {"status": "generated_for_consistency_audit_only", "images": len(manifest), "subtypes": len(subtype_specs), "states": list(variants), "config_sha256": config_sha, "renderer_sha256": renderer_sha})
    return manifest


