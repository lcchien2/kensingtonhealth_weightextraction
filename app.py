"""
Kensington Health – Criteria Weight Extraction Dashboard
AHP (sections 1–3) + BWM (section 4) with consistency metrics
"""

import numpy as np
import pandas as pd
from scipy.optimize import linprog
import dash
from dash import dcc, html, dash_table, Input, Output
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Colour palette ────────────────────────────────────────────────────────────
C = dict(
    dark_teal   = "#1D3D4F",
    mid_teal    = "#2A6B7C",
    ken_green   = "#2DB89A",
    deep_green  = "#1A9E85",
    white       = "#FFFFFF",
    light_mint  = "#F0F7F7",
    pale_teal   = "#E8F4F4",
    teal_mist   = "#D0E8E8",
    amber       = "#E8965A",
    charcoal    = "#444444",
    dark_gray   = "#333333",
)

RESP_COLORS = [C["ken_green"], C["amber"], C["mid_teal"]]
AGG_COLOR   = C["dark_teal"]

# ── AHP random index ──────────────────────────────────────────────────────────
AHP_RI = {1: 0, 2: 0, 3: 0.58, 4: 0.90, 5: 1.12,
          6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}

# ── BWM consistency index table (Rezaei 2015) ────────────────────────────────
BWM_CI_TABLE = {1: 0.00, 2: 0.44, 3: 1.00, 4: 1.63, 5: 2.30,
                6: 3.00, 7: 3.73, 8: 4.47, 9: 5.23}

# ── Criterion labels ──────────────────────────────────────────────────────────
MAIN_LABELS  = ["Surgical &\nCare Quality", "Efficiency", "Physician\nProfiles"]
SUB1_LABELS  = ["Surgical\nComplication\nRate", "Preventable\nAdverse Event\nRate",
                "Teaching\nContribution", "People\nExperience"]
SUB2_LABELS  = ["Adherence to\nMin. Bookings", "OR Block\nUtilization", "On-time\nStart"]
SUB3_LABELS  = ["DOVS\nLeadership", "Research/\nCPA", "Subspecialty\nCoverage",
                "Hospital\nAllocation", "On-Call\nCoverage", "Geographically\nFull-Time",
                "Exclusive OR\nTime at KEI", "Scheduling\nFlexibility"]

SUB3_NAMES = ["DOVS Leadership", "Research/CPA", "Subspecialty Coverage",
              "Hospital Allocation", "On-Call Coverage", "Geographically Full-Time",
              "Exclusive OR Time at KEI", "Scheduling Flexibility"]

# ── AHP helpers ───────────────────────────────────────────────────────────────

def build_ahp_matrix(values, n):
    """Build n×n AHP comparison matrix from upper-triangle values list.
    Positive v → row criterion preferred by factor v.
    """
    A = np.ones((n, n))
    idx = 0
    for i in range(n):
        for j in range(i + 1, n):
            v = float(values[idx])
            if v >= 1:
                A[i, j] = v
                A[j, i] = 1.0 / v
            else:  # reciprocal already encoded
                A[i, j] = v
                A[j, i] = 1.0 / v
            idx += 1
    return A


def ahp_compute(A):
    """Return (weights, CR, CI, lambda_max) for AHP matrix A."""
    n = A.shape[0]
    geo = np.prod(A, axis=1) ** (1.0 / n)
    w   = geo / geo.sum()
    lmax = np.mean((A @ w) / w)
    CI   = (lmax - n) / (n - 1) if n > 1 else 0.0
    ri   = AHP_RI.get(n, 1.49)
    CR   = CI / ri if ri > 0 else 0.0
    return w, CR, CI, lmax


def aggregate_ahp_matrices(matrices):
    """Geometric-mean aggregation of multiple AHP matrices."""
    agg = np.ones_like(matrices[0], dtype=float)
    for M in matrices:
        agg *= M
    return agg ** (1.0 / len(matrices))


# ── BWM helpers ───────────────────────────────────────────────────────────────

def solve_bwm(aBO, aOW, best_idx, worst_idx):
    """Linear-program formulation of BWM.

    Variables: w[0..n-1], ξ  (index -1)
    Minimise ξ s.t.:
      |w[B]/w[j] - aBO[j]| ≤ ξ  ∀ j ≠ B
      |w[j]/w[W] - aOW[j]| ≤ ξ  ∀ j ≠ W
      Σw = 1,  w ≥ 0,  ξ ≥ 0
    """
    n   = len(aBO)
    c   = np.zeros(n + 1); c[-1] = 1.0
    A_ub, b_ub = [], []

    for j in range(n):
        if j == best_idx:
            continue
        r = np.zeros(n + 1)
        r[best_idx] = 1; r[j] = -aBO[j]; r[-1] = -1
        A_ub.append(r); b_ub.append(0)
        r = np.zeros(n + 1)
        r[j] = aBO[j]; r[best_idx] = -1; r[-1] = -1
        A_ub.append(r); b_ub.append(0)

    for j in range(n):
        if j == worst_idx:
            continue
        r = np.zeros(n + 1)
        r[j] = 1; r[worst_idx] = -aOW[j]; r[-1] = -1
        A_ub.append(r); b_ub.append(0)
        r = np.zeros(n + 1)
        r[worst_idx] = aOW[j]; r[j] = -1; r[-1] = -1
        A_ub.append(r); b_ub.append(0)

    A_eq       = np.zeros((1, n + 1)); A_eq[0, :n] = 1
    bounds     = [(1e-8, None)] * n + [(0, None)]
    result     = linprog(c, A_ub=A_ub, b_ub=b_ub,
                         A_eq=A_eq, b_eq=[1.0],
                         bounds=bounds, method="highs")
    if result.success:
        return result.x[:n], result.x[-1]
    return np.ones(n) / n, np.nan


def bwm_cr(xi_star, aBW):
    ci = BWM_CI_TABLE.get(int(round(float(aBW))), 5.23)
    return float(xi_star) / ci if ci > 0 else 0.0


# ── Survey data processing ────────────────────────────────────────────────────

def load_and_process():
    df = pd.read_excel("data/survey.xlsx")
    n_resp = len(df)

    results = []
    for _, row in df.iterrows():
        v = row.values  # index 0 = Timestamp

        # ── Section 1: Main criteria (3 pairs, cols 1-3) ──────────────────
        main_vals   = [v[1], v[2], v[3]]
        main_mat    = build_ahp_matrix(main_vals, 3)
        main_w, main_cr, main_ci, main_lmax = ahp_compute(main_mat)

        # ── Section 2: Sub-criteria 1 – Surgical & Care Quality (6 pairs) ─
        s1_vals = [v[4], v[5], v[6], v[7], v[8], v[9]]
        s1_mat  = build_ahp_matrix(s1_vals, 4)
        s1_w, s1_cr, s1_ci, s1_lmax = ahp_compute(s1_mat)

        # ── Section 3: Sub-criteria 2 – Efficiency (3 pairs) ──────────────
        s2_vals = [v[10], v[11], v[12]]
        s2_mat  = build_ahp_matrix(s2_vals, 3)
        s2_w, s2_cr, s2_ci, s2_lmax = ahp_compute(s2_mat)

        # ── Section 4: BWM – Physician Profiles ───────────────────────────
        best_name  = str(v[13]).strip()
        worst_name = str(v[70]).strip()

        # Normalise name variants (non-breaking hyphens in some columns)
        def normalise(s):
            return s.replace("‑", "-").strip()

        best_name  = normalise(best_name)
        worst_name = normalise(worst_name)

        best_idx   = SUB3_NAMES.index(best_name)
        worst_idx  = SUB3_NAMES.index(worst_name)

        # Best-to-others: for best criterion k, cols start at 14 + k*7
        aBO = np.ones(8)
        others_b = [j for j in range(8) if j != best_idx]
        for off, j in enumerate(others_b):
            aBO[j] = float(v[14 + best_idx * 7 + off])

        # Others-to-worst: for worst criterion k, cols start at 71 + k*7
        aOW = np.ones(8)
        others_w = [j for j in range(8) if j != worst_idx]
        for off, j in enumerate(others_w):
            aOW[j] = float(v[71 + worst_idx * 7 + off])

        aBW        = aBO[worst_idx]
        s3_w, xi   = solve_bwm(aBO, aOW, best_idx, worst_idx)
        s3_cr      = bwm_cr(xi, aBW)

        results.append(dict(
            main_mat=main_mat, main_w=main_w, main_cr=main_cr,
            s1_mat=s1_mat,   s1_w=s1_w,   s1_cr=s1_cr,
            s2_mat=s2_mat,   s2_w=s2_w,   s2_cr=s2_cr,
            s3_w=s3_w,       s3_cr=s3_cr, s3_xi=xi,
            aBO=aBO, aOW=aOW, best_idx=best_idx, worst_idx=worst_idx, aBW=aBW,
        ))

    # ── Aggregate AHP (geometric mean of matrices) ────────────────────────────
    agg_main_mat = aggregate_ahp_matrices([r["main_mat"] for r in results])
    agg_s1_mat   = aggregate_ahp_matrices([r["s1_mat"]   for r in results])
    agg_s2_mat   = aggregate_ahp_matrices([r["s2_mat"]   for r in results])

    agg_main_w, agg_main_cr, *_ = ahp_compute(agg_main_mat)
    agg_s1_w,   agg_s1_cr,   *_ = ahp_compute(agg_s1_mat)
    agg_s2_w,   agg_s2_cr,   *_ = ahp_compute(agg_s2_mat)

    # ── Aggregate BWM (geometric mean of weight vectors, renormalize) ─────────
    s3_matrix = np.vstack([r["s3_w"] for r in results])  # (n_resp, 8)
    agg_s3_w  = np.prod(s3_matrix, axis=0) ** (1.0 / n_resp)
    agg_s3_w /= agg_s3_w.sum()

    agg = dict(
        main_w=agg_main_w, main_cr=agg_main_cr,
        s1_w=agg_s1_w,     s1_cr=agg_s1_cr,
        s2_w=agg_s2_w,     s2_cr=agg_s2_cr,
        s3_w=agg_s3_w,
    )

    return results, agg, df


def kendall_w(weight_matrix):
    """Kendall's W (coefficient of concordance) for rows = respondents, cols = criteria."""
    m, n   = weight_matrix.shape
    ranks  = np.argsort(np.argsort(-weight_matrix, axis=1), axis=1) + 1
    R      = ranks.sum(axis=0)
    R_bar  = R.mean()
    S      = ((R - R_bar) ** 2).sum()
    W      = 12 * S / (m**2 * (n**3 - n)) if n > 1 else 1.0
    return float(np.clip(W, 0, 1))


# ── Plotly helpers ────────────────────────────────────────────────────────────

def weight_bar_chart(weights_list, labels, resp_names, agg_weights, title):
    """Grouped bar chart: one trace per respondent + aggregate."""
    short = [lbl.replace("\n", " ") for lbl in labels]
    fig = go.Figure()

    for i, (w, name) in enumerate(zip(weights_list, resp_names)):
        fig.add_trace(go.Bar(
            name=name,
            x=short,
            y=np.round(w * 100, 1),
            marker_color=RESP_COLORS[i % len(RESP_COLORS)],
            opacity=0.82,
        ))

    fig.add_trace(go.Bar(
        name="Aggregate",
        x=short,
        y=np.round(agg_weights * 100, 1),
        marker_color=AGG_COLOR,
        marker_line_width=2,
        marker_line_color=C["ken_green"],
    ))

    fig.update_layout(
        title=dict(text=title, font=dict(color=C["dark_teal"], size=14)),
        barmode="group",
        yaxis=dict(title="Weight (%)", range=[0, 100], gridcolor=C["teal_mist"]),
        xaxis=dict(tickfont=dict(size=11, color=C["dark_teal"])),
        paper_bgcolor=C["white"],
        plot_bgcolor=C["light_mint"],
        font=dict(family="Helvetica, Arial, sans-serif", color=C["charcoal"]),
        legend=dict(orientation="h", y=-0.25, x=0),
        margin=dict(t=50, b=80, l=50, r=20),
        height=340,
    )
    return fig


def cr_gauge(cr_value, title, threshold=0.10):
    colour = C["ken_green"] if cr_value <= threshold else C["amber"]
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(cr_value, 4),
        number=dict(suffix="", font=dict(size=26, color=colour)),
        title=dict(text=title, font=dict(size=12, color=C["dark_teal"])),
        gauge=dict(
            axis=dict(range=[0, max(0.3, cr_value * 1.3)],
                      tickcolor=C["mid_teal"],
                      tickfont=dict(size=10)),
            bar=dict(color=colour),
            bgcolor=C["pale_teal"],
            bordercolor=C["teal_mist"],
            steps=[
                dict(range=[0, threshold], color=C["pale_teal"]),
                dict(range=[threshold, max(0.3, cr_value * 1.3)], color="#FDE8D8"),
            ],
            threshold=dict(line=dict(color=C["amber"], width=3),
                           thickness=0.75, value=threshold),
        ),
    ))
    fig.update_layout(
        height=200,
        margin=dict(t=40, b=10, l=20, r=20),
        paper_bgcolor=C["white"],
        font=dict(family="Helvetica, Arial, sans-serif"),
    )
    return fig


def kendall_bar(sections, values):
    colours = [C["ken_green"] if v >= 0.7 else C["amber"] if v >= 0.4 else C["dark_teal"]
               for v in values]
    fig = go.Figure(go.Bar(
        x=sections, y=[round(v, 3) for v in values],
        marker_color=colours,
        text=[f"{v:.3f}" for v in values],
        textposition="outside",
    ))
    fig.add_hline(y=0.7, line_dash="dash", line_color=C["ken_green"],
                  annotation_text="Strong agreement (0.7)", annotation_position="top right",
                  annotation_font_color=C["ken_green"])
    fig.add_hline(y=0.4, line_dash="dot", line_color=C["amber"],
                  annotation_text="Moderate (0.4)", annotation_position="top right",
                  annotation_font_color=C["amber"])
    fig.update_layout(
        title=dict(text="Inter-rater Consistency — Kendall's W", font=dict(color=C["dark_teal"], size=14)),
        yaxis=dict(title="Kendall's W", range=[0, 1.1], gridcolor=C["teal_mist"]),
        paper_bgcolor=C["white"],
        plot_bgcolor=C["light_mint"],
        font=dict(family="Helvetica, Arial, sans-serif", color=C["charcoal"]),
        height=300,
        margin=dict(t=50, b=40, l=50, r=20),
    )
    return fig


def cr_heatmap(resp_names, section_names, cr_matrix, threshold=0.10):
    """Heatmap of per-respondent CRs across sections."""
    z      = np.array(cr_matrix)
    text   = [[f"{v:.3f}" for v in row] for row in z]
    colour = [[C["ken_green"] if v <= threshold else C["amber"] for v in row]
              for row in z]

    fig = go.Figure(go.Heatmap(
        z=z,
        x=section_names,
        y=resp_names,
        colorscale=[[0, C["pale_teal"]], [0.5, C["ken_green"]], [1, C["amber"]]],
        zmin=0, zmax=0.3,
        text=text, texttemplate="%{text}",
        colorbar=dict(title="CR", tickcolor=C["mid_teal"]),
    ))
    fig.update_layout(
        title=dict(text="Intra-rater Consistency Ratios (CR)", font=dict(color=C["dark_teal"], size=14)),
        paper_bgcolor=C["white"],
        plot_bgcolor=C["light_mint"],
        font=dict(family="Helvetica, Arial, sans-serif", color=C["charcoal"]),
        height=220,
        margin=dict(t=50, b=40, l=120, r=20),
    )
    return fig


def radar_chart(agg_main_w, agg_s1_w, agg_s2_w, agg_s3_w):
    """Spider chart of aggregate weights across all leaf criteria."""
    labels = (
        ["SCQ › " + l.replace("\n", " ") for l in SUB1_LABELS]
        + ["Eff › " + l.replace("\n", " ") for l in SUB2_LABELS]
        + ["PP › " + l.replace("\n", " ") for l in SUB3_LABELS]
    )
    global_s1 = agg_main_w[0] * agg_s1_w
    global_s2 = agg_main_w[1] * agg_s2_w
    global_s3 = agg_main_w[2] * agg_s3_w
    vals = np.concatenate([global_s1, global_s2, global_s3]) * 100

    fig = go.Figure(go.Scatterpolar(
        r=np.append(vals, vals[0]),
        theta=labels + [labels[0]],
        fill="toself",
        fillcolor=C["ken_green"],
        opacity=0.35,
        line=dict(color=C["dark_teal"], width=2),
        name="Global weight",
    ))
    fig.update_layout(
        polar=dict(
            bgcolor=C["light_mint"],
            radialaxis=dict(ticksuffix="%", gridcolor=C["teal_mist"],
                            color=C["mid_teal"], tickfont=dict(size=9)),
            angularaxis=dict(tickfont=dict(size=9, color=C["dark_teal"])),
        ),
        paper_bgcolor=C["white"],
        showlegend=False,
        height=420,
        margin=dict(t=20, b=20, l=80, r=80),
    )
    return fig


# ── Load data ─────────────────────────────────────────────────────────────────
results, agg, df = load_and_process()
n_resp      = len(results)
resp_names  = [f"Respondent {i+1}" for i in range(n_resp)]

# Kendall's W per section
kw_main = kendall_w(np.vstack([r["main_w"] for r in results]))
kw_s1   = kendall_w(np.vstack([r["s1_w"]   for r in results]))
kw_s2   = kendall_w(np.vstack([r["s2_w"]   for r in results]))
kw_s3   = kendall_w(np.vstack([r["s3_w"]   for r in results]))

cr_matrix = [
    [r["main_cr"], r["s1_cr"], r["s2_cr"], r["s3_cr"]]
    for r in results
]

# ── Output weight table ───────────────────────────────────────────────────────
def build_output_table():
    rows = []
    for i, (lbl, lw) in enumerate(zip(SUB1_LABELS, agg["s1_w"])):
        gw = agg["main_w"][0] * lw
        rows.append(dict(
            Section="Main → Surgical & Care Quality",
            Criterion=lbl.replace("\n", " "),
            Local_Weight=f"{lw*100:.1f}%",
            Global_Weight=f"{gw*100:.2f}%",
        ))
    for i, (lbl, lw) in enumerate(zip(SUB2_LABELS, agg["s2_w"])):
        gw = agg["main_w"][1] * lw
        rows.append(dict(
            Section="Main → Efficiency",
            Criterion=lbl.replace("\n", " "),
            Local_Weight=f"{lw*100:.1f}%",
            Global_Weight=f"{gw*100:.2f}%",
        ))
    for i, (lbl, lw) in enumerate(zip(SUB3_LABELS, agg["s3_w"])):
        gw = agg["main_w"][2] * lw
        rows.append(dict(
            Section="Main → Physician Profiles",
            Criterion=lbl.replace("\n", " "),
            Local_Weight=f"{lw*100:.1f}%",
            Global_Weight=f"{gw*100:.2f}%",
        ))
    for j, (lbl, w) in enumerate(zip(MAIN_LABELS, agg["main_w"])):
        rows.append(dict(
            Section="Main Criteria",
            Criterion=lbl.replace("\n", " "),
            Local_Weight=f"{w*100:.1f}%",
            Global_Weight="—",
        ))
    return rows


output_rows = build_output_table()

# ── Dash app ──────────────────────────────────────────────────────────────────
app = dash.Dash(__name__, title="Kensington Health – Weight Dashboard")

# ── layout helpers ────────────────────────────────────────────────────────────
def card(children, style=None):
    base = dict(
        background=C["white"],
        border=f"1px solid {C['teal_mist']}",
        borderRadius="10px",
        padding="20px",
        marginBottom="20px",
        boxShadow="0 1px 4px rgba(0,0,0,0.06)",
    )
    if style:
        base.update(style)
    return html.Div(children, style=base)


def section_label(text):
    return html.P(text, style=dict(
        fontSize="11px", fontWeight="600", letterSpacing="0.09em",
        textTransform="uppercase", color=C["mid_teal"], marginBottom="14px",
    ))


def cr_badge(cr, threshold=0.10):
    ok      = cr <= threshold
    bg      = C["pale_teal"]   if ok else "#FDE8D8"
    colour  = C["ken_green"]   if ok else C["amber"]
    label   = "✓ Consistent" if ok else "⚠ Review"
    return html.Span(
        [f"CR = {cr:.3f}  ", html.B(label)],
        style=dict(
            background=bg, color=colour, borderRadius="20px",
            padding="4px 14px", fontSize="12px", fontWeight="600",
            border=f"1px solid {colour}",
        ),
    )


def bwm_cr_badge(cr, threshold=0.25):
    ok     = cr <= threshold
    bg     = C["pale_teal"]  if ok else "#FDE8D8"
    colour = C["ken_green"]  if ok else C["amber"]
    label  = "✓ Consistent" if ok else "⚠ Review"
    return html.Span(
        [f"CR = {cr:.3f}  ", html.B(label)],
        style=dict(
            background=bg, color=colour, borderRadius="20px",
            padding="4px 14px", fontSize="12px", fontWeight="600",
            border=f"1px solid {colour}",
        ),
    )


# ── per-section weight charts ─────────────────────────────────────────────────
fig_main = weight_bar_chart(
    [r["main_w"] for r in results], MAIN_LABELS, resp_names,
    agg["main_w"], "Main Criteria Weights (AHP)")

fig_s1 = weight_bar_chart(
    [r["s1_w"] for r in results], SUB1_LABELS, resp_names,
    agg["s1_w"], "Surgical & Care Quality Sub-criteria Weights (AHP)")

fig_s2 = weight_bar_chart(
    [r["s2_w"] for r in results], SUB2_LABELS, resp_names,
    agg["s2_w"], "Efficiency Sub-criteria Weights (AHP)")

fig_s3 = weight_bar_chart(
    [r["s3_w"] for r in results], SUB3_LABELS, resp_names,
    agg["s3_w"], "Physician Profiles Sub-criteria Weights (BWM)")

fig_kw = kendall_bar(
    ["Main Criteria", "Surgical & Care\nQuality", "Efficiency", "Physician\nProfiles"],
    [kw_main, kw_s1, kw_s2, kw_s3],
)

fig_cr_heat = cr_heatmap(
    resp_names,
    ["Main Criteria", "Surgical & Care Quality", "Efficiency", "Physician Profiles"],
    cr_matrix,
)

fig_radar = radar_chart(agg["main_w"], agg["s1_w"], agg["s2_w"], agg["s3_w"])

# ── layout ────────────────────────────────────────────────────────────────────
app.layout = html.Div(style=dict(
    fontFamily="Helvetica, Arial, sans-serif",
    background=C["light_mint"],
    minHeight="100vh",
    padding="0",
), children=[

    # ── Header ────────────────────────────────────────────────────────────────
    html.Div(style=dict(
        background=C["dark_teal"],
        padding="20px 32px",
        display="flex",
        alignItems="center",
        gap="16px",
        borderBottom=f"3px solid {C['ken_green']}",
    ), children=[
        html.Div("K", style=dict(
            width="48px", height="48px", background=C["dark_teal"],
            border=f"2px solid {C['ken_green']}", borderRadius="8px",
            display="flex", alignItems="center", justifyContent="center",
            fontSize="26px", fontWeight="700", color=C["ken_green"],
            flexShrink="0",
        )),
        html.Div([
            html.H1("Kensington Health", style=dict(
                color=C["white"], fontSize="22px", fontWeight="600", margin="0")),
            html.P("Criteria Weight Extraction Dashboard · AHP & BWM", style=dict(
                color=C["teal_mist"], fontSize="13px", margin="2px 0 0")),
        ]),
        html.Div(style=dict(marginLeft="auto", textAlign="right"), children=[
            html.Span(f"{n_resp} Respondents", style=dict(
                background=C["ken_green"], color=C["dark_teal"],
                borderRadius="20px", padding="4px 14px",
                fontSize="12px", fontWeight="700",
            )),
        ]),
    ]),

    # ── Body ─────────────────────────────────────────────────────────────────
    html.Div(style=dict(padding="28px 32px", maxWidth="1200px", margin="0 auto"),
    children=[

        dcc.Tabs(
            id="tabs",
            value="overview",
            colors=dict(border=C["teal_mist"], primary=C["dark_teal"],
                        background=C["pale_teal"]),
            style=dict(marginBottom="20px"),
            children=[

                # ── Tab: Overview ─────────────────────────────────────────────
                dcc.Tab(label="Overview", value="overview",
                        style=dict(color=C["dark_teal"]),
                        selected_style=dict(color=C["dark_teal"],
                                            borderTop=f"3px solid {C['ken_green']}",
                                            fontWeight="600")),

                # ── Tab: Main Criteria ────────────────────────────────────────
                dcc.Tab(label="Main Criteria", value="main",
                        style=dict(color=C["dark_teal"]),
                        selected_style=dict(color=C["dark_teal"],
                                            borderTop=f"3px solid {C['ken_green']}",
                                            fontWeight="600")),

                # ── Tab: Subcriteria 1 ────────────────────────────────────────
                dcc.Tab(label="Surgical & Care Quality", value="s1",
                        style=dict(color=C["dark_teal"]),
                        selected_style=dict(color=C["dark_teal"],
                                            borderTop=f"3px solid {C['ken_green']}",
                                            fontWeight="600")),

                # ── Tab: Subcriteria 2 ────────────────────────────────────────
                dcc.Tab(label="Efficiency", value="s2",
                        style=dict(color=C["dark_teal"]),
                        selected_style=dict(color=C["dark_teal"],
                                            borderTop=f"3px solid {C['ken_green']}",
                                            fontWeight="600")),

                # ── Tab: Subcriteria 3 ────────────────────────────────────────
                dcc.Tab(label="Physician Profiles (BWM)", value="s3",
                        style=dict(color=C["dark_teal"]),
                        selected_style=dict(color=C["dark_teal"],
                                            borderTop=f"3px solid {C['ken_green']}",
                                            fontWeight="600")),

                # ── Tab: Consistency ──────────────────────────────────────────
                dcc.Tab(label="Consistency", value="consistency",
                        style=dict(color=C["dark_teal"]),
                        selected_style=dict(color=C["dark_teal"],
                                            borderTop=f"3px solid {C['ken_green']}",
                                            fontWeight="600")),

                # ── Tab: Output Weights ────────────────────────────────────────
                dcc.Tab(label="Output Weights", value="output",
                        style=dict(color=C["dark_teal"]),
                        selected_style=dict(color=C["dark_teal"],
                                            borderTop=f"3px solid {C['ken_green']}",
                                            fontWeight="600")),
            ],
        ),

        html.Div(id="tab-content"),
    ]),
])


# ── Tab callback ──────────────────────────────────────────────────────────────
@app.callback(Output("tab-content", "children"), Input("tabs", "value"))
def render_tab(tab):

    # ── Overview ───────────────────────────────────────────────────────────────
    if tab == "overview":
        summary_cards = []
        sections_info = [
            ("Main Criteria", "AHP", agg["main_w"], MAIN_LABELS, agg["main_cr"], 0.10, kw_main),
            ("Surgical & Care Quality", "AHP", agg["s1_w"], SUB1_LABELS, agg["s1_cr"], 0.10, kw_s1),
            ("Efficiency", "AHP", agg["s2_w"], SUB2_LABELS, agg["s2_cr"], 0.10, kw_s2),
            ("Physician Profiles", "BWM", agg["s3_w"], SUB3_LABELS,
             np.mean([r["s3_cr"] for r in results]), 0.25, kw_s3),
        ]
        for sec_name, method, weights, labels, cr, thr, kw in sections_info:
            top_idx = int(np.argmax(weights))
            top_lbl = labels[top_idx].replace("\n", " ")
            ok_cr   = cr <= thr
            ok_kw   = kw >= 0.4
            summary_cards.append(html.Div(style=dict(
                background=C["white"],
                border=f"1px solid {C['teal_mist']}",
                borderRadius="10px",
                padding="18px",
                flex="1",
                minWidth="200px",
            ), children=[
                html.Div(style=dict(display="flex", justifyContent="space-between",
                                    alignItems="flex-start"), children=[
                    html.Span(sec_name, style=dict(fontSize="13px", fontWeight="600",
                                                   color=C["dark_teal"])),
                    html.Span(method, style=dict(
                        background=C["pale_teal"], color=C["mid_teal"],
                        borderRadius="12px", padding="2px 10px", fontSize="11px",
                        fontWeight="600",
                    )),
                ]),
                html.P(f"Top: {top_lbl} ({weights[top_idx]*100:.1f}%)",
                       style=dict(fontSize="12px", color=C["charcoal"], margin="8px 0 4px")),
                html.Div(style=dict(display="flex", gap="6px", flexWrap="wrap"), children=[
                    html.Span(
                        f"CR {cr:.3f} {'✓' if ok_cr else '⚠'}",
                        style=dict(
                            background=C["pale_teal"] if ok_cr else "#FDE8D8",
                            color=C["ken_green"] if ok_cr else C["amber"],
                            borderRadius="12px", padding="2px 9px", fontSize="11px",
                        )
                    ),
                    html.Span(
                        f"W {kw:.2f} {'✓' if ok_kw else '⚠'}",
                        style=dict(
                            background=C["pale_teal"] if ok_kw else "#FDE8D8",
                            color=C["ken_green"] if ok_kw else C["amber"],
                            borderRadius="12px", padding="2px 9px", fontSize="11px",
                        )
                    ),
                ]),
            ]))

        return html.Div([
            section_label("Summary"),
            html.Div(summary_cards, style=dict(display="flex", gap="14px",
                                               flexWrap="wrap", marginBottom="24px")),

            card([
                section_label("Aggregate global weights — all leaf criteria"),
                dcc.Graph(figure=fig_radar, config=dict(displayModeBar=False)),
            ]),

            html.Div(style=dict(display="grid",
                                gridTemplateColumns="1fr 1fr",
                                gap="16px"), children=[
                card([
                    section_label("Inter-rater Consistency (Kendall's W)"),
                    dcc.Graph(figure=fig_kw, config=dict(displayModeBar=False)),
                ]),
                card([
                    section_label("Intra-rater Consistency Ratios"),
                    dcc.Graph(figure=fig_cr_heat, config=dict(displayModeBar=False)),
                    html.P("AHP threshold: CR < 0.10 · BWM threshold: CR < 0.25",
                           style=dict(fontSize="11px", color=C["mid_teal"], marginTop="6px")),
                ]),
            ]),
        ])

    # ── Main criteria ──────────────────────────────────────────────────────────
    if tab == "main":
        gauge_figs = [cr_gauge(r["main_cr"], f"R{i+1} CR") for i, r in enumerate(results)]
        return html.Div([
            card([
                section_label("Main Criteria — AHP Pairwise Comparison"),
                html.P("Three main criteria: Surgical & Care Quality, Efficiency, Physician Profiles.",
                       style=dict(fontSize="12px", color=C["charcoal"], marginBottom="12px")),
                html.Div(style=dict(display="flex", gap="10px", marginBottom="12px",
                                    flexWrap="wrap"), children=[
                    html.Div([
                        html.Span(f"Respondent {i+1}  ",
                                  style=dict(fontSize="12px", color=C["charcoal"])),
                        cr_badge(r["main_cr"]),
                    ], style=dict(marginBottom="4px"))
                    for i, r in enumerate(results)
                ] + [
                    html.Div([
                        html.Span("Aggregate  ", style=dict(fontSize="12px", color=C["charcoal"])),
                        cr_badge(agg["main_cr"]),
                    ]),
                ]),
                dcc.Graph(figure=fig_main, config=dict(displayModeBar=False)),
            ]),
            card([
                section_label("Consistency Gauges"),
                html.Div(
                    style=dict(display="flex", gap="10px", flexWrap="wrap"),
                    children=[
                        html.Div(dcc.Graph(figure=g, config=dict(displayModeBar=False)),
                                 style=dict(flex="1", minWidth="150px"))
                        for g in gauge_figs
                    ]
                ),
                html.P("CR < 0.10 indicates acceptable consistency.",
                       style=dict(fontSize="11px", color=C["mid_teal"])),
            ]),
        ])

    # ── Sub-criteria 1 ─────────────────────────────────────────────────────────
    if tab == "s1":
        gauge_figs = [cr_gauge(r["s1_cr"], f"R{i+1} CR") for i, r in enumerate(results)]
        return html.Div([
            card([
                section_label("Surgical & Care Quality Sub-criteria — AHP"),
                html.P("Four sub-criteria: Surgical Complication Rate, Preventable Adverse Event Rate, "
                       "Teaching Contribution, People Experience.",
                       style=dict(fontSize="12px", color=C["charcoal"], marginBottom="12px")),
                html.Div(style=dict(display="flex", gap="10px", marginBottom="12px",
                                    flexWrap="wrap"), children=[
                    html.Div([
                        html.Span(f"Respondent {i+1}  ",
                                  style=dict(fontSize="12px", color=C["charcoal"])),
                        cr_badge(r["s1_cr"]),
                    ], style=dict(marginBottom="4px"))
                    for i, r in enumerate(results)
                ] + [
                    html.Div([
                        html.Span("Aggregate  ", style=dict(fontSize="12px", color=C["charcoal"])),
                        cr_badge(agg["s1_cr"]),
                    ]),
                ]),
                dcc.Graph(figure=fig_s1, config=dict(displayModeBar=False)),
            ]),
            card([
                section_label("Consistency Gauges"),
                html.Div(
                    style=dict(display="flex", gap="10px", flexWrap="wrap"),
                    children=[
                        html.Div(dcc.Graph(figure=g, config=dict(displayModeBar=False)),
                                 style=dict(flex="1", minWidth="150px"))
                        for g in gauge_figs
                    ]
                ),
            ]),
        ])

    # ── Sub-criteria 2 ─────────────────────────────────────────────────────────
    if tab == "s2":
        gauge_figs = [cr_gauge(r["s2_cr"], f"R{i+1} CR") for i, r in enumerate(results)]
        return html.Div([
            card([
                section_label("Efficiency Sub-criteria — AHP"),
                html.P("Three sub-criteria: Adherence to Minimum Bookings, "
                       "OR Block Utilization, On-time Start.",
                       style=dict(fontSize="12px", color=C["charcoal"], marginBottom="12px")),
                html.Div(style=dict(display="flex", gap="10px", marginBottom="12px",
                                    flexWrap="wrap"), children=[
                    html.Div([
                        html.Span(f"Respondent {i+1}  ",
                                  style=dict(fontSize="12px", color=C["charcoal"])),
                        cr_badge(r["s2_cr"]),
                    ], style=dict(marginBottom="4px"))
                    for i, r in enumerate(results)
                ] + [
                    html.Div([
                        html.Span("Aggregate  ", style=dict(fontSize="12px", color=C["charcoal"])),
                        cr_badge(agg["s2_cr"]),
                    ]),
                ]),
                dcc.Graph(figure=fig_s2, config=dict(displayModeBar=False)),
            ]),
            card([
                section_label("Consistency Gauges"),
                html.Div(
                    style=dict(display="flex", gap="10px", flexWrap="wrap"),
                    children=[
                        html.Div(dcc.Graph(figure=g, config=dict(displayModeBar=False)),
                                 style=dict(flex="1", minWidth="150px"))
                        for g in gauge_figs
                    ]
                ),
            ]),
        ])

    # ── Sub-criteria 3 (BWM) ───────────────────────────────────────────────────
    if tab == "s3":
        bwm_detail_rows = []
        for i, r in enumerate(results):
            best  = SUB3_NAMES[r["best_idx"]]
            worst = SUB3_NAMES[r["worst_idx"]]
            bwm_detail_rows.append(html.Tr([
                html.Td(f"Respondent {i+1}", style=dict(padding="8px 12px",
                        fontWeight="600", color=C["dark_teal"])),
                html.Td(best,  style=dict(padding="8px 12px", color=C["ken_green"])),
                html.Td(worst, style=dict(padding="8px 12px", color=C["amber"])),
                html.Td(f"{r['aBW']:.0f}", style=dict(padding="8px 12px",
                        textAlign="center")),
                html.Td(f"{r['s3_xi']:.4f}", style=dict(padding="8px 12px",
                        textAlign="center")),
                html.Td(
                    bwm_cr_badge(r["s3_cr"]),
                    style=dict(padding="8px 12px"),
                ),
            ]))

        return html.Div([
            card([
                section_label("Physician Profiles Sub-criteria — Best-Worst Method (BWM)"),
                html.P(
                    "Eight sub-criteria evaluated via BWM. Each respondent identified their "
                    "most- (Best) and least-important (Worst) sub-criterion, then provided "
                    "pairwise comparisons against all others. An LP solves for optimal weights "
                    "with minimum inconsistency ξ*.",
                    style=dict(fontSize="12px", color=C["charcoal"], marginBottom="16px"),
                ),
                html.Table(style=dict(
                    width="100%", borderCollapse="collapse",
                    background=C["white"], borderRadius="8px",
                    overflow="hidden", fontSize="13px",
                ), children=[
                    html.Thead(html.Tr([
                        html.Th(h, style=dict(
                            background=C["dark_teal"], color=C["white"],
                            padding="10px 12px", textAlign="left", fontWeight="600",
                            fontSize="12px",
                        ))
                        for h in ["Respondent", "Best (Most Important)", "Worst (Least Important)",
                                  "aBW", "ξ*", "Consistency"]
                    ])),
                    html.Tbody(bwm_detail_rows),
                ]),
            ]),
            card([
                section_label("BWM Aggregate Weights — Physician Profiles"),
                dcc.Graph(figure=fig_s3, config=dict(displayModeBar=False)),
                html.P("BWM threshold: CR < 0.25 · Aggregate computed via geometric mean of "
                       "individual weight vectors.",
                       style=dict(fontSize="11px", color=C["mid_teal"], marginTop="8px")),
            ]),
        ])

    # ── Consistency ────────────────────────────────────────────────────────────
    if tab == "consistency":
        # Build per-respondent CR summary
        cr_rows = []
        for i, r in enumerate(results):
            cr_rows.append(html.Tr([
                html.Td(f"Respondent {i+1}", style=dict(
                    padding="8px 12px", fontWeight="600", color=C["dark_teal"])),
                *[html.Td(cr_badge(r[k], 0.10), style=dict(padding="8px 12px"))
                  for k in ("main_cr", "s1_cr", "s2_cr")],
                html.Td(bwm_cr_badge(r["s3_cr"], 0.25), style=dict(padding="8px 12px")),
            ]))

        kw_rows = []
        for sec, kw in [("Main Criteria", kw_main), ("Surgical & Care Quality", kw_s1),
                        ("Efficiency", kw_s2), ("Physician Profiles", kw_s3)]:
            ok = kw >= 0.4
            kw_rows.append(html.Tr([
                html.Td(sec, style=dict(padding="8px 12px", color=C["dark_teal"])),
                html.Td(f"{kw:.3f}", style=dict(padding="8px 12px",
                        fontWeight="600",
                        color=C["ken_green"] if kw >= 0.7 else C["amber"] if ok else C["dark_teal"])),
                html.Td(
                    "Strong" if kw >= 0.7 else "Moderate" if ok else "Weak",
                    style=dict(padding="8px 12px", fontSize="12px",
                               color=C["ken_green"] if kw >= 0.7 else C["amber"] if ok else C["dark_teal"])
                ),
            ]))

        return html.Div([
            card([
                section_label("Intra-rater Consistency — per respondent"),
                html.P(
                    "AHP Consistency Ratio (CR): values < 0.10 indicate acceptable consistency. "
                    "BWM CR: values < 0.25 are acceptable (Rezaei 2015). "
                    "CR = CI / RI for AHP; CR = ξ* / CI(aBW) for BWM.",
                    style=dict(fontSize="12px", color=C["charcoal"], marginBottom="14px"),
                ),
                html.Table(style=dict(
                    width="100%", borderCollapse="collapse", fontSize="13px",
                ), children=[
                    html.Thead(html.Tr([
                        html.Th(h, style=dict(
                            background=C["dark_teal"], color=C["white"],
                            padding="10px 12px", textAlign="left", fontWeight="600",
                        ))
                        for h in ["Respondent", "Main Criteria (AHP)",
                                  "Surgical & Care Quality (AHP)", "Efficiency (AHP)",
                                  "Physician Profiles (BWM)"]
                    ])),
                    html.Tbody(cr_rows),
                ]),
                dcc.Graph(figure=fig_cr_heat, config=dict(displayModeBar=False),
                          style=dict(marginTop="16px")),
            ]),

            card([
                section_label("Inter-rater Consistency — Kendall's W"),
                html.P(
                    "Kendall's W measures the degree of agreement among respondents in their "
                    "weight rankings. W = 1 → perfect agreement; W < 0.4 → weak agreement.",
                    style=dict(fontSize="12px", color=C["charcoal"], marginBottom="14px"),
                ),
                html.Table(style=dict(
                    width="100%", borderCollapse="collapse", fontSize="13px",
                    marginBottom="16px",
                ), children=[
                    html.Thead(html.Tr([
                        html.Th(h, style=dict(
                            background=C["dark_teal"], color=C["white"],
                            padding="10px 12px", textAlign="left",
                        ))
                        for h in ["Section", "Kendall's W", "Interpretation"]
                    ])),
                    html.Tbody(kw_rows),
                ]),
                dcc.Graph(figure=fig_kw, config=dict(displayModeBar=False)),
            ]),

            card([
                section_label("Aggregate Consistency Ratios"),
                html.Div(style=dict(display="flex", gap="16px", flexWrap="wrap"), children=[
                    html.Div([
                        html.P("Main Criteria", style=dict(fontSize="12px", color=C["mid_teal"],
                                                            textAlign="center", margin="0 0 4px")),
                        dcc.Graph(figure=cr_gauge(agg["main_cr"], "Aggregate CR"),
                                  config=dict(displayModeBar=False)),
                    ], style=dict(flex="1", minWidth="140px")),
                    html.Div([
                        html.P("Surgical & Care Quality", style=dict(fontSize="12px", color=C["mid_teal"],
                                                                       textAlign="center", margin="0 0 4px")),
                        dcc.Graph(figure=cr_gauge(agg["s1_cr"], "Aggregate CR"),
                                  config=dict(displayModeBar=False)),
                    ], style=dict(flex="1", minWidth="140px")),
                    html.Div([
                        html.P("Efficiency", style=dict(fontSize="12px", color=C["mid_teal"],
                                                         textAlign="center", margin="0 0 4px")),
                        dcc.Graph(figure=cr_gauge(agg["s2_cr"], "Aggregate CR"),
                                  config=dict(displayModeBar=False)),
                    ], style=dict(flex="1", minWidth="140px")),
                    html.Div([
                        html.P("Physician Profiles (BWM avg)", style=dict(fontSize="12px", color=C["mid_teal"],
                                                                            textAlign="center", margin="0 0 4px")),
                        dcc.Graph(figure=cr_gauge(float(np.mean([r["s3_cr"] for r in results])),
                                                  "Avg CR", threshold=0.25),
                                  config=dict(displayModeBar=False)),
                    ], style=dict(flex="1", minWidth="140px")),
                ]),
            ]),
        ])

    # ── Output Weights ─────────────────────────────────────────────────────────
    if tab == "output":
        # Build output table with full detail
        rows_main = []
        for j, (lbl, w) in enumerate(zip(MAIN_LABELS, agg["main_w"])):
            rows_main.append({
                "Criterion": lbl.replace("\n", " "),
                "Level": "Main",
                "Method": "AHP",
                "Local Weight": f"{w*100:.2f}%",
                "Global Weight": f"{w*100:.2f}%",
            })

        rows_detail = []
        for j, (lbl, lw) in enumerate(zip(SUB1_LABELS, agg["s1_w"])):
            gw = agg["main_w"][0] * lw
            rows_detail.append({
                "Criterion": lbl.replace("\n", " "),
                "Parent": "Surgical & Care Quality",
                "Method": "AHP",
                "Local Weight": f"{lw*100:.2f}%",
                "Global Weight": f"{gw*100:.3f}%",
            })
        for j, (lbl, lw) in enumerate(zip(SUB2_LABELS, agg["s2_w"])):
            gw = agg["main_w"][1] * lw
            rows_detail.append({
                "Criterion": lbl.replace("\n", " "),
                "Parent": "Efficiency",
                "Method": "AHP",
                "Local Weight": f"{lw*100:.2f}%",
                "Global Weight": f"{gw*100:.3f}%",
            })
        for j, (lbl, lw) in enumerate(zip(SUB3_LABELS, agg["s3_w"])):
            gw = agg["main_w"][2] * lw
            rows_detail.append({
                "Criterion": lbl.replace("\n", " "),
                "Parent": "Physician Profiles",
                "Method": "BWM",
                "Local Weight": f"{lw*100:.2f}%",
                "Global Weight": f"{gw*100:.3f}%",
            })

        # Stacked bar: global weights breakdown
        global_s1 = agg["main_w"][0] * agg["s1_w"] * 100
        global_s2 = agg["main_w"][1] * agg["s2_w"] * 100
        global_s3 = agg["main_w"][2] * agg["s3_w"] * 100

        all_labels = (
            [l.replace("\n", " ") for l in SUB1_LABELS]
            + [l.replace("\n", " ") for l in SUB2_LABELS]
            + [l.replace("\n", " ") for l in SUB3_LABELS]
        )
        all_global = np.concatenate([global_s1, global_s2, global_s3])
        parent_cols = (
            [C["ken_green"]] * 4 + [C["mid_teal"]] * 3 + [C["amber"]] * 8
        )

        fig_global = go.Figure(go.Bar(
            x=all_labels,
            y=np.round(all_global, 2),
            marker_color=parent_cols,
            text=[f"{v:.2f}%" for v in all_global],
            textposition="outside",
        ))
        fig_global.update_layout(
            title=dict(text="Global Weights — All Leaf Criteria",
                       font=dict(color=C["dark_teal"], size=14)),
            yaxis=dict(title="Global Weight (%)", gridcolor=C["teal_mist"]),
            paper_bgcolor=C["white"],
            plot_bgcolor=C["light_mint"],
            font=dict(family="Helvetica, Arial, sans-serif", color=C["charcoal"]),
            height=380,
            margin=dict(t=50, b=120, l=50, r=20),
            xaxis=dict(tickangle=-35, tickfont=dict(size=10)),
        )
        legend_items = [
            (C["ken_green"], "Surgical & Care Quality"),
            (C["mid_teal"],  "Efficiency"),
            (C["amber"],     "Physician Profiles"),
        ]
        legend_html = html.Div(style=dict(display="flex", gap="20px",
                                           marginTop="8px", flexWrap="wrap"), children=[
            html.Div(style=dict(display="flex", alignItems="center", gap="6px"), children=[
                html.Div(style=dict(width="14px", height="14px",
                                     background=col, borderRadius="3px")),
                html.Span(lbl, style=dict(fontSize="12px", color=C["charcoal"])),
            ])
            for col, lbl in legend_items
        ])

        tbl_style = dict(
            style_header=dict(
                backgroundColor=C["dark_teal"], color=C["white"],
                fontWeight="600", fontSize="12px",
            ),
            style_cell=dict(
                fontSize="12px", color=C["charcoal"], padding="8px 12px",
                border=f"1px solid {C['teal_mist']}",
            ),
            style_data_conditional=[
                dict(if_row_index="odd",
                     backgroundColor=C["pale_teal"]),
            ],
        )

        return html.Div([
            card([
                section_label("Main Criteria Weights"),
                dash_table.DataTable(
                    data=rows_main,
                    columns=[{"name": c, "id": c} for c in rows_main[0]],
                    **tbl_style,
                ),
            ]),
            card([
                section_label("Sub-criteria Weights (Local & Global)"),
                dash_table.DataTable(
                    data=rows_detail,
                    columns=[{"name": c, "id": c} for c in rows_detail[0]],
                    **tbl_style,
                    sort_action="native",
                    filter_action="native",
                ),
            ]),
            card([
                section_label("Global Weight Distribution"),
                dcc.Graph(figure=fig_global, config=dict(displayModeBar=False)),
                legend_html,
                html.P(
                    "Global Weight = Main Criterion Weight × Local Sub-criterion Weight. "
                    "All global weights sum to 100%.",
                    style=dict(fontSize="11px", color=C["mid_teal"], marginTop="10px"),
                ),
            ]),
        ])

    return html.Div("Select a tab.", style=dict(color=C["charcoal"]))


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=8050)
