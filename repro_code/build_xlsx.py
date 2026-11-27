"""Build the campaign workbook from the packaged trial-level outputs."""
from pathlib import Path
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.utils import get_column_letter
from scenarios3 import build_battery3, BATTERY3_ORDER

PACKAGE_DIR = Path(__file__).resolve().parent.parent
DATA = PACKAGE_DIR / "data"
OUT = PACKAGE_DIR / "RJSI_EKF_results.xlsx"

ALL = pd.read_csv(DATA / "all_trials_with_b3.csv")
MAP = pd.read_csv(DATA / "superiority_map.csv")
VER = pd.read_csv(DATA / "superiority_map_verdicts.csv")
DOSE = pd.read_csv(DATA / "dose_response.csv")
OW = pd.read_csv(DATA / "outage_window_stats.csv")
INP = pd.read_csv(DATA / "input_map_stats.csv")

FONT_NAME = "Aptos"
HEADER_BOLD = True
PRIMARY, SECONDARY = "163A5F", "DCE6F1"
NEUTRAL_900, NEUTRAL_600, NEUTRAL_200 = "202124", "5F6368", "DADCE0"
NEUTRAL_100, NEUTRAL_0 = "F8F9FA", "FFFFFF"
ACCENT_POSITIVE, ACCENT_NEGATIVE, ACCENT_WARNING = "137333", "C5221F", "B06000"


def setup_sheet(ws, title, last_col):
    ws.sheet_view.showGridLines = False
    ws.merge_cells(start_row=1, start_column=2, end_row=1, end_column=last_col)
    cell = ws.cell(row=1, column=2, value=title)
    cell.font = Font(name=FONT_NAME, size=14, bold=True, color=NEUTRAL_0)
    cell.fill = PatternFill("solid", fgColor=PRIMARY)
    cell.alignment = Alignment(vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 32


def style_header_row(ws, row_num, col_start, col_end):
    for row in ws.iter_rows(min_row=row_num, max_row=row_num,
                            min_col=col_start, max_col=col_end):
        for cell in row:
            cell.font = Font(name=FONT_NAME, bold=True, color=NEUTRAL_0)
            cell.fill = PatternFill("solid", fgColor=PRIMARY)
            cell.alignment = Alignment(horizontal="center", vertical="center",
                                       wrap_text=True)
            cell.border = Border(bottom=Side(style="thin", color=NEUTRAL_200))
    ws.row_dimensions[row_num].height = 30


def style_data_row(ws, row_num, col_start, col_end, row_index):
    fill = NEUTRAL_0 if row_index % 2 == 0 else NEUTRAL_100
    for row in ws.iter_rows(min_row=row_num, max_row=row_num,
                            min_col=col_start, max_col=col_end):
        for cell in row:
            cell.font = Font(name=FONT_NAME, size=10, color=NEUTRAL_900)
            cell.fill = PatternFill("solid", fgColor=fill)
            cell.alignment = Alignment(vertical="center", wrap_text=True)
            cell.border = Border(bottom=Side(style="hair", color=NEUTRAL_200))


def font_caption():
    return Font(name=FONT_NAME, size=9, italic=True, color=NEUTRAL_600)


def auto_fit_columns(ws, min_width=9, max_width=34, header_row=4,
                     data_start_row=5):
    for col in range(2, ws.max_column + 1):
        letter = get_column_letter(col)
        width = max((len(str(ws.cell(row, col).value or ""))
                     for row in range(header_row, ws.max_row + 1)),
                    default=min_width)
        ws.column_dimensions[letter].width = min(max(width + 2, min_width),
                                                 max_width)

BASELINES = ["Huber-EKF", "EKF", "UKF", "SR-UKF", "MCEKF", "AEKF-AUG",
             "TS-UMV", "M-UIEKF"]
FAMILY_LABEL = {
    'main': "scenario set 1 (baseline scenarios)",
    'new': "scenario set 2 (extended conditions)",
    'A': "A: input channel absent, clean",
    'B': "B: absent + impulsive noise",
    'C': "C: absent + model mismatch",
    'D': "D: absent + outages",
    'E': "E: speed-dropout sweep",
    'F': "F: speed-noise sweep",
    'G': "G: input-magnitude sweep",
    'X': "X: combined-stress profile"}

# scenario order: sets 1-2, then set 3 by family
scens_b12 = ALL[ALL.battery != 'b3'].scenario.unique().tolist()
b3s = ALL[ALL.battery == 'b3'].scenario.unique().tolist()
_pos = {s: i for i, s in enumerate(b3s)}
fam_order = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'X']
fam_of = dict(zip(ALL[ALL.battery == 'b3'].scenario, ALL[ALL.battery == 'b3'].family))
b3s.sort(key=lambda s: (fam_order.index(fam_of[s]), _pos[s]))
ROWS = scens_b12 + b3s

imp = {(r.baseline, r.scenario): r.imp_pct for _, r in MAP.iterrows()}
dz = {(r.baseline, r.scenario): r.dz for _, r in MAP.iterrows()}
verdict = dict(zip(VER.scenario, VER.verdict))
best_other = dict(zip(VER.scenario, VER.best_other))
imp_best = dict(zip(VER.scenario, VER.imp_vs_best_pct))
mean_pos = ALL.groupby(['scenario', 'method'])['pos_rmse'].mean()

wb = Workbook()

# ============================================================ Sheet 1: the map
ws = wb.active
ws.title = "Superiority Map"
headers = (["Scenario", "Group / family", "RJSI-EKF pos RMSE"] +
           [f"vs {b} (%)" for b in BASELINES] +
           ["vs lowest-mean rival (%)", "Lowest-mean rival*", "Verdict vs Huber-EKF"])
last_col = len(headers) + 1
setup_sheet(ws, title="RJSI-EKF applicability map - paired improvement in "
                      "position RMSE (positive = proposed better), 30-40 "
                      "shared-noise trials per scenario", last_col=last_col)
for c, h in enumerate(headers, start=2):
    ws.cell(row=4, column=c, value=h)
style_header_row(ws, row_num=4, col_start=2, col_end=last_col)
r = 5
for i, s in enumerate(ROWS):
    fam = fam_of.get(s, 'main' if s in ALL[ALL.battery == 'main'].scenario.unique() else 'new')
    row_vals = [s, FAMILY_LABEL[fam], round(mean_pos.loc[(s, 'RJSI-EKF')], 3)]
    for b in BASELINES:
        row_vals.append(round(imp[(b, s)], 2) if (b, s) in imp else None)
    row_vals += [round(imp_best[s], 2), best_other.get(s, ""),
                 verdict.get(s, "")]
    for c, v in enumerate(row_vals, start=2):
        cell = ws.cell(row=r, column=c, value=v)
        if c in (4,) or 5 <= c <= 13:
            cell.number_format = '0.000' if c == 4 else '+0.0;-0.0;0.0'
            cell.alignment = Alignment(horizontal='right', vertical='center')
        else:
            cell.alignment = Alignment(horizontal='left', vertical='center')
    style_data_row(ws, row_num=r, col_start=2, col_end=last_col, row_index=i)
    # re-apply alignment after styling
    for c in range(4, 14):
        ws.cell(row=r, column=c).alignment = Alignment(horizontal='right',
                                                       vertical='center')
    r += 1
last_data = r - 1
# colour scale across the 8 improvement columns
ws.conditional_formatting.add(
    f"E5:L{last_data}",
    ColorScaleRule(start_type='num', start_value=-20, start_color='F8696B',
                   mid_type='num', mid_value=0, mid_color='FFFFFF',
                   end_type='num', end_value=30, end_color='63BE7B'))
ws.conditional_formatting.add(
    f"M5:M{last_data}",
    ColorScaleRule(start_type='num', start_value=-10, start_color='F8696B',
                   mid_type='num', mid_value=0, mid_color='FFFFFF',
                   end_type='num', end_value=15, end_color='63BE7B'))
cap = ("Position tests use global Holm correction across all 440 scenario-by-baseline "
       "comparisons across the eight alternative filters. "
       "DECISIVE = Holm p<0.05 AND improvement>=3% AND dz>=0.5 vs Huber-EKF. "
       "*Lowest-mean rival is descriptive, not an inferential ranking. "
       "All numbers use paired shared-noise trials.")
ws.cell(row=last_data + 2, column=2, value=cap).font = font_caption()
ws.freeze_panes = "C5"
auto_fit_columns(ws, min_width=9, max_width=34, header_row=4, data_start_row=5)

# ============================================================ Sheet 2: dose-response
ws2 = wb.create_sheet("Dose-Response Sweeps")
setup_sheet(ws2, title="Dose-response of the advantage along five severity axes "
                       "(paired improvement, position RMSE)", last_col=8)
hdr = ["Axis / severity", "Scenario", "RJSI-EKF pos RMSE", "Baseline",
       "Improvement (%)", "Cohen dz", "global-Holm p", "n trials"]
for c, h in enumerate(hdr, start=2):
    ws2.cell(row=4, column=c, value=h)
style_header_row(ws2, row_num=4, col_start=2, col_end=9)
r = 5
i_row = 0
for sweep in DOSE.sweep.unique():
    sub = DOSE[DOSE.sweep == sweep]
    # section title row
    ws2.merge_cells(start_row=r, start_column=2, end_row=r, end_column=9)
    cell = ws2.cell(row=r, column=2, value=sweep)
    cell.font = Font(name=FONT_NAME, size=11, bold=HEADER_BOLD, color=PRIMARY)
    cell.fill = PatternFill('solid', fgColor=SECONDARY)
    cell.alignment = Alignment(horizontal='left', vertical='center')
    ws2.row_dimensions[r].height = 22
    r += 1
    for _, d in sub.iterrows():
        vals = [d.severity, d.scenario, round(d.rjsi_mean, 3), d.baseline,
                round(d.imp_pct, 2), round(d.dz, 2) if pd.notna(d.dz) else None,
                float(d.holm_global) if pd.notna(d.holm_global) else None,
                int(d.n)]
        for c, v in enumerate(vals, start=2):
            cell = ws2.cell(row=r, column=c, value=v)
            if c in (4, 6, 7, 8):
                cell.number_format = {'4': '0.000', '6': '+0.00;-0.00;0.00',
                                      '7': '0.0E+00', '8': '0'}[str(c)]
        style_data_row(ws2, row_num=r, col_start=2, col_end=9, row_index=i_row)
        for c in (4, 6, 7, 8):
            ws2.cell(row=r, column=c).alignment = Alignment(horizontal='right',
                                                            vertical='center')
        r += 1
        i_row += 1
ws2.cell(row=r + 1, column=2,
         value="Anchors from scenario sets 1-2: Multi-Step, Abrupt, HighNoiseSpeed, "
               "NoSpeed-Glitch. Improvement positive = RJSI-EKF better; "
               "paired t-tests on shared-noise trials.").font = font_caption()
ws2.freeze_panes = "B5"

# ============================================ Sheet 3: per-scenario means (long)
ws3 = wb.create_sheet("Per-Scenario Means")
setup_sheet(ws3, title="Mean metrics per scenario and method "
                       "(position / velocity / input RMSE, m and m/s^2)", last_col=9)
hdr3 = ["Scenario", "Group / family", "Method", "pos RMSE (m)",
        "vel RMSE (m/s)", "input RMSE (m/s^2)"]
for c, h in enumerate(hdr3, start=2):
    ws3.cell(row=4, column=c, value=h)
style_header_row(ws3, row_num=4, col_start=2, col_end=7)
g = ALL.groupby(['scenario', 'method'])[['pos_rmse', 'vel_rmse', 'in_rmse']].mean()
r = 5
i_row = 0
best_pos = {}
for s in ROWS:
    mus = {m: g.loc[(s, m), 'pos_rmse'] for m in g.loc[s].index}
    best_pos[s] = min(mus.values())
for s in ROWS:
    fam = fam_of.get(s, 'main' if s in ALL[ALL.battery == 'main'].scenario.unique() else 'new')
    for m in ["RJSI-EKF", "AEKF-AUG", "TS-UMV", "M-UIEKF",
              "Huber-EKF", "EKF", "UKF", "SR-UKF", "MCEKF"]:
        if (s, m) not in g.index:
            continue
        vals = [s, FAMILY_LABEL[fam], m,
                round(g.loc[(s, m), 'pos_rmse'], 3),
                round(g.loc[(s, m), 'vel_rmse'], 3),
                (round(g.loc[(s, m), 'in_rmse'], 3)
                 if pd.notna(g.loc[(s, m), 'in_rmse']) else "--")]
        for c, v in enumerate(vals, start=2):
            ws3.cell(row=r, column=c, value=v)
        style_data_row(ws3, row_num=r, col_start=2, col_end=7, row_index=i_row)
        # highlight the best method and the proposed row
        if abs(vals[3] - best_pos[s]) < 5e-4:
            ws3.cell(row=r, column=5).font = Font(name=FONT_NAME, size=11,
                                                  bold=HEADER_BOLD, color=ACCENT_POSITIVE)
        if m == "RJSI-EKF":
            for c in range(2, 8):
                ws3.cell(row=r, column=c).fill = PatternFill(
                    'solid', fgColor=SECONDARY)
        for c in (5, 6, 7):
            ws3.cell(row=r, column=c).alignment = Alignment(horizontal='right',
                                                            vertical='center')
        r += 1
        i_row += 1
ws3.freeze_panes = "B5"
auto_fit_columns(ws3, min_width=9, max_width=30, header_row=4, data_start_row=5)

# ============================================ Sheet 4: verdict summary
ws4 = wb.create_sheet("Verdict Summary")
setup_sheet(ws4, title="Where is RJSI-EKF the method of choice? "
                       "Family-level verdict roll-up", last_col=8)
hdr4 = ["Group / family", "Scenarios", "Wins vs Huber-EKF", "Decisive",
        "Losses", "Reading"]
for c, h in enumerate(hdr4, start=2):
    ws4.cell(row=4, column=c, value=h)
style_header_row(ws4, row_num=4, col_start=2, col_end=7)
fam_read = {
    'A': "Six of seven clean position-only scenarios are decisive vs Huber-EKF; one is parity.",
    'B': "Four of six contaminated position-only scenarios are decisive; the rest include a smaller win and parity.",
    'C': "All three tested position-only model-mismatch scenarios are decisive vs Huber-EKF.",
    'D': "All six tested announced-outage family scenarios are decisive vs Huber-EKF.",
    'E': "No speed-dropout scenario is decisive vs Huber-EKF.",
    'F': "Two of three speed-noise scenarios are decisive; one is parity.",
    'G': "Only the largest input-magnitude point is decisive; the smallest is a significant small loss.",
    'X': "Lowest observed mean position RMSE, but not significant vs Huber-EKF after global correction."}
ver_fam = VER[VER.scenario.isin(b3s)]
rows4 = []
for fam in fam_order:
    members = [s for s in b3s if fam_of[s] == fam]
    w = sum(1 for s in members
            if verdict[s].startswith(("DECISIVE", "win")))
    d = sum(1 for s in members if verdict[s].startswith("DECISIVE"))
    l = sum(1 for s in members if verdict[s].startswith("loss"))
    rows4.append([FAMILY_LABEL[fam], len(members), w, d, l, fam_read[fam]])
# scenario sets 1-2 roll-up
for bat, lab in [('main', 'scenario set 1 (baseline scenarios)'),
                 ('new', 'scenario set 2 (extended conditions)')]:
    members = [s for s in scens_b12
               if s in ALL[ALL.battery == bat].scenario.unique()]
    w = sum(1 for s in members if verdict[s].startswith(("DECISIVE", "win")))
    d = sum(1 for s in members if verdict[s].startswith("DECISIVE"))
    l = sum(1 for s in members if verdict[s].startswith("loss"))
    note = ("Global-Holm summary; baseline full-sensing scenarios are mixed."
    if bat == 'main' else
    "Global-Holm summary; outcomes vary by scenario and baseline.")
    rows4.append([lab, len(members), w, d, l, note])
r = 5
for i, vals in enumerate(rows4):
    for c, v in enumerate(vals, start=2):
        ws4.cell(row=r, column=c, value=v)
    style_data_row(ws4, row_num=r, col_start=2, col_end=7, row_index=i)
    for c in (3, 4, 5, 6):
        ws4.cell(row=r, column=c).alignment = Alignment(horizontal='center',
                                                       vertical='center')
    r += 1
tot_r = r
ws4.cell(row=tot_r, column=2, value="TOTAL (55 scenario points)")
ws4.cell(row=tot_r, column=3, value=int(VER.scenario.count()))
ws4.cell(row=tot_r, column=4, value=int(sum(1 for v in verdict.values()
                                            if v.startswith(("DECISIVE", "win")))))
ws4.cell(row=tot_r, column=5, value=int(sum(1 for v in verdict.values()
                                            if v.startswith("DECISIVE"))))
ws4.cell(row=tot_r, column=6, value=int(sum(1 for v in verdict.values()
                                            if v.startswith("loss"))))
ws4.cell(row=tot_r, column=7, value="Global Holm correction across 440 position tests; "
                                    "losses also occur outside the baseline full-sensing corner.")
for c in range(2, 8):
    cell = ws4.cell(row=tot_r, column=c)
    cell.fill = PatternFill('solid', fgColor=SECONDARY)
    cell.font = Font(name=FONT_NAME, size=11, bold=HEADER_BOLD, color=PRIMARY)
    cell.border = Border(top=Side(style='medium', color=NEUTRAL_200))
ws4.row_dimensions[tot_r].height = 26
# outage-window + input-map sections
r = tot_r + 3
ws4.merge_cells(start_row=r, start_column=2, end_row=r, end_column=7)
c = ws4.cell(row=r, column=2, value="Outage-window position error "
             "(reported blackout windows only)")
c.font = Font(name=FONT_NAME, size=11, bold=HEADER_BOLD, color=PRIMARY)
c.fill = PatternFill('solid', fgColor=SECONDARY)
r += 1
hdr = ["Scenario", "Baseline", "RJSI-EKF window RMSE", "Improvement (%)",
       "Cohen dz", "global-Holm p"]
for c, h in enumerate(hdr, start=2):
    ws4.cell(row=r, column=c, value=h)
style_header_row(ws4, row_num=r, col_start=2, col_end=7)
r += 1
for i, (_, d) in enumerate(OW.iterrows()):
    vals = [d.scenario, d.baseline, None, round(d.imp_pct, 2),
            round(d.dz, 2) if pd.notna(d.dz) else None,
            float(d.holm_global) if pd.notna(d.holm_global) else None]
    mu = ALL[(ALL.scenario == d.scenario) & (ALL.method == "RJSI-EKF")].out_rmse.mean()
    vals[2] = round(float(mu), 3)
    for c, v in enumerate(vals, start=2):
        cell = ws4.cell(row=r, column=c, value=v)
    style_data_row(ws4, row_num=r, col_start=2, col_end=7, row_index=i)
    for c in (4, 5, 6, 7):
        ws4.cell(row=r, column=c).alignment = Alignment(horizontal='right',
                                                       vertical='center')
        ws4.cell(row=r, column=c).number_format = {
            4: '0.000', 5: '+0.0;-0.0;0.0', 6: '+0.00;-0.00;0.00',
            7: '0.0E+00'}[c]
    r += 1
ws4.freeze_panes = "B5"

# ============================================ Sheet 5: scenario definitions
ws5 = wb.create_sheet("Scenario Definitions")
setup_sheet(ws5, title="Scenario-set-3 definitions (documented severity settings)",
            last_col=7)
hdr5 = ["Scenario", "Family", "Trials", "Severity", "Description"]
for c, h in enumerate(hdr5, start=2):
    ws5.cell(row=4, column=c, value=h)
style_header_row(ws5, row_num=4, col_start=2, col_end=6)
S3 = build_battery3()
r = 5
for i, s in enumerate(BATTERY3_ORDER):
    spec = S3[s]
    vals = [s, spec["family"], spec["n_trials"],
            spec["sev"] if spec["sev"] is not None else "--", spec["desc"]]
    for c, v in enumerate(vals, start=2):
        ws5.cell(row=r, column=c, value=v)
    style_data_row(ws5, row_num=r, col_start=2, col_end=6, row_index=i)
    ws5.cell(row=r, column=4).alignment = Alignment(horizontal='center',
                                                    vertical='center')
    r += 1
ws5.freeze_panes = "B5"
auto_fit_columns(ws5, min_width=9, max_width=60, header_row=4, data_start_row=5)

# ============================================ Sheet 6: input-estimation map
ws6 = wb.create_sheet("Input-Estimation Map")
setup_sheet(ws6, title="Input-estimation accuracy (input RMSE) - RJSI-EKF vs "
                       "the other input-estimating filters, scenario set 3", last_col=9)
hdr6 = ["Baseline", "Scenario", "Improvement (%)", "Cohen dz", "win rate",
        "paired p", "Holm p", "significant"]
for c, h in enumerate(hdr6, start=2):
    ws6.cell(row=4, column=c, value=h)
style_header_row(ws6, row_num=4, col_start=2, col_end=9)
r = 5
for i, (_, d) in enumerate(INP.iterrows()):
    vals = [d.baseline, d.scenario, round(d.imp_pct, 2),
            round(d.dz, 2) if pd.notna(d.dz) else None,
            round(d.win, 2), float(d.t_p), float(d.holm),
            "YES" if d.holm < 0.05 else ""]
    for c, v in enumerate(vals, start=2):
        ws6.cell(row=r, column=c, value=v)
    style_data_row(ws6, row_num=r, col_start=2, col_end=9, row_index=i)
    for c in range(4, 10):
        ws6.cell(row=r, column=c).alignment = Alignment(horizontal='right',
                                                        vertical='center')
    ws6.cell(row=r, column=4).number_format = '+0.0;-0.0;0.0'
    if d.holm < 0.05 and d.imp_pct > 0:
        ws6.cell(row=r, column=9).font = Font(name=FONT_NAME, size=11,
                                              color=ACCENT_POSITIVE)
    elif d.holm < 0.05 and d.imp_pct < 0:
        ws6.cell(row=r, column=9).font = Font(name=FONT_NAME, size=11,
                                              color=ACCENT_NEGATIVE)
    r += 1
ws6.freeze_panes = "B5"
auto_fit_columns(ws6, min_width=9, max_width=26, header_row=4, data_start_row=5)

wb.properties.creator = "RJSI-EKF revision analysis"
wb.save(OUT)
print(f"saved {OUT}")
print(f"sheets: {wb.sheetnames}")
