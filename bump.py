"""
Bump chart: rank progression across regattas, one row per division.

Usage:
    python bump.py
Output is saved to data/charts/.
"""

import csv
import re
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import numpy as np

# ── Filters (keep in sync with visualise.py) ──────────────────────────────────

EVENT     = 'Schoolboys Year 9 Quad Scull (Coxed)'
DIVISIONS = ['1', '2', '3', '4', '5']   # top → bottom in chart
DISTANCE  = '1000m'

EXCLUDE_REGATTAS = []

EXCLUDE_RACES = [
    ('Gregory Terrace', 29),
]

OUTLIER_THRESHOLD = 1.5

# ── School colours ────────────────────────────────────────────────────────────

SCHOOL_COLOURS = {
    'Nudgee':               '#002366',   # Royal Blue
    'The Southport School': '#800000',   # Maroon
    'Gregory Terrace':      '#C41E3A',   # Cardinal Red
    'Brisbane Grammar':     '#0dcaf0',   # Light Blue
    'ACGS':                 '#00539B',   # Blue
    'Brisbane Boys':        '#006247',   # Forest Green
    'Brisbane SHS':         '#C60063',   # Cerise
}

SCHOOL_CODES = {
    'Nudgee':               'Nudgee',
    'The Southport School': 'TSS',
    'Gregory Terrace':      'GT',
    'Brisbane Grammar':     'BGS',
    'ACGS':                 'ACGS',
    'Brisbane Boys':        'BBC',
    'Brisbane SHS':         'SHS',
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def parse_time(t: str) -> float:
    m = re.match(r'^(\d+):(\d+\.\d+)$', t)
    if not m:
        return float('nan')
    return int(m.group(1)) * 60 + float(m.group(2))


# ── Load & filter data ────────────────────────────────────────────────────────

base = Path(__file__).parent

with open(base / 'data' / 'results.csv', encoding='utf-8') as f:
    all_rows = list(csv.DictReader(f))

rows = [
    r for r in all_rows
    if r['event']    == EVENT
    and r['division'] in DIVISIONS
    and r['distance'] == DISTANCE
    and r['status']   == 'Finished'
    and not any(sub in r['regatta'] for sub in EXCLUDE_REGATTAS)
]

for r in rows:
    r['secs'] = parse_time(r['time'])

rows = [
    r for r in rows
    if not any(sub in r['regatta'] and int(r['race_number']) == rn
               for sub, rn in EXCLUDE_RACES)
]

# Remove outliers
group_secs = defaultdict(list)
for r in rows:
    group_secs[(r['regatta'], r['event'], r['division'], r['distance'])].append(r['secs'])
group_median = {k: float(np.median(v)) for k, v in group_secs.items()}
rows = [
    r for r in rows
    if r['secs'] <= group_median[(r['regatta'], r['event'], r['division'], r['distance'])]
                   * OUTLIER_THRESHOLD
]

# ── Find the "top race" per (regatta, division) — highest-numbered final ──────

top_race: dict[tuple, int] = {}
for r in rows:
    if r['place'] == '1':
        key = (r['regatta'], r['division'])
        rn  = int(r['race_number'])
        if key not in top_race or rn > top_race[key]:
            top_race[key] = rn

# ── Build rank table: rank_data[(regatta, division)][school] = place ──────────

rank_data: dict[tuple, dict[str, int]] = defaultdict(dict)
for r in rows:
    key = (r['regatta'], r['division'])
    rn  = top_race.get(key, -1)
    if int(r['race_number']) == rn and r['place']:
        try:
            rank_data[key][r['school']] = int(r['place'])
        except ValueError:
            pass

# ── Chronological regatta order ───────────────────────────────────────────────

regattas_ordered = sorted(
    set(r['regatta'] for r in rows),
    key=lambda reg: next(r['date'] for r in rows if r['regatta'] == reg)
)

# Short x-axis labels
def short_label(name: str) -> str:
    name = re.sub(r'^2026\s+', '', name)
    name = re.sub(r'\s*(Regatta|Results)$', '', name, flags=re.I)
    # Abbreviate common words
    name = name.replace('Anglican Church Grammar School', 'ACGS')
    name = name.replace('Brisbane Boys College', 'BBC')
    name = name.replace('Brisbane Grammar', 'BGS')
    name = name.replace('Gregory Terrace', 'GT')
    name = name.replace('Head of River', 'HoR')
    return name

reg_labels = [short_label(r) for r in regattas_ordered]
n_reg = len(regattas_ordered)
all_schools = sorted(SCHOOL_COLOURS)

# ── Plot ──────────────────────────────────────────────────────────────────────

n_div   = len(DIVISIONS)
fig_w   = max(7, n_reg * 1.4 + 2.5)
fig_h   = n_div * 2.2 + 1.5

fig, axes = plt.subplots(
    n_div, 1,
    figsize=(fig_w, fig_h),
    sharex=True
)
if n_div == 1:
    axes = [axes]

xs_all = list(range(n_reg))

for ax, div in zip(axes, DIVISIONS):
    # Max rank seen in this division (for y-axis)
    max_rank = max(
        (max(d.values()) for (reg, dv), d in rank_data.items() if dv == div),
        default=7
    )

    for school in all_schools:
        colour = SCHOOL_COLOURS[school]
        xs, ys = [], []

        for i, reg in enumerate(regattas_ordered):
            rank = rank_data.get((reg, div), {}).get(school)
            if rank is not None:
                xs.append(i)
                ys.append(rank)
            else:
                # gap — flush current segment then reset
                if xs:
                    ax.plot(xs, ys, color=colour, linewidth=2,
                            alpha=0.85, zorder=2, solid_capstyle='round')
                    ax.scatter(xs, ys, color=colour, s=55,
                               zorder=3, linewidths=0.5, edgecolors='white')
                xs, ys = [], []

        if xs:
            ax.plot(xs, ys, color=colour, linewidth=2,
                    alpha=0.85, zorder=2, solid_capstyle='round')
            ax.scatter(xs, ys, color=colour, s=55,
                       zorder=3, linewidths=0.5, edgecolors='white')
            # Label at rightmost point
            ax.text(xs[-1] + 0.12, ys[-1], SCHOOL_CODES.get(school, school),
                    fontsize=6.5, va='center', color=colour, fontweight='bold')

    ax.set_title(f'Division {div}', fontsize=9, fontweight='bold',
                 loc='left', pad=3)
    ax.set_ylim(max_rank + 0.6, 0.4)   # inverted: 1st at top
    ax.set_yticks(range(1, max_rank + 1))
    ax.set_yticklabels([f'{i}{"st" if i==1 else "nd" if i==2 else "rd" if i==3 else "th"}'
                         for i in range(1, max_rank + 1)], fontsize=7)
    ax.set_xlim(-0.5, n_reg - 0.3)
    ax.grid(axis='y', linestyle='--', linewidth=0.5, alpha=0.4)
    ax.grid(axis='x', linestyle=':', linewidth=0.4, alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)

# X-axis labels on bottom subplot only (sharex)
axes[-1].set_xticks(xs_all)
axes[-1].set_xticklabels(reg_labels, rotation=35, ha='right', fontsize=8)

# ── Legend ────────────────────────────────────────────────────────────────────

handles = [
    mlines.Line2D([], [], color=SCHOOL_COLOURS[s], linewidth=2,
                  marker='o', markersize=5, label=s)
    for s in all_schools
]
fig.legend(
    handles=handles,
    loc='lower center',
    ncol=len(all_schools),
    fontsize=8,
    framealpha=0.9,
    bbox_to_anchor=(0.5, 0)
)

# ── Title & save ──────────────────────────────────────────────────────────────

fig.suptitle(
    f'{EVENT}  |  Place by Division  |  {DISTANCE}',
    fontsize=11, fontweight='bold'
)
fig.tight_layout(rect=[0, 0.04, 1, 1])

out_dir  = base / 'data' / 'charts'
out_dir.mkdir(parents=True, exist_ok=True)
out_file = out_dir / f'bump_{EVENT[:25].replace(" ", "_")}_{DISTANCE}.png'
fig.savefig(out_file, dpi=150, bbox_inches='tight')
print(f'Saved -> {out_file}')
plt.close()
