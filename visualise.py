"""
Static rowing results visualiser.

Usage:
    python visualise.py

Adjust the FILTER constants below to change what is plotted.
Output is saved to data/charts/.
"""

import csv
import re
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# ── Filters ───────────────────────────────────────────────────────────────────

EVENT     = 'Schoolboys Year 9 Quad Scull (Coxed)'
DIVISIONS = ['5', '4', '3', '2', '1']   # first = focus division
DISTANCE  = '1000m'

# Regattas to exclude entirely (substring match)
EXCLUDE_REGATTAS = [
    # 'Brisbane Grammar',   # 1000m heats only; finals were 500m so not comparable
]

# Races to exclude entirely: (regatta substring, race_number)
EXCLUDE_RACES = [
    ('Gregory Terrace', 29),   # times nonsensical — exclude until further notice
]

# Set False when heats and finals were different distances (e.g. 500m finals
# after 1000m heats) — all dots will use a single neutral colour instead.
CLASSIFY_RACE_TYPE = False

# Drop any result whose time exceeds this multiple of the group median
# (groups by regatta + event + division + distance)
OUTLIER_THRESHOLD = 1.5

# ── Helpers ───────────────────────────────────────────────────────────────────

def parse_time(t: str) -> float:
    """Convert 'm:ss.dd' to total seconds."""
    m = re.match(r'^(\d+):(\d+\.\d+)$', t)
    if not m:
        return float('nan')
    return int(m.group(1)) * 60 + float(m.group(2))


def fmt_seconds(s: float, _pos=None) -> str:
    """Format seconds back to m:ss.s for axis labels."""
    mins = int(s) // 60
    secs = s - mins * 60
    return f'{mins}:{secs:04.1f}'


def classify_races(race_numbers: list[int]) -> dict[int, str]:
    """Label each race number as 'Heat' or 'Final' using the largest gap."""
    sorted_rns = sorted(set(race_numbers))
    if len(sorted_rns) <= 1:
        return {rn: 'Heat' for rn in sorted_rns}
    gaps      = [(sorted_rns[i+1] - sorted_rns[i], i)
                 for i in range(len(sorted_rns) - 1)]
    _, idx    = max(gaps)
    threshold = sorted_rns[idx]
    return {rn: ('Heat' if rn <= threshold else 'Final') for rn in sorted_rns}


# ── Load & filter data ────────────────────────────────────────────────────────

base     = Path(__file__).parent
csv_path = base / 'data' / 'results.csv'

with open(csv_path, encoding='utf-8') as f:
    all_rows = list(csv.DictReader(f))

rows = [
    r for r in all_rows
    if r['event']    == EVENT
    and r['division'] in DIVISIONS
    and r['distance'] == DISTANCE
    and r['status']   == 'Finished'
    and not any(sub in r['regatta'] for sub in EXCLUDE_REGATTAS)
]

if not rows:
    print(f'No data for: event={EVENT!r} divisions={DIVISIONS} distance={DISTANCE!r}')
    raise SystemExit(1)

for r in rows:
    r['secs'] = parse_time(r['time'])

# Remove explicitly excluded races
rows = [
    r for r in rows
    if not any(sub in r['regatta'] and int(r['race_number']) == rn
               for sub, rn in EXCLUDE_RACES)
]

# Remove outliers: time > OUTLIER_THRESHOLD × group median
group_secs = defaultdict(list)
for r in rows:
    group_secs[(r['regatta'], r['event'], r['division'], r['distance'])].append(r['secs'])

group_median = {k: float(np.median(v)) for k, v in group_secs.items()}

rows = [
    r for r in rows
    if r['secs'] <= group_median[(r['regatta'], r['event'], r['division'], r['distance'])]
                   * OUTLIER_THRESHOLD
]

# For each (regatta, event, division), the "1" label is shown only on the
# highest-numbered race that has a place=1 result — that is the best final.
top_race: dict[tuple, int] = {}
for r in rows:
    if r['place'] == '1':
        key = (r['regatta'], r['event'], r['division'])
        rn  = int(r['race_number'])
        if key not in top_race or rn > top_race[key]:
            top_race[key] = rn

# ── School order: by median time of the focus division ───────────────────────

focus_div    = DIVISIONS[0]
school_times = defaultdict(list)
for r in rows:
    if r['division'] == focus_div:
        school_times[r['school']].append(r['secs'])
for r in rows:                          # ensure every school appears
    if r['school'] not in school_times:
        school_times[r['school']].append(r['secs'])

schools_ordered = sorted(school_times, key=lambda s: np.median(school_times[s]))
school_y        = {s: i for i, s in enumerate(schools_ordered)}

# ── Division visual encoding ──────────────────────────────────────────────────

MARKER_STYLES = ['o', 's', '^', 'D', 'v', 'P', '*']
div_marker    = {d: MARKER_STYLES[i % len(MARKER_STYLES)] for i, d in enumerate(DIVISIONS)}
div_size      = {d: (60 if d == focus_div else 38) for d in DIVISIONS}

n_div      = len(DIVISIONS)
jitters    = np.linspace(-0.22, 0.22, n_div)
div_jitter = {d: jitters[i] for i, d in enumerate(DIVISIONS)}

# ── Race-type colours ─────────────────────────────────────────────────────────

TYPE_COLOUR = {'Heat': '#4C9BE8', 'Final': '#E8714C'}

# ── Regatta order: chronological ─────────────────────────────────────────────

regattas_ordered = sorted(
    set(r['regatta'] for r in rows),
    key=lambda reg: next(r['date'] for r in rows if r['regatta'] == reg)
)

# ── Plot ──────────────────────────────────────────────────────────────────────

n_reg = len(regattas_ordered)
n_sch = len(schools_ordered)
fig, axes = plt.subplots(
    1, n_reg,
    figsize=(5.5 * n_reg, max(3.5, n_sch * 0.5 + 1.5)),
    sharey=True
)
if n_reg == 1:
    axes = [axes]

for ax, regatta in zip(axes, regattas_ordered):
    reg_rows = [r for r in rows if r['regatta'] == regatta]

    # Classify race numbers as Heat or Final (skipped when CLASSIFY_RACE_TYPE=False)
    all_rns   = [int(r['race_number']) for r in reg_rows]
    race_type = classify_races(all_rns) if CLASSIFY_RACE_TYPE else {}

    for school in schools_ordered:
        base_y      = school_y[school]
        school_rows = [r for r in reg_rows if r['school'] == school]
        if not school_rows:
            continue

        for div in DIVISIONS:
            div_rows = [r for r in school_rows if r['division'] == div]
            if not div_rows:
                continue

            y      = base_y + div_jitter[div]
            marker = div_marker[div]
            size   = div_size[div]

            # Group by crew
            crews: dict[str, list] = defaultdict(list)
            for r in div_rows:
                crews[r['athletes']].append(r)

            for athletes, crew_rows in crews.items():
                crew_rows.sort(key=lambda r: int(r['race_number']))
                xs      = [r['secs'] for r in crew_rows]
                colours = [TYPE_COLOUR[race_type[int(r['race_number'])]]
                           if CLASSIFY_RACE_TYPE else '#4C9BE8'
                           for r in crew_rows]

                # Line connecting heat → final for the same crew
                if len(xs) > 1:
                    ax.plot(xs, [y] * len(xs),
                            color='#cccccc', linewidth=0.8, zorder=2)

                # Dots: shape = division, colour = race type
                for r, x, col in zip(crew_rows, xs, colours):
                    ax.scatter(x, y,
                               marker=marker, s=size, color=col,
                               zorder=3, linewidths=0.4, edgecolors='white')
                    key = (r['regatta'], r['event'], r['division'])
                    if r['place'] == '1' and int(r['race_number']) == top_race.get(key, -1):
                        ax.annotate('1', (x, y),
                                    xytext=(0, 5), textcoords='offset points',
                                    ha='center', va='bottom',
                                    fontsize=5.5, fontweight='bold',
                                    color='#333333')

    # ── Axes formatting ───────────────────────────────────────────────────────

    ax.set_yticks(range(n_sch))
    ax.set_yticklabels(schools_ordered, fontsize=9)
    ax.yaxis.set_tick_params(length=0)
    ax.set_ylim(-0.6, n_sch - 0.4)

    ax.grid(axis='x', linestyle='--', linewidth=0.5, alpha=0.5)
    ax.set_axisbelow(True)

    ax.xaxis.set_major_formatter(ticker.FuncFormatter(fmt_seconds))
    ax.xaxis.set_major_locator(ticker.MultipleLocator(10))
    plt.setp(ax.get_xticklabels(), fontsize=8, rotation=30, ha='right')

    date = next(r['date'] for r in reg_rows if r['regatta'] == regatta)
    ax.set_title(f'{regatta}\n{date}', fontsize=9, pad=6)
    ax.set_xlabel(f'Time ({DISTANCE})', fontsize=8)

    # ── Two legends ───────────────────────────────────────────────────────────

    if CLASSIFY_RACE_TYPE:
        type_handles = [
            plt.Line2D([0], [0], marker='o', color='w',
                       markerfacecolor=TYPE_COLOUR[t], markersize=7, label=t)
            for t in ('Heat', 'Final')
        ]
        leg1 = ax.legend(handles=type_handles, fontsize=7,
                         loc='upper right', framealpha=0.85,
                         title='Race type', title_fontsize=7)
        ax.add_artist(leg1)

    div_handles = [
        plt.Line2D([0], [0], marker=div_marker[d], color='w',
                   markerfacecolor='#555555',
                   markersize=(7 if d == focus_div else 5),
                   label=f'Div {d}{"  ◀" if d == focus_div else ""}')
        for d in DIVISIONS
    ]
    ax.legend(handles=div_handles, fontsize=7,
              loc='lower right', framealpha=0.85,
              title='Division', title_fontsize=7)

# ── Figure title & save ───────────────────────────────────────────────────────

div_label = f'Div {focus_div} vs {", ".join(DIVISIONS[1:])}'
fig.suptitle(
    f'{EVENT}  |  {div_label}  |  {DISTANCE}',
    fontsize=11, fontweight='bold', y=1.01
)
fig.tight_layout()

out_dir  = base / 'data' / 'charts'
out_dir.mkdir(parents=True, exist_ok=True)
slug     = f'divs{"_".join(DIVISIONS)}_{EVENT[:25].replace(" ", "_")}_{DISTANCE}'
out_file = out_dir / f'{slug}.png'
fig.savefig(out_file, dpi=150, bbox_inches='tight')
print(f'Saved -> {out_file}')
plt.close()
