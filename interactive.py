"""
Interactive HTML visualisation using Plotly.

Produces a dropdown to select event/distance and two tabs:
  1. Time  — actual times across regattas per division  (default)
  2. Rank  — bump chart of rank across regattas per division

Usage:
    python interactive.py
Output: data/charts/interactive.html
"""

import csv
import re
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Global filters ─────────────────────────────────────────────────────────────

# Events to skip entirely
EXCLUDE_EVENTS = [
    'Schoolboys Para 3 Single Scull',
]

# Races to exclude: (regatta substring, race_number)
EXCLUDE_RACES = [
    ('Gregory Terrace', 29),
]

# Drop divisions seen in fewer than this many regattas
MIN_REGATTAS_PER_DIVISION = 2

OUTLIER_THRESHOLD = 1.5

# ── School styling ────────────────────────────────────────────────────────────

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


def fmt_seconds(s: float) -> str:
    mins = int(s) // 60
    secs = s - mins * 60
    return f'{mins}:{secs:05.2f}'


def short_regatta(name: str) -> str:
    name = re.sub(r'^2026\s+', '', name)
    name = re.sub(r'\s*(Regatta|Results)$', '', name, flags=re.I)
    name = name.replace('Anglican Church Grammar School', 'ACGS')
    name = name.replace('Brisbane Boys College', 'BBC')
    name = name.replace('Brisbane Grammar', 'BGS')
    name = name.replace('Gregory Terrace', 'GT')
    name = name.replace('Head of the River', 'HoR')
    return name


def event_label(event: str, distance: str) -> str:
    """Human-readable dropdown label for an event/distance combo."""
    name = re.sub(r'^Schoolboys\s+', '', event)
    name = re.sub(r'\s*\(Coxed\)', ' (Coxed)', name)
    return f'{name} – {distance}'


def event_key(event: str, distance: str) -> str:
    return re.sub(r'[^a-z0-9]+', '_', f'{event}_{distance}'.lower()).strip('_')


# ── Load data ─────────────────────────────────────────────────────────────────

base = Path(__file__).parent

with open(base / 'data' / 'results.csv', encoding='utf-8') as f:
    all_rows = list(csv.DictReader(f))

for r in all_rows:
    r['secs'] = parse_time(r['time'])

# ── Build per-event figures ───────────────────────────────────────────────────

def build_figures(event: str, distance: str) -> tuple[go.Figure, go.Figure]:
    """Return (time_fig, bump_fig) for one event/distance combo."""

    rows = [
        r for r in all_rows
        if r['event']    == event
        and r['distance'] == distance
        and r['status']   == 'Finished'
        and not any(sub in r['regatta'] and int(r['race_number']) == rn
                    for sub, rn in EXCLUDE_RACES)
    ]

    if not rows:
        return None, None

    # Outlier removal
    group_secs = defaultdict(list)
    for r in rows:
        group_secs[(r['regatta'], r['division'])].append(r['secs'])
    group_median = {k: float(np.median(v)) for k, v in group_secs.items()}
    rows = [
        r for r in rows
        if r['secs'] <= group_median[(r['regatta'], r['division'])] * OUTLIER_THRESHOLD
    ]

    # Top race per (regatta, division)
    top_race: dict[tuple, int] = {}
    for r in rows:
        if r['place'] == '1':
            key = (r['regatta'], r['division'])
            rn  = int(r['race_number'])
            if key not in top_race or rn > top_race[key]:
                top_race[key] = rn

    # rank_data[(regatta, division)][school] = {place, time, race, athletes}
    rank_data: dict[tuple, dict] = defaultdict(dict)
    for r in rows:
        key = (r['regatta'], r['division'])
        rn  = top_race.get(key, -1)
        if int(r['race_number']) == rn and r['place']:
            try:
                rank_data[key][r['school']] = {
                    'place':    int(r['place']),
                    'secs':     r['secs'],
                    'time':     r['time'],
                    'race':     r['race'],
                    'athletes': r['athletes'],
                }
            except ValueError:
                pass

    # Chronological regatta order
    regattas_ordered = sorted(
        set(r['regatta'] for r in rows),
        key=lambda reg: next(r['date'] for r in rows if r['regatta'] == reg)
    )
    reg_dates  = {reg: next(r['date'] for r in rows if r['regatta'] == reg)
                  for reg in regattas_ordered}
    reg_labels = [short_regatta(r) for r in regattas_ordered]

    # Divisions seen in >= MIN_REGATTAS_PER_DIVISION regattas
    div_reg_count: dict[str, set] = defaultdict(set)
    for (reg, div) in rank_data:
        div_reg_count[div].add(reg)
    divisions = sorted(
        (d for d, regs in div_reg_count.items() if len(regs) >= MIN_REGATTAS_PER_DIVISION),
        key=lambda d: int(d) if d.isdigit() else 99
    )

    if not divisions:
        return None, None

    all_schools = sorted(SCHOOL_COLOURS)
    n_div = len(divisions)
    title_base = f'{event}  ·  {distance}'

    def _traces(use_time: bool):
        """Yield (trace, row_idx) pairs for time or rank view."""
        seen: set[str] = set()
        for row_idx, div in enumerate(divisions, start=1):
            for school in all_schools:
                colour   = SCHOOL_COLOURS[school]
                show_leg = school not in seen
                seen.add(school)

                xs, ys, texts = [], [], []
                for i, reg in enumerate(regattas_ordered):
                    entry = rank_data.get((reg, div), {}).get(school)
                    if entry:
                        xs.append(reg_labels[i])
                        ys.append(entry['secs'] if use_time else entry['place'])
                        texts.append(
                            f'<b>{school}</b><br>'
                            f'Div {div} · {short_regatta(reg)} ({reg_dates[reg]})<br>'
                            f'Place: {entry["place"]}<br>'
                            f'Time: {entry["time"]}<br>'
                            f'<i>{entry["athletes"]}</i>'
                        )

                if not xs:
                    continue

                yield go.Scatter(
                    x=xs, y=ys,
                    mode='lines+markers',
                    name=school,
                    legendgroup=school,
                    showlegend=show_leg,
                    line=dict(color=colour, width=2.5),
                    marker=dict(color=colour, size=9,
                                line=dict(color='white', width=1.5)),
                    hovertemplate='%{customdata}<extra></extra>',
                    customdata=texts,
                ), row_idx

    def _make_fig(use_time: bool) -> go.Figure:
        fig = make_subplots(
            rows=n_div, cols=1,
            shared_xaxes=True,
            subplot_titles=[f'Division {d}' for d in divisions],
            vertical_spacing=0.04,
        )

        for trace, row_idx in _traces(use_time):
            fig.add_trace(trace, row=row_idx, col=1)

        for row_idx, div in enumerate(divisions, start=1):
            if use_time:
                all_secs = [
                    rank_data[(reg, div)][s]['secs']
                    for reg in regattas_ordered
                    for s in rank_data.get((reg, div), {})
                ]
                if all_secs:
                    lo = min(all_secs) - 5
                    hi = max(all_secs) + 5
                    tick_vals = np.arange(np.ceil(lo / 10) * 10,
                                          np.floor(hi / 10) * 10 + 1, 10)
                    fig.update_yaxes(
                        range=[hi, lo],
                        tickvals=tick_vals.tolist(),
                        ticktext=[fmt_seconds(v) for v in tick_vals],
                        title_text='Time', title_font_size=10,
                        row=row_idx, col=1,
                    )
            else:
                max_rank = max(
                    (d[s]['place'] for (reg, dv), d in rank_data.items()
                     if dv == div for s in d),
                    default=7
                )
                fig.update_yaxes(
                    autorange='reversed',
                    tickvals=list(range(1, max_rank + 1)),
                    ticktext=[f'{i}{"st" if i==1 else "nd" if i==2 else "rd" if i==3 else "th"}'
                              for i in range(1, max_rank + 1)],
                    title_text='Place', title_font_size=10,
                    row=row_idx, col=1,
                )

        fig.update_xaxes(
            categoryorder='array', categoryarray=reg_labels,
            showticklabels=True, row=n_div, col=1,
        )
        fig.update_xaxes(
            categoryorder='array', categoryarray=reg_labels,
            showticklabels=False,
        )
        fig.update_layout(
            title=dict(
                text=f'{title_base}  ·  {"Time" if use_time else "Rank"} by Division',
                font_size=14,
            ),
            height=220 * n_div + 100,
            hovermode='closest',
            legend=dict(
                orientation='h',
                yanchor='bottom', y=-0.06,
                xanchor='center', x=0.5,
                font_size=11,
            ),
            margin=dict(t=60, b=80),
        )
        return fig

    return _make_fig(use_time=True), _make_fig(use_time=False)


# ── Discover all event/distance combos ───────────────────────────────────────

combos: list[tuple[str, str]] = sorted(
    set(
        (r['event'], r['distance'])
        for r in all_rows
        if r['status'] == 'Finished'
        and r['event'] not in EXCLUDE_EVENTS
    )
)

# Build and serialise figures
fig_data: dict[str, dict[str, str]] = {}   # key -> {'time': json, 'bump': json}

for event, distance in combos:
    key = event_key(event, distance)
    time_fig, bump_fig = build_figures(event, distance)
    if time_fig is None:
        continue
    fig_data[key] = {
        'time': time_fig.to_json(),
        'bump': bump_fig.to_json(),
        'label': event_label(event, distance),
    }
    print(f'Built: {event_label(event, distance)}')

options_html = '\n'.join(
    f'<option value="{k}">{v["label"]}</option>'
    for k, v in fig_data.items()
)

fig_data_js = json.dumps({k: {'time': v['time'], 'bump': v['bump']}
                           for k, v in fig_data.items()})
first_key = next(iter(fig_data))

# ── Write HTML ────────────────────────────────────────────────────────────────

html = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>Rowing Results</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    * {{ box-sizing: border-box; }}
    body  {{ font-family: sans-serif; margin: 0; background: #f5f5f5; }}

    .toolbar {{
      display: flex; align-items: center; gap: 16px;
      padding: 10px 16px;
      background: #fff;
      border-bottom: 2px solid #ddd;
      flex-wrap: wrap;
    }}
    .toolbar label {{ font-size: 14px; font-weight: bold; white-space: nowrap; }}
    .toolbar select {{
      font-size: 14px; padding: 5px 10px;
      border: 1px solid #ccc; border-radius: 5px;
      background: #fff; cursor: pointer;
      min-width: 280px;
    }}

    .tabs {{ display: flex; gap: 4px; padding: 10px 16px 0; background: #fff; }}
    .tab  {{
      padding: 7px 18px; cursor: pointer;
      border-radius: 6px 6px 0 0;
      border: 1px solid #ddd; border-bottom: none;
      background: #eee; font-size: 14px;
    }}
    .tab.active {{
      background: #fff; font-weight: bold;
      border-bottom: 2px solid #fff; margin-bottom: -2px;
    }}

    .panel {{ display: none; padding: 8px; }}
    .panel.active {{ display: block; }}
  </style>
</head>
<body>

  <div class="toolbar">
    <label for="event-select">Event:</label>
    <select id="event-select" onchange="switchEvent(this.value)">
      {options_html}
    </select>
  </div>

  <div class="tabs">
    <div class="tab active" id="tab-time" onclick="switchTab('time')">Time</div>
    <div class="tab"        id="tab-bump" onclick="switchTab('bump')">Rank (bump)</div>
  </div>

  <div id="panel-time" class="panel active"><div id="plot-time"></div></div>
  <div id="panel-bump" class="panel">        <div id="plot-bump"></div></div>

  <script>
    var allFigs   = {fig_data_js};
    var activeKey = "{first_key}";
    var activeTab = "time";

    function renderCurrent() {{
      var fig = JSON.parse(allFigs[activeKey][activeTab]);
      Plotly.react('plot-' + activeTab, fig.data, fig.layout, {{responsive: true}});
    }}

    function switchEvent(key) {{
      activeKey = key;
      renderCurrent();
    }}

    function switchTab(tab) {{
      // hide old
      document.getElementById('panel-' + activeTab).classList.remove('active');
      document.getElementById('tab-'   + activeTab).classList.remove('active');
      activeTab = tab;
      // show new
      document.getElementById('panel-' + activeTab).classList.add('active');
      document.getElementById('tab-'   + activeTab).classList.add('active');
      renderCurrent();
    }}

    // Initial render
    renderCurrent();
  </script>
</body>
</html>"""

out_dir  = base / 'data' / 'charts'
out_dir.mkdir(parents=True, exist_ok=True)
out_file = out_dir / 'interactive.html'
out_file.write_text(html, encoding='utf-8')
print(f'\nSaved -> {out_file}')

# Keep GitHub Pages copy in sync
docs_file = base / 'docs' / 'index.html'
docs_file.parent.mkdir(parents=True, exist_ok=True)
docs_file.write_text(html, encoding='utf-8')
print(f'Synced -> {docs_file}')
