"""
Parse rowing regatta results PDFs from rowingmanager.com into a structured DataFrame.

Usage:
    Place PDF files in the data/pdfs/ directory, then run:
        python parse_results.py

Output:
    data/results.csv  — all parsed results combined
"""

import re
import csv
from pathlib import Path
from typing import Optional
import pdfplumber


# ── Regex patterns ────────────────────────────────────────────────────────────

RE_EVENT   = re.compile(r'^Event\s+\d+\s*:\s*(.+)$')
RE_RACE    = re.compile(r'^Race\s+(\d+)\s+(.+)$')
RE_HEADER  = re.compile(r'^Place\s+Crew\s+Lane\s+(\d+m)\s+Margins', re.IGNORECASE)
RE_RESULT  = re.compile(
    r'^(\d+)\s+'                            # place
    r'(\d+\.\d+)\s+'                        # crew_id  e.g. 01.04
    r'(.+?)\s*'                             # school + number  e.g. "Brisbane Grammar 13"
    r'\(([^)]+)\)\s*'                       # athletes  e.g. "Smith,Jones,c:Cox"
    r'(\d+)\s+'                             # lane
    r'(\d+:\d+\.\d+)\s+'                    # time
    r'([\d.]+)\s+'                          # margin
    r'\+([\d.]+)$'                          # cumulative margin
)
RE_DNS     = re.compile(
    r'^(\d+\.\d+)\s+'                       # crew_id
    r'(.+?)\s*'                             # school
    r'\(([^)]+)\)\s+'                       # athletes
    r'(\d+)\s+'                             # lane
    r'(DID NOT START|SCRATCHED|DNS|DNF|DSQ|DISQ)'
)
RE_SCHOOL_NUM = re.compile(r'^(.+?)\s+(\d+)$')   # e.g. "Brisbane Grammar 13"
RE_DIVISION   = re.compile(r'^(.+?)\s+Division\s+(\d+)$', re.IGNORECASE)
RE_HEAT_FINAL = re.compile(
    r'^(.+?)\s+(?:Heat\s+\d+|[A-G]\s+(?:Final|Semi(?:final)?))$', re.IGNORECASE
)


def split_school(raw: str) -> tuple[str, Optional[str]]:
    """Split 'Brisbane Grammar 13' into ('Brisbane Grammar', '13')."""
    m = RE_SCHOOL_NUM.match(raw.strip())
    if m:
        return m.group(1), m.group(2)
    return raw.strip(), None


def split_division(event: str) -> tuple[str, Optional[str]]:
    """Strip trailing race-stage suffix from an event description.

    Returns (clean_event_name, division_or_None).
      'Schoolboys Year 8 Quad Scull (Coxed) Division 9' -> ('...', '9')
      'Schoolboys Year 9 Quad Scull (Coxed) Heat 5'     -> ('...', None)
      'Schoolboys Year 9 Quad Scull (Coxed) A Final'    -> ('...', None)
    """
    m = RE_DIVISION.match(event.strip())
    if m:
        return m.group(1), m.group(2)
    m = RE_HEAT_FINAL.match(event.strip())
    if m:
        return m.group(1), None
    return event.strip(), None


def _filename_to_name(filename: str) -> str:
    """Derive a readable regatta name from a PDF filename.
    e.g. '2026_Brisbane_Boys_College_Regatta_Results.pdf'
         -> '2026 Brisbane Boys College Regatta'
    """
    stem = Path(filename).stem                      # strip .pdf
    stem = re.sub(r'_?Results?$', '', stem, flags=re.IGNORECASE)
    return stem.replace('_', ' ').strip()


def _extract_issued_date(text: str) -> str:
    """Pull the date from an 'Issued : DD/MM/YY ...' line."""
    m = re.search(r'Issued\s*:\s*(\d+/\d+/\d+)', text)
    return m.group(1) if m else ''


def normalise_date(raw: str) -> str:
    """Normalise various date formats to YYYY-MM-DD.

    Handles:
      'Saturday, 28 February 2026'  -> '2026-02-28'
      '28 February 2026'            -> '2026-02-28'
      '31/1/26'                     -> '2026-01-31'
      '31/1/2026'                   -> '2026-01-31'
    """
    from datetime import datetime
    raw = raw.strip()
    for fmt in ('%A, %d %B %Y', '%d %B %Y'):
        try:
            return datetime.strptime(raw, fmt).strftime('%Y-%m-%d')
        except ValueError:
            pass
    # DD/MM/YY or DD/MM/YYYY
    m = re.match(r'^(\d{1,2})/(\d{1,2})/(\d{2,4})$', raw)
    if m:
        day, month, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if year < 100:
            year += 2000
        return f'{year:04d}-{month:02d}-{day:02d}'
    return raw     # return as-is if nothing matched


def is_title_page(text: str) -> bool:
    """Return True if the page is a cover page (no race data)."""
    first = (text.strip().splitlines() or [''])[0]
    return not (first.startswith('Issued') or
                RE_EVENT.match(first) or
                RE_RACE.match(first))


def extract_title_date(first_page_text: str) -> tuple[str, str]:
    """Extract regatta name and date from a proper title page."""
    lines = [l.strip() for l in first_page_text.splitlines() if l.strip()]
    name = lines[0] if lines else ''
    date = lines[1] if len(lines) > 1 else ''
    return name, date


def parse_result_line(line: str) -> Optional[dict]:
    """Parse a single result line. Returns a dict or None if not a result."""
    m = RE_RESULT.match(line.strip())
    if m:
        school_name, crew_num = split_school(m.group(3))
        return {
            'place':       int(m.group(1)),
            'crew_id':     m.group(2),
            'school':      school_name,
            'crew_number': crew_num,
            'athletes':    m.group(4).strip(),
            'lane':        int(m.group(5)),
            'time':        m.group(6),
            'margin':      float(m.group(7)),
            'cum_margin':  float(m.group(8)),
            'status':      'Finished',
        }
    m = RE_DNS.match(line.strip())
    if m:
        school_name, crew_num = split_school(m.group(2))
        return {
            'place':       None,
            'crew_id':     m.group(1),
            'school':      school_name,
            'crew_number': crew_num,
            'athletes':    m.group(3).strip(),
            'lane':        int(m.group(4)),
            'time':        None,
            'margin':      None,
            'cum_margin':  None,
            'status':      m.group(5),
        }
    return None


def parse_pdf(path: Path) -> list[dict]:
    """Parse a single PDF and return a list of result rows."""
    rows = []

    with pdfplumber.open(path) as pdf:
        first_text = pdf.pages[0].extract_text() or ''

        if is_title_page(first_text):
            regatta_name, regatta_date = extract_title_date(first_text)
            pages = pdf.pages[1:]           # title page carries no results
        else:
            regatta_name = _filename_to_name(path.name)
            regatta_date = _extract_issued_date(first_text)
            pages = pdf.pages               # results start on page 1

        regatta_date = normalise_date(regatta_date)

        current_event       = ''
        current_division    = None
        current_race        = ''
        current_race_number = None
        current_distance    = None
        in_results          = False
        has_event_headings  = False   # True once we see any "Event N :" line

        for page in pages:
            text = page.extract_text() or ''
            for line in text.splitlines():
                line = line.strip()
                if not line or line.startswith('Issued') or line.startswith('- Page'):
                    continue

                # Event heading  (e.g. "Event 1 : Schoolboys Year 8 ...")
                m = RE_EVENT.match(line)
                if m:
                    has_event_headings = True
                    current_event, current_division = split_division(m.group(1))
                    in_results = False
                    continue

                # Race heading  (e.g. "Race 1 Schoolboys Year 9 ... Division 1")
                m = RE_RACE.match(line)
                if m:
                    current_race_number = int(m.group(1))
                    current_race = m.group(2).strip()
                    # PDFs without Event headings embed the event name in the
                    # Race heading — extract it here as a fallback.
                    if not has_event_headings:
                        current_event, current_division = split_division(current_race)
                    in_results = False
                    continue

                # Column header row — results follow
                m = RE_HEADER.match(line)
                if m:
                    current_distance = m.group(1)
                    in_results = True
                    continue

                if in_results:
                    row = parse_result_line(line)
                    if row:
                        # PDFs without Event headings use the crew number suffix
                        # as the authoritative division (e.g. "ACGS 12" -> div 12).
                        # Race headings like "Division 1" or "Division 11 Division 1"
                        # are program-order labels, not crew divisions, so ignore them.
                        if not has_event_headings:
                            division = row['crew_number']
                        else:
                            division = current_division
                        row.update({
                            'regatta':   regatta_name,
                            'date':      regatta_date,
                            'event':     current_event,
                            'division':  division,
                            'race':        current_race,
                            'race_number': current_race_number,
                            'distance':    current_distance,
                            'file':      path.name,
                        })
                        rows.append(row)

    # Finals carry the final-tier's division label (e.g. "Division 1 B Final")
    # rather than the crew's actual division.  Fix by propagating the division
    # from each crew's earliest race (a heat) to all later races.
    earliest: dict[tuple, tuple] = {}   # key -> (race_number, division)
    for r in rows:
        key = (r['event'], ','.join(sorted(r['athletes'].split(','))))
        rn = r['race_number'] or 0
        if key not in earliest or rn < earliest[key][0]:
            earliest[key] = (rn, r['division'])
    for r in rows:
        key = (r['event'], ','.join(sorted(r['athletes'].split(','))))
        r['division'] = earliest[key][1]

    return rows


def parse_all(pdf_dir: Path) -> list[dict]:
    """Parse all PDFs in a directory."""
    all_rows = []
    pdfs = sorted(pdf_dir.glob('*.pdf'))
    if not pdfs:
        print(f'No PDFs found in {pdf_dir}')
        return []

    for pdf_path in pdfs:
        print(f'Parsing {pdf_path.name} ...', end=' ')
        rows = parse_pdf(pdf_path)
        print(f'{len(rows)} results')
        all_rows.extend(rows)

    return all_rows


def save_csv(rows: list[dict], out_path: Path) -> None:
    if not rows:
        print('No results to save.')
        return

    fieldnames = ['regatta', 'date', 'event', 'division', 'race', 'race_number',
                  'distance', 'place', 'school', 'crew_number', 'crew_id',
                  'athletes', 'lane', 'time', 'margin', 'cum_margin',
                  'status', 'file']

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f'\nSaved {len(rows)} rows -> {out_path}')


if __name__ == '__main__':
    base     = Path(__file__).parent
    pdf_dir  = base / 'data' / 'pdfs'
    out_path = base / 'data' / 'results.csv'

    rows = parse_all(pdf_dir)
    save_csv(rows, out_path)
