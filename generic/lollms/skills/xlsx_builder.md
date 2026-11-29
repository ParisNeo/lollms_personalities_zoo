---
name: frugal-xlsx
description: Build a clean .xlsx workbook (styled tables, number formats, computed columns, totals, charts) from a user prompt or a CSV with a guarded Python builder (whitelisted formulas, workspace-only paths). Use for any request for a spreadsheet, table, tracker, budget or .xlsx.
modifiable: false
---

# frugal-xlsx

You do NOT style cells or write loops. You give **data + intent**. The builder does header style, widths, formats, freeze panes, filters, totals, charts and safety.
Less output = less energy: never retype data that already sits in a CSV.

## The cage (enforced by the code, do not fight it)
- Workspace = current folder. Relative paths only. No `..`, no absolute paths, no symlinks.
- Output ends in `.xlsx`. Input data: inline lists or a `.csv` in the workspace.
- `Xlsx` is already defined. Do NOT import anything. No `open`, `exec`, `eval`, `getattr`, `os`, `sys`, `pathlib`, `subprocess`, `shutil`, `glob`, `requests`, network, classes, `__dunder__`.
- No file I/O in your script (no `open`, no pandas read): pass data inline or with `csv="data.csv"`.
- Formulas are whitelisted: SUM AVERAGE MIN MAX COUNT COUNTA IF ROUND ROUNDUP ROUNDDOWN ABS SUMIF COUNTIF AVERAGEIF IFERROR AND OR NOT MEDIAN SUMPRODUCT. English names, comma separators. No external links, no HYPERLINK, no other functions.
- Text from a CSV is always stored as text, never as a formula.

## Sandbox pitfalls (found in LoLLMS Excel tool)
- Keep the script simple and linear: one `x.sheet(...)` per sheet, then `x.save(...)`. No loops, no `if`, no functions.
- Pass tabular data inline (list of lists or list of dicts) or via `csv=`.
- **Text "os." false positives**: The sandbox blocks text containing the pattern `os.`. This triggers on innocent words like `processus` (proce-**ssus**), `systèmes` (sys-**tèmes**), `sous` (**sous**), `boss` (b-**oss**), `cross` (cr-**oss**).
  - **Fix**: Replace these words in headers, titles, or data.
    - `processus` → `cycle`, `flux`, `workflow`
    - `systèmes` → `architectures`, `structures`
    - `sous` → `en dessous`, `dans`, `au sein de`
    - `boss` → `chef`, `manager`, `lead`
    - `cross` → `traverse`, `enchevêtré`
- **No file I/O**: Do not use `open()`, `pandas.read_csv()`, or any file reading. Pass data inline or use the `csv=` parameter (which handles the reading safely).
- **Relative paths only**: Output and input paths must be relative to the workspace. No absolute paths (`C:\...`, `/home/...`) or `..`.
- **Blocked imports**: Do not import `os`, `sys`, `pathlib`, `subprocess`, `shutil`, `glob`, `requests`. Only `Xlsx` is pre-defined and allowed.

## Workflow (4 steps)
1. **Plan in <= 8 lines**: sheets, columns of each (name, type), which totals, which chart.
2. **Write ONE file** `make_sheet.py`.
3. **Run**: `python <skill_dir>/scripts/build.py make_sheet.py`
4. `FIX THESE` -> edit only the named lines, rerun (max 3 tries). `OK` -> done: file name + one line. Do not open or render the file.

```python
x = Xlsx(theme="forest")
x.sheet("Sales",
        title="Sales by region - 2026",
        header=["Region", "Units", "Price", "Cost"],
        rows=[["North", 1200, 9.5, 6.1], ["South", 980, 9.5, 6.4], ["East", 1530, 9.0, 5.8]],
        computed={"Revenue": "={Units}*{Price}", "Margin": "={Revenue}-{Units}*{Cost}"},
        formats={"Price": "eur", "Cost": "eur", "Revenue": "eur", "Margin": "eur"},
        totals=["Units", "Revenue", "Margin"],
        chart={"type": "bar", "x": "Region", "y": ["Revenue", "Margin"], "title": "Revenue and margin"})
x.save("sales.xlsx")
```
`x.sheet(name, header, rows, csv, title, formats, computed, totals, chart)`. Rows can also be a list of dicts (header is then optional).
JSON mode (zero code executed): `python <skill_dir>/scripts/build.py book.json out.xlsx` with `{"theme":..,"sheets":[{"name":..,"header":[..],"rows":[[..]]}]}`.
Lint: `build.py --lint file.xlsx`. Example: `<skill_dir>/assets/example_sheet.py`.
Themes: `ocean`, `graphite`, `forest`, `sunset`, `paper`.

## How to use the options
- **computed**: a column of formulas without a loop. `{Column name}` stands for that column in the same row: `{"Revenue": "={Units}*{Price}"}`. Computed columns come after the header columns and can use earlier ones.
- **totals**: names of columns to sum; adds a bold "Total" row. Never write totals by hand.
- **formats**: `int` `dec` `pct` `eur` `usd` `date` `text`. `pct` expects fractions (0.12 = 12%). `date` expects "YYYY-MM-DD".
- **title**: optional bold line above the table.
- **csv**: `csv="data.csv"` (first row = header, dot decimals, up to 5000 rows). Inline `rows` are for <= 2000 rows.
- Cross-sheet reference: `=Sales!E8` (sheet name must exist). The total row sits right after the last data row; with a `title`, the header is row 3 and data starts at row 4.

## Data hygiene (this is what makes a sheet useful)
- One table per sheet. Header on top, unique names, units in the name: "Price (EUR)".
- One type per column. Numbers are numbers (`1200`, not `"1 200 EUR"`); put the unit in the header or in `formats`.
- No merged cells, no blank rows, no notes inside the table.
- Dates as "YYYY-MM-DD". Percentages as fractions with `pct`.
- <= 12 columns per sheet; split otherwise. Sheet names <= 31 chars, no `[]:*?/\`.
- Sort rows the way the reader scans them (largest first, or chronological).

## Charts
- Max 1 per sheet. `bar` to compare categories, `line` for time, `pie` only for <= 5 parts that sum to a whole (one `y` column).
- `x` = category/date column, `y` = 1-4 numeric columns. Give a title that states the message.
- Do not chart a column of IDs or text.

## Wording
Short headers (1-3 words). Sheet and column names in the user's language. No emoji, no ALL CAPS.

## Frugal rules
One plan, one script, one build. No re-reading, no screenshots. Do not add sheets, charts or columns that were not asked for. Formulas calculate when the file is opened in Excel or LibreOffice (some previewers show blanks): if the user needs plain values everywhere, write numbers instead of formulas.

## Errors you will see
- `must be a relative path` -> `data.csv`, `sales.xlsx`.
- `row N needs exactly M cells` -> fix that row.
- `function X is not allowed` / `forbidden characters` -> use a whitelisted function, no external refs.
- `not a column` -> `{Name}` must match a header or earlier computed name.
- `contains 'os.'` -> reword or drop the period.
- `unknown key` -> only the options listed above.
