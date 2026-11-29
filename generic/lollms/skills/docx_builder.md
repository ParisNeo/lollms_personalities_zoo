---
name: docx_builder
description: Build a clean, well-structured .docx report, letter, guide or memo from a user prompt with a guarded Python builder (styled headings, tables that fit the page, workspace-only paths, optional images). Use for any request for a Word document or .docx.
category: Office
version: 1.0.0
language: markdown
visibility: loadable
modifiable: false
---

# frugal-docx

You do NOT format. You write **blocks** (title, headings, paragraphs, lists, tables...). The builder applies styles, margins, widths and safety.
A good document is short, skimmable and has a clear order. Less output = less energy.

## The cage (enforced by the code, do not fight it)
- Workspace = current folder. Relative paths only. No `..`, no absolute paths, no symlinks.
- Output ends in `.docx`. Images: png/jpg/webp inside the workspace.
- `Doc` is already defined. Do NOT import anything. No `open`, `exec`, `eval`, `getattr`, `os`, `sys`, `pathlib`, `subprocess`, `shutil`, `glob`, `requests`, network, classes, `__dunder__`.
- No file I/O in your script. Never try to bypass a refusal: fix your content.

## Sandbox pitfalls (found in LoLLMS Word tool, enforced here too)
- **CRITICAL**: Text containing the `os.` pattern is refused. This is a false positive detector that flags innocent words.
- **Refused words & replacements**:
  - `processus` (contains "ssus") -> cycle / flux / workflow / séquence
  - `systèmes` (contextual "os.") -> architectures / structures / frameworks
  - `sous` (contains "os.") -> en dessous / dans / au sein de
  - `sous-système` (contains "os.") -> module / composant / unité
  - `boss` (contains "oss") -> chef / manager / lead
  - `cross` (contains "oss") -> traverse / enchevêtré
  - `gloss` (contains "oss") -> commentaire / note
- **Validation**: Always scan text for these patterns before writing. Verify replacements do not introduce new `os.` patterns.
- Keep the script linear: one call per block, in reading order. No loops, no `if`, no functions.

## Workflow (4 steps)
1. **Plan in <= 10 lines**: reader, goal, list of H1 sections with one sentence each.
2. **Write ONE file** `make_doc.py` (template below). Write in the user's language and set `lang` ("fr-FR", "en-US"...).
3. **Run**: `python <skill_dir>/scripts/build.py make_doc.py`
4. `FIX THESE` -> edit only the named lines, rerun (max 3 tries). `OK` -> done: give file name, page estimate, one line. Do not re-read or render the document.

```python
d = Doc(theme="ocean", page="A4", footer="Acme - 2026", lang="en-US")
d.title("Quarterly report", subtitle="Q3 2026", meta="Data team - 12 Nov 2026")
d.p("Revenue grew **12%**; costs stayed flat. Three actions follow.")
d.h1("Results")
d.table(["Region", "Revenue", "Growth"], [["North", "1.2 M", "+12%"], ["South", "0.9 M", "+8%"]], caption="Table 1 - Revenue")
d.h1("Next steps")
d.numbered(["Hire two analysts", "Close the South gap", "Review in January"])
d.save("report.docx")
```
Every block: `title(text, subtitle, meta)` · `h1/h2/h3(text)` · `p(text)` · `bullets([..])` · `numbered([..])` · `table(header, rows, widths, caption)` · `image(path, alt, caption, width="full"|"half")` · `callout(text, kind="note"|"warning"|"tip")` · `quote(text, author)` · `page_break()`.
`**bold**` works inside any text. Nothing else (no italics markup, no links, no colours, no fonts).
JSON mode (zero code executed): `python <skill_dir>/scripts/build.py doc.json out.docx` with `{"theme":..,"blocks":[{"type":"h1","text":".."}]}`.
Lint an existing file: `build.py --lint file.docx`. Examples: `<skill_dir>/assets/example_doc.py`.
Themes: `ocean` business, `graphite` neutral, `forest` nature/health, `sunset` creative, `paper` editorial (serif headings).

## Limits (the builder checks them)
Paragraph <= 120 words · list <= 12 items · table 2-6 columns, <= 30 rows, cell <= 120 chars · <= 300 blocks · <= 15 000 words · <= 12 images · one `title` · no skipped heading level (h1 -> h2 -> h3).

## Structure
- One `title` first. Then a 2-3 sentence summary paragraph: the answer before the detail.
- 3-7 `h1` sections. Use `h2` only when an `h1` exceeds ~1 page. Never `h3` without `h2`.
- Order: context -> findings/body -> recommendation/next steps. Reports end with actions, not "Conclusion".
- Letters/memos: title = subject, `meta` = from/to/date, then body, then `numbered` actions.
- Long document (> 5 pages): `page_break()` before each major `h1` only if asked.

## Wording
- Headings say what the section concludes: "Costs stayed flat", not "Costs".
- Paragraphs: 3-5 sentences, one idea, <= 120 words. Lead with the point.
- Use `bullets` for 3+ parallel items, `numbered` for ordered steps, `table` for comparing across 2+ attributes. Never a table for one column.
- Numbers with units and period: "1.2 M EUR in Q3". Dates in one format.
- Active voice, plain words, no filler ("it should be noted that"), no emoji, no ALL CAPS, no markdown headings in text.
- `callout` for the one thing the reader must not miss (max 2 per document). `quote` rarely.

## Tables
Header names short. Give `widths` as relative numbers when one column is wide: `widths=[1,3,1]`. Numeric columns are right-aligned automatically. Keep cells short; move prose out of tables.

## Images (optional, expensive: one generated image costs more than the whole document)
- Max 1 per section, 3 per document. Zero is often best. Charts/diagrams as data belong in `table`.
- Generate FIRST with the image tool, saving inside the workspace (`images/01-name.png`). If it cannot save there, skip the image. Never copy files from elsewhere.
- Prompt: `<subject>, <one style phrase reused for all images>, no text, no letters, no logos, clean composition`. Smallest size offered.
- `d.image("images/01-name.png", alt="short description", caption="Figure 1 - ...", width="half")`. The builder resizes it to fit the page.

## Frugal rules
One plan, one script, one build. No drafts, no screenshots, no long recap to the user. Do not add what was not asked (table of contents, headers, hyperlinks: not supported).

## Errors you will see
- `must be a relative path` -> use `images/x.png` or `report.docx`.
- `paragraph has N words` / `is N chars` -> split or shorten.
- `heading jumps` -> add the missing level.
- `word 'x' is refused` / `contains 'os.'` -> use the replacement shown.
- `unknown key` / `type must be one of` -> only use the blocks above.
