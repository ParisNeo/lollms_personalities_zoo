---
name: pptx_builder
description: Build a clean, well-organised .pptx from a user prompt with a guarded Python builder (fixed layouts, auto text fitting, workspace-only paths, optional generated images). Use for any request for slides, a deck or a presentation.
category: General
version: 1.0.0
language: markdown
visibility: loadable
modifiable: false
---

# frugal-pptx

You do NOT draw slides. You write **content**. The builder does layout, fonts, colours, fitting and safety.
Good deck = few slides, one idea each, short words. Less output = less energy.

## The cage (enforced by the code, do not fight it)
- Workspace = current folder. Relative paths only. No `..`, no absolute paths, no symlinks.
- Output must end in `.pptx`. Images must be png/jpg/webp, inside the workspace.
- Scripts may contain only `from deckkit import Deck` and plain calls. No `import`, `open`, `exec`, `eval`, `getattr`, `os`, `subprocess`, network, classes, `__dunder__`.
- Never try to bypass a refusal. Fix your content instead.

## Workflow (4 steps, no more)
1. **Plan in <= 10 lines**: audience, slide count, one sentence per slide (the claim).
2. **Write ONE file** `make_deck.py` (template below). Write slide text in the user's language.
3. **Run**: `python <skill_dir>/scripts/build.py make_deck.py`
4. **If it prints `FIX THESE`**: edit only the lines named, rerun. Max 3 tries, then cut words.
   If it prints `OK`, you are done. Tell the user the file name. Do NOT render or view the slides: the builder already guarantees nothing overflows.

```python
from deckkit import Deck
d = Deck(theme="ocean", footer="Acme - 2026")
d.title("Trams cut city noise", "Briefing for the council", notes="Spoken detail goes here.")
d.bullets("Three reasons to build now", ["Cheaper per passenger", "Quieter streets", "Faster door to door"])
d.stats("The numbers", [("-50%", "street noise"), ("5x", "people per lane")])
d.closing("Approve the pilot line", "Vote on 12 March")
d.save("deck.pptx")
```
Full example of every layout: `<skill_dir>/assets/example_deck.py`.
JSON mode (zero code executed): `python <skill_dir>/scripts/build.py deck.json out.pptx` with `{"theme":..,"footer":..,"slides":[{"layout":"bullets","title":..,"bullets":[..]}]}`.

## Layouts (pick by message, not by taste)
| Call | Use for | Limits |
|---|---|---|
| `title(title, subtitle, image, alt)` | first slide | title 70 chars |
| `section(title, subtitle)` | divider, only if >= 10 slides | auto-numbered |
| `bullets(title, [..], image, alt)` | 3-5 points; image goes right | <= 6 items, <= 18 words each |
| `two_col(title, (head,[..]), (head,[..]))` | compare / before-after | <= 5 items per side |
| `stats(title, [(value,label),..])` | key numbers | 2-4 items, value <= 8 chars |
| `steps(title, [(name,text),..])` | process, plan, timeline | 3-5 items, name <= 22, text <= 90 |
| `table(title, header, rows)` | facts across 2-4 columns | <= 6 rows, cell <= 30 chars |
| `quote(quote, author)` | one striking sentence | <= 170 chars |
| `image(title, path, alt, caption)` | one picture is the point | |
| `closing(title, subtitle)` | last slide: one action | |
Every call takes `notes="..."` (speaker notes, spoken detail, <= 80 words). Put detail there, not on the slide.
Themes: `ocean` tech/business, `graphite` neutral/bold, `forest` nature/health/climate, `sunset` creative/food/events, `paper` culture/education/editorial. One theme per deck.

## Structure
- 1 slide per minute of talk. Default 8-10 slides. Over 15 only if asked.
- Arc: title -> context/problem -> 2-4 content slides -> proof (stats/table) -> next steps (steps) -> closing with one action.
- No agenda slide under 10 slides. No "Thank you", no "Questions?" slide. Closing = the action.
- Vary layouts: never 3 identical layouts in a row. Use bullets only when nothing else fits.

## Wording
- Title = a claim, not a topic. "Trams cut noise by half", not "Noise". <= 8 words.
- Bullets: 3-5, <= 10 words, parallel grammar, start with a noun or a verb, no final period, no "etc.".
- One idea per slide. If a slide needs "and also", split it.
- Numbers beat adjectives: "-50% noise", not "much quieter". Always give the unit.
- No paragraphs, no markdown, no emoji, no ALL CAPS. Plain text only.
- Stay under ~45 words per slide (lint warns at 60).

## Images (optional, expensive: generating one costs more than the whole deck)
- Budget: max 1 image per 3 slides, max 4 per deck. Zero is often best.
- Use only where a picture carries meaning: `title` (right-side photo), `bullets` (side), `image` layout. Never on stats/table/steps.
- Generate FIRST with the image tool, saving into `images/` inside the workspace (e.g. `images/01-city.png`). If the tool cannot save inside the workspace, skip the image. Never copy files from elsewhere.
- Prompt = `<subject>, <one style phrase reused for ALL images>, palette <theme colours>, no text, no letters, no logos, clean uncluttered composition`. Ask for the smallest size offered (1024 px is plenty; the builder crops and shrinks).
- Reuse one style phrase so the deck looks coherent. Do not regenerate for minor flaws.
- Pass `alt="short description"` for accessibility. Then reference the path: `image="images/01-city.png"`.
- Order: generate images -> write script -> build. Never reference a file that does not exist yet.

## Frugal rules
- One plan, one script, one build. No drafts, no re-reading the whole script, no screenshots.
- Do not explain the deck at length to the user: file name + slide count + one line.
- Never add features the user did not ask for (animations, charts, hyperlinks): not supported.

## Errors you will see
- `must be a relative path inside the workspace` -> use `images/x.png`, not `/tmp/x.png`.
- `has N items, need 1-6` / `is too long` -> cut or split the slide.
- `does not fit even at Npt` -> shorten the text or split the slide.
- `unknown key` / `layout must be one of` -> use only the call arguments in the table.
- `is not allowed` (script) -> remove that line; you only need `from deckkit import Deck`.

## Sandbox Pitfalls (PPTX Specific)
- **Keep recipes simple**: The builder executes your script in a sandbox. Avoid complex nested loops or conditional logic. Stick to linear sequences of `d.bullets(...)`, `d.stats(...)`, etc.
- **No file I/O**: Do not attempt to read or write files directly in the script. The builder handles saving. Pass data inline.
- **Relative paths only**: Never use absolute paths (e.g., `/home/user/...` or `C:\...`). Always use relative paths like `images/01.png`.
- **Blocked imports**: Only `from deckkit import Deck` is allowed. Do not import `os`, `sys`, `pathlib`, `subprocess`, `shutil`, `glob`, `requests`, or any other module.
- **No network access**: Do not attempt to fetch images or data from the web. Generate images locally using the image tool if needed, or skip images.
- **Pattern matching**: While less critical for PPTX than Word, avoid text that might trigger false positives in sandbox security checks if the builder uses similar heuristics. Keep text clean and standard.
