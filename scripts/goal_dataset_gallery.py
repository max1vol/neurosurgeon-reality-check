"""Make an offline gallery and goal-image previews for a rendered task dataset."""

import argparse
from collections import Counter
from html import escape
import json
from pathlib import Path
from urllib.parse import quote

from PIL import Image, ImageDraw, ImageFont, ImageOps


VIEWS = {"overview": "Overview", "left": "Left camera", "right": "Right camera", "wrist": "Wrist camera"}
SPLITS = {"test": "Held-out test", "validation": "Validation", "train": "Train"}

CSS = """
:root {
  color-scheme: light;
  --paper: #f5f2e9;
  --ink: #192e3a;
  --muted: #526067;
  --line: #c7cbc3;
  --accent: #a23a23;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--paper); color: var(--ink); font: 16px/1.5 Optima, Calibri, sans-serif; }
a { color: inherit; text-underline-offset: 3px; }
main { max-width: 1340px; margin: auto; padding: 42px 32px 64px; }
.masthead { display: flex; justify-content: space-between; align-items: end; gap: 24px; border-top: 4px solid var(--ink); padding: 27px 0 24px; }
h1, h2 { font-family: Georgia, serif; font-weight: normal; }
h1 { font-size: clamp(34px, 5.8vw, 72px); line-height: 1; letter-spacing: -.05em; margin: 0 0 12px; }
.intro { margin: 0; max-width: 56ch; color: var(--muted); }
.stats { margin: 0; min-width: 140px; padding: 0; list-style: none; font-size: 14px; }
.stats li { display: flex; justify-content: space-between; gap: 14px; border-bottom: 1px solid var(--line); padding: 4px 0; }
.stats strong { font-variant-numeric: tabular-nums; }
.toolbar { display: grid; grid-template-columns: 2fr repeat(3, 1fr); gap: 12px; position: sticky; top: 0; z-index: 1; border-block: 1px solid var(--line); background: var(--paper); padding: 12px 0; }
.toolbar label { display: grid; gap: 3px; font-size: 13px; }
.toolbar input, .toolbar select { width: 100%; min-width: 0; padding: 8px; font: inherit; font-size: 15px; color: var(--ink); background: #fffdf7; border: 1px solid var(--line); border-radius: 0; }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 3px; }
.status { font-size: 13px; color: var(--muted); margin: 11px 0 16px; }
.cases { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 20px; }
.case { display: grid; grid-template-rows: 1fr auto auto; min-width: 0; border: 1px solid var(--line); background: #fffcf4; }
.case[hidden] { display: none; }
.case header { padding: 16px 16px 15px; }
.scope { display: flex; flex-wrap: wrap; gap: 10px; margin: 0; color: var(--muted); font-size: 13px; }
.case[data-split="test"] .split { color: var(--accent); font-weight: bold; }
h2 { font-size: clamp(17px, 2vw, 23px); line-height: 1.28; margin: 6px 0 0; }
.pair { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 2px; }
figure { margin: 0; }
figcaption { background: #e8e9df; padding: 5px 9px; font-size: 13px; }
.target figcaption { color: white; background: var(--ink); }
figure a { display: block; background: #242e33; }
figure img { display: block; width: 100%; aspect-ratio: 4/3; object-fit: contain; }
.case footer { display: flex; justify-content: space-between; gap: 8px; padding: 7px 11px; color: var(--muted); font: 11px/1.45 ui-monospace, monospace; overflow-wrap: anywhere; }
@media (max-width: 860px) { .cases { grid-template-columns: 1fr; } }
@media (max-width: 570px) {
  main { padding: 24px 14px 36px; }
  .masthead { align-items: start; flex-direction: column; }
  .stats { width: 100%; }
  .toolbar { grid-template-columns: 1fr 1fr; }
}
"""

SCRIPT = """
const toolbar = document.querySelector('.toolbar');
const query = document.querySelector('#query');
const split = document.querySelector('#split');
const family = document.querySelector('#family');
const camera = document.querySelector('#camera');
const resultCount = document.querySelector('.status');
const cards = Array.from(document.querySelectorAll('.case'));

function update() {
  const words = query.value.trim().toLowerCase().split(/\\s+/).filter(Boolean);
  let shown = 0;
  for (const card of cards) {
    const visible = (!split.value || card.dataset.split === split.value)
      && (!family.value || card.dataset.family === family.value)
      && words.every(word => card.dataset.search.includes(word));
    card.hidden = !visible;
    if (!visible) continue;
    shown += 1;
    const selected = camera.value === 'overview' && !card.querySelector('.frame').dataset.overview
      ? 'left' : camera.value;
    for (const frame of card.querySelectorAll('.frame')) {
      const url = frame.dataset[selected];
      const image = frame.querySelector('img');
      if (image.getAttribute('src') !== url) image.setAttribute('src', url);
      frame.setAttribute('href', url);
    }
    card.querySelector('.camera-name').textContent = selected === camera.value
      ? camera.selectedOptions[0].textContent : 'Left camera';
  }
  resultCount.textContent = `${shown} of ${cards.length} examples`;
}

toolbar.addEventListener('input', update);
toolbar.addEventListener('change', update);
toolbar.addEventListener('submit', event => event.preventDefault());
update();
"""


def label_family(family):
    return family.replace("_", " ").title()


def view_paths(row, phase):
    paths = {name: row["images"][phase][name] for name in ("left", "right", "wrist")}
    if all(row.get("inspection", {}).get(state) for state in ("start", "goal")):
        paths["overview"] = row["inspection"][phase]
    return paths


def image_url(path):
    return escape(quote(path, safe="/"))


def figure(row, phase, caption, camera):
    paths = view_paths(row, phase)
    url = image_url(paths[camera])
    options = " ".join(f'data-{view}="{image_url(path)}"' for view, path in paths.items())
    css_class = ' class="target"' if phase == "goal" else ""
    return f'''<figure{css_class}>
      <figcaption>{caption}</figcaption>
      <a class="frame" {options} href="{url}" target="_blank" rel="noopener" aria-label="Open full-size {caption.lower()} image">
        <img src="{url}" alt="{caption}" loading="lazy" decoding="async">
      </a>
    </figure>'''


def card(row):
    camera = "overview" if "overview" in view_paths(row, "start") else "left"
    split, family = row["split"], row["family"]
    example_id, instruction = row["id"], row["instruction"]
    search = " ".join((example_id, row["task_id"], instruction, label_family(family))).lower()
    return f'''<article class="case" id="{escape(example_id)}" data-split="{escape(split)}" data-family="{escape(family)}" data-search="{escape(search)}">
  <header>
    <p class="scope"><span class="split">{escape(SPLITS.get(split, split))}</span><span>{escape(label_family(family))}</span></p>
    <h2>{escape(instruction)}</h2>
  </header>
  <div class="pair">{figure(row, "start", "Start", camera)}{figure(row, "goal", "Target result", camera)}</div>
  <footer><a href="#{escape(quote(example_id))}">{escape(example_id)}</a><span class="camera-name">{VIEWS[camera]}</span></footer>
</article>'''


def select_options(options):
    return "".join(f'<option value="{escape(value)}">{escape(label)}</option>' for value, label in options)


def write_gallery(root, rows):
    split_counts = Counter(row["split"] for row in rows)
    present_splits = [(split, label) for split, label in SPLITS.items() if split_counts[split]]
    families = [(key, label_family(key)) for key in sorted({row["family"] for row in rows})]
    counts = "".join(f"<li>{label} <strong>{split_counts[split]}</strong></li>" for split, label in present_splits)
    cards = "\n".join(card(row) for row in rows)
    content = f'''<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Reality Check task gallery</title>
<style>{CSS}</style>
<main>
  <header class="masthead">
    <div><h1>Reality Check task gallery</h1>
      <p class="intro">Every instruction pairs a simulator start with a reference target. Click an image to inspect it at full size.</p>
    </div>
    <ul class="stats" aria-label="Examples by split">{counts}</ul>
  </header>
  <form class="toolbar" role="search">
    <label>Find a task <input id="query" type="search" placeholder="e.g. washer, M24, tray"></label>
    <label>Split <select id="split">{select_options([("", "All splits"), *present_splits])}</select></label>
    <label>Category <select id="family">{select_options([("", "All categories"), *families])}</select></label>
    <label>Camera <select id="camera">{select_options(VIEWS.items())}</select></label>
  </form>
  <p class="status" role="status">{len(rows)} of {len(rows)} examples</p>
  <section class="cases" aria-label="Task examples">{cards}</section>
</main>
<script>{SCRIPT}</script>
</html>
'''
    (root / "gallery.html").write_text(content, encoding="utf-8")


def wrapped(text, font, width):
    lines, line = [], ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if line and font.getlength(candidate) > width:
            lines.append(line)
            line = word
        else:
            line = candidate
    return "\n".join([*lines, line])


def contact_sheet(root, rows, filename, title):
    width, margin, gap = 1380, 30, 18
    tile_width = (width - 2 * margin - gap) // 2
    photo_height = 440
    text_font = ImageFont.load_default(size=26)
    tag_font = ImageFont.load_default(size=19)
    title_font = ImageFont.load_default(size=38)
    instructions = [wrapped(row["instruction"], text_font, tile_width - 34) for row in rows]
    tile_height = photo_height + 62 + 33 * max(s.count("\n") + 1 for s in instructions)
    grid_height = (len(rows) + 1) // 2 * (tile_height + gap)
    sheet = Image.new("RGB", (width, 106 + grid_height), "#f5f2e9")
    draw = ImageDraw.Draw(sheet)
    draw.line((margin, 20, width - margin, 20), fill="#192e3a", width=4)
    draw.text((margin, 35), title, fill="#192e3a", font=title_font)
    for index, (row, instruction) in enumerate(zip(rows, instructions)):
        x = margin + index % 2 * (tile_width + gap)
        y = 95 + index // 2 * (tile_height + gap)
        draw.rectangle((x, y, x + tile_width - 1, y + tile_height - 1), fill="#fffcf4", outline="#c7cbc3")
        paths = view_paths(row, "goal")
        placements = row.get("oracle", {}).get("placements", [])
        # The fixture overview can hide a standing bolt on the tabletop behind the parked arm.
        table_stack = placements and all(goal.get("on") and not goal.get("seat") for goal in placements)
        path = paths["left"] if table_stack else paths.get("overview", paths["left"])
        with Image.open(root / path) as image:
            photo = ImageOps.contain(image.convert("RGB"), (tile_width - 2, photo_height))
        draw.rectangle((x + 1, y + 1, x + tile_width - 2, y + photo_height), fill="#242e33")
        sheet.paste(photo, (x + (tile_width - photo.width) // 2, y + 1 + (photo_height - photo.height) // 2))
        draw.text((x + 16, y + photo_height + 14), label_family(row["family"]), fill="#a23a23", font=tag_font)
        draw.multiline_text((x + 16, y + photo_height + 43), instruction, fill="#192e3a", font=text_font, spacing=4)
    sheet.save(root / filename, quality=90, optimize=True)


def build_gallery(root):
    rows = [json.loads(line) for line in (root / "dataset.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if not rows:
        raise ValueError("dataset.jsonl has no examples")
    order = {split: i for i, split in enumerate(SPLITS)}
    rows.sort(key=lambda row: (order.get(row["split"], len(order)), row["task_id"], row["id"]))
    write_gallery(root, rows)
    representatives = {}
    for row in rows:
        representatives.setdefault(row["task_id"], row)
    test = [row for row in representatives.values() if row["split"] == "test"]
    others_by_family = {}
    for row in representatives.values():
        if row["split"] != "test":
            others_by_family.setdefault(row["family"], row)
    others = list(others_by_family.values())[:4]
    if test:
        contact_sheet(root, test[:4], "preview-held-out-1.jpg", "Held-out task targets")
    if len(test) > 4:
        contact_sheet(root, test[4:8], "preview-held-out-2.jpg", "More held-out task targets")
    if others:
        contact_sheet(root, others, "preview-other.jpg", "Train and validation task targets")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_directory", type=Path)
    build_gallery(parser.parse_args().dataset_directory)
