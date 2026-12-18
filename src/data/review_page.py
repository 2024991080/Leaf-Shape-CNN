"""Build a local web page for the student's label review of the images the experiments use.

Run from the project root:
    .venv\\Scripts\\python.exe -m src.data.review_page
Then open dataset/interim/label_review.html in a browser (offline; nothing is uploaded).

The page lists every image with proposed_include = True in the AI layer
(dataset/labels/reviewed_index.csv), grouped by species, with the AI suggestion shown.
For each image the reviewer clicks a label (or presses a key). Decisions are kept in the
browser's local storage, so the page can be closed and reopened. "Export CSV" downloads
human_review.csv; save it as dataset/labels/human_review.csv and run
    .venv\\Scripts\\python.exe -m src.data.apply_review

The page writes nothing itself and changes no label file. dataset/interim/ is ignored by
Git because the page shows dataset photos.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

INDEX_CSV = Path("dataset/labels/reviewed_index.csv")
OUT_HTML = Path("dataset/interim/label_review.html")
FIELDS = ("image_id", "image_path", "species", "species_folder", "final_shape", "shape_detail",
          "confidence_level", "mask_ok", "check_reasons", "visual_note")


def items(index_csv: Path = INDEX_CSV, out_html: Path = OUT_HTML) -> list[dict]:
    with Path(index_csv).open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["proposed_include"] == "True"]
    base = Path(out_html).resolve().parent
    out = []
    for r in sorted(rows, key=lambda r: (r["species"], r["image_id"])):
        item = {k: r.get(k, "") for k in FIELDS}
        item["src"] = _relative(Path(r["image_path"]).resolve(), base)
        out.append(item)
    return out


def _relative(target: Path, base: Path) -> str:
    """Link from the page's folder to the photo; a file:/// link if they are on different drives."""
    import os
    try:
        return Path(os.path.relpath(target, base)).as_posix()
    except ValueError:
        return target.as_uri()


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Leaf shape label review</title>
<style>
  :root { --ink:#191919; --ink2:#666; --line:#ddd; --bg:#fafafa; --sel:#257de0; }
  * { box-sizing: border-box; }
  body { font: 14px/1.4 system-ui, sans-serif; color: var(--ink); background: var(--bg); margin: 0; }
  header { position: sticky; top: 0; z-index: 5; background: #fff; border-bottom: 1px solid var(--line);
           padding: 10px 16px; display: flex; flex-wrap: wrap; gap: 10px 18px; align-items: center; }
  header h1 { font-size: 16px; margin: 0; }
  .bar { flex: 1 1 240px; height: 10px; background: #eee; border-radius: 5px; overflow: hidden; min-width: 160px; }
  .bar > div { height: 100%; background: var(--sel); width: 0; }
  button { font: inherit; border: 1px solid #bbb; background: #fff; border-radius: 6px; padding: 4px 9px; cursor: pointer; }
  button:hover { border-color: var(--ink2); }
  button.primary { background: var(--sel); color: #fff; border-color: var(--sel); }
  input[type=text] { font: inherit; padding: 4px 6px; border: 1px solid #bbb; border-radius: 6px; }
  main { padding: 12px 16px 80px; }
  details.help { background: #fff; border: 1px solid var(--line); border-radius: 8px; padding: 8px 12px; margin-bottom: 14px; }
  details.help table { border-collapse: collapse; margin: 6px 0; }
  details.help td { border-top: 1px solid #eee; padding: 3px 10px 3px 0; vertical-align: top; }
  section.sp { margin: 18px 0 6px; }
  section.sp h2 { font-size: 15px; margin: 0 0 2px; }
  section.sp .note { color: var(--ink2); margin-bottom: 6px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 10px; }
  .card { background: #fff; border: 2px solid var(--line); border-radius: 8px; padding: 6px; }
  .card.cur { border-color: var(--ink); box-shadow: 0 0 0 3px #19191922; }
  .card.done { border-color: #9dc8f7; }
  .card.done.unsure { border-style: dashed; }
  .card img { width: 100%; height: 220px; object-fit: contain; background: #f2f2f2; border-radius: 4px; display: block; }
  .meta { font-size: 12px; color: var(--ink2); margin: 4px 0; min-height: 34px; }
  .meta b { color: var(--ink); }
  .flag { color: #b34a00; }
  .btns { display: flex; flex-wrap: wrap; gap: 4px; }
  .btns button { flex: 1 1 auto; padding: 3px 4px; font-size: 12px; }
  .btns button.ai { border-style: dashed; border-color: var(--ink2); }
  .btns button.on { background: var(--sel); color: #fff; border-color: var(--sel); border-style: solid; }
  .card input[type=text] { width: 100%; margin-top: 4px; font-size: 12px; }
  .hidden { display: none !important; }
  kbd { border: 1px solid #bbb; border-bottom-width: 2px; border-radius: 4px; padding: 0 4px; font-size: 12px; }
</style></head>
<body>
<header>
  <h1>Leaf shape review</h1>
  <label>Reviewer <input type="text" id="reviewer" size="12" placeholder="your name"></label>
  <span id="count"></span>
  <div class="bar"><div id="fill"></div></div>
  <label><input type="checkbox" id="onlyOpen"> only undecided</label>
  <button class="primary" id="export">Export CSV</button>
  <button id="import">Import CSV</button><input type="file" id="file" accept=".csv" class="hidden">
</header>
<main>
<details class="help" open><summary><b>How to review</b> (click to hide)</summary>
<p>Judge the <b>leaf outline in the photo</b>, not the species. The AI suggestion is the button with a dashed border.
Your decision is saved in this browser as you go. Click a photo to open it full size.</p>
<table>
<tr><td><b>Ovate</b></td><td>egg-shaped, broadest below the middle (towards the stalk), no notch at the base; about 1.2 to 2.5 times as long as wide</td></tr>
<tr><td><b>Lanceolate</b></td><td>narrow, about 3 or more times as long as wide, broadest below the middle, tapering to the tip</td></tr>
<tr><td><b>Cordate</b></td><td>heart-shaped: a visible notch at the stalk between two rounded basal lobes</td></tr>
<tr><td><b>Other</b></td><td>none of these: elliptic (broadest at the middle), obovate, linear, folded or damaged, more than one leaf, ...</td></tr>
<tr><td><b>Unsure</b></td><td>you cannot decide: the image is left out and stays unverified</td></tr>
</table>
<p>Keys: <kbd>Enter</kbd> agree with the AI &nbsp; <kbd>1</kbd> Ovate <kbd>2</kbd> Lanceolate <kbd>3</kbd> Cordate
<kbd>4</kbd> Other <kbd>5</kbd> Unsure &nbsp; <kbd>J</kbd>/<kbd>→</kbd> next, <kbd>K</kbd>/<kbd>←</kbd> previous,
<kbd>Backspace</kbd> clear. After a decision the next image is selected.</p>
<p>When done: <b>Export CSV</b>, save the file as <code>dataset/labels/human_review.csv</code>, then run
<code>.venv\Scripts\python.exe -m src.data.apply_review</code>.</p>
</details>
<div id="list"></div>
</main>
<script>
const ITEMS = __ITEMS__;
const LABELS = ["Ovate", "Lanceolate", "Cordate", "Other", "Unsure"];
const KEY = "leafShapeReview_v1";
let state = JSON.parse(localStorage.getItem(KEY) || '{"reviewer":"","d":{}}');
let cur = 0;
const save = () => localStorage.setItem(KEY, JSON.stringify(state));
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));

function render() {
  const list = document.getElementById("list");
  let html = "", lastSp = null;
  ITEMS.forEach((it, i) => {
    if (it.species !== lastSp) {
      if (lastSp !== null) html += "</div></section>";
      const n = ITEMS.filter(x => x.species === it.species).length;
      html += `<section class="sp" data-sp="${esc(it.species)}"><h2>${esc(it.species)} <span style="color:#666;font-weight:normal">(${n} images, folder ${esc(it.species_folder)})</span></h2>
        <div class="note">AI note: ${esc(it.visual_note)} &nbsp;<button data-bulk="${esc(it.species)}">Agree with the AI for all undecided images of this species</button></div><div class="grid">`;
      lastSp = it.species;
    }
    const flags = [];
    if (it.mask_ok === "False") flags.push("outline detection unreliable");
    if (it.check_reasons) flags.push(it.check_reasons);
    html += `<div class="card" id="c${i}" data-i="${i}">
      <a href="${esc(it.src)}" target="_blank"><img loading="lazy" src="${esc(it.src)}" alt="${esc(it.image_id)}"></a>
      <div class="meta"><b>${esc(it.image_id)}</b> &middot; AI: <b>${esc(it.final_shape)}</b> (${esc(it.confidence_level)})${it.shape_detail ? ", " + esc(it.shape_detail) : ""}
      ${flags.length ? `<br><span class="flag">${esc(flags.join("; "))}</span>` : ""}</div>
      <div class="btns">${LABELS.map((l, k) => `<button data-l="${l}" class="${l === it.final_shape ? "ai" : ""}">${k + 1} ${l}</button>`).join("")}</div>
      <input type="text" placeholder="note (optional)" data-note="${i}">
    </div>`;
  });
  list.innerHTML = html + "</div></section>";
  ITEMS.forEach((_, i) => paint(i));
  document.getElementById("reviewer").value = state.reviewer || "";
  progress();
}

function paint(i) {
  const it = ITEMS[i], d = state.d[it.image_id], card = document.getElementById("c" + i);
  card.classList.toggle("done", !!d);
  card.classList.toggle("unsure", !!d && d.human_label === "Unsure");
  card.querySelectorAll("button[data-l]").forEach(b => b.classList.toggle("on", !!d && b.dataset.l === d.human_label));
  card.querySelector("input[data-note]").value = d ? d.note : "";
  card.classList.toggle("hidden", document.getElementById("onlyOpen").checked && !!d && i !== cur);
}

function progress() {
  const n = Object.keys(state.d).length;
  const changed = Object.values(state.d).filter(d => d.decision === "changed").length;
  document.getElementById("count").textContent = `${n} / ${ITEMS.length} decided (${changed} changed)`;
  document.getElementById("fill").style.width = (100 * n / ITEMS.length) + "%";
}

function decide(i, label, method) {
  const it = ITEMS[i];
  const note = document.querySelector(`input[data-note="${i}"]`).value.trim();
  state.d[it.image_id] = { human_label: label, note, method: method || "individual",
    decision: label === "Unsure" ? "unsure" : (label === it.final_shape ? "agree" : "changed"),
    decided_at: new Date().toISOString() };
  save(); paint(i); progress();
}

function select(i, scroll = true) {
  document.getElementById("c" + cur)?.classList.remove("cur");
  cur = Math.max(0, Math.min(ITEMS.length - 1, i));
  const c = document.getElementById("c" + cur);
  c.classList.remove("hidden"); c.classList.add("cur");
  if (scroll) c.scrollIntoView({ block: "center", behavior: "smooth" });
}
const nextOpen = i => { for (let j = i + 1; j < ITEMS.length; j++) if (!state.d[ITEMS[j].image_id]) return j; return Math.min(i + 1, ITEMS.length - 1); };

document.addEventListener("click", e => {
  const card = e.target.closest(".card");
  if (e.target.dataset.l && card) { const i = +card.dataset.i; decide(i, e.target.dataset.l); select(i, false); return; }
  if (e.target.dataset.bulk) {
    const sp = e.target.dataset.bulk;
    const open = ITEMS.map((it, i) => [it, i]).filter(([it]) => it.species === sp && !state.d[it.image_id]);
    if (!open.length) return alert("No undecided images left in this species.");
    if (confirm(`Record "agree with the AI" for ${open.length} undecided images of ${sp}?\nOnly do this after looking at every one of them.`))
      open.forEach(([it, i]) => decide(i, it.final_shape, "species-bulk"));
    return;
  }
  if (card && e.target.tagName !== "INPUT" && !e.target.closest("a")) select(+card.dataset.i, false);
});
document.addEventListener("change", e => {
  if (e.target.dataset.note !== undefined) {
    const it = ITEMS[+e.target.dataset.note], d = state.d[it.image_id];
    if (d) { d.note = e.target.value.trim(); save(); }
  }
  if (e.target.id === "reviewer") { state.reviewer = e.target.value.trim(); save(); }
  if (e.target.id === "onlyOpen") ITEMS.forEach((_, i) => paint(i));
});
document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT") return;
  const k = e.key;
  if (k >= "1" && k <= "5") { decide(cur, LABELS[+k - 1]); select(nextOpen(cur)); }
  else if (k === "Enter") { decide(cur, ITEMS[cur].final_shape); select(nextOpen(cur)); }
  else if (k === "j" || k === "ArrowRight") select(cur + 1);
  else if (k === "k" || k === "ArrowLeft") select(cur - 1);
  else if (k === "Backspace") { delete state.d[ITEMS[cur].image_id]; save(); paint(cur); progress(); }
  else return;
  e.preventDefault();
});

const COLS = ["image_id", "ai_label", "human_label", "decision", "method", "note", "reviewer", "decided_at"];
const csvCell = v => /[",\n]/.test(v) ? '"' + String(v).replace(/"/g, '""') + '"' : String(v);
document.getElementById("export").onclick = () => {
  if (!state.reviewer) { alert("Enter your name in the Reviewer field first."); return document.getElementById("reviewer").focus(); }
  const rows = ITEMS.filter(it => state.d[it.image_id]).map(it => {
    const d = state.d[it.image_id];
    return [it.image_id, it.final_shape, d.human_label, d.decision, d.method, d.note, state.reviewer, d.decided_at];
  });
  if (rows.length < ITEMS.length && !confirm(`${ITEMS.length - rows.length} images are still undecided. Export anyway?`)) return;
  const text = [COLS, ...rows].map(r => r.map(csvCell).join(",")).join("\n") + "\n";
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type: "text/csv" }));
  a.download = "human_review.csv"; a.click();
};
document.getElementById("import").onclick = () => document.getElementById("file").click();
document.getElementById("file").onchange = async e => {
  const text = await e.target.files[0].text();
  const lines = text.trim().split(/\r?\n/), head = lines.shift().split(",");
  const known = new Set(ITEMS.map(it => it.image_id));
  let n = 0;
  for (const line of lines) {
    const cells = line.match(/("([^"]|"")*"|[^,]*)(,|$)/g).map(c => c.replace(/,$/, "").replace(/^"|"$/g, "").replace(/""/g, '"'));
    const r = Object.fromEntries(head.map((h, i) => [h, cells[i] || ""]));
    if (!known.has(r.image_id) || !LABELS.includes(r.human_label)) continue;
    state.d[r.image_id] = { human_label: r.human_label, note: r.note, method: r.method, decision: r.decision, decided_at: r.decided_at };
    if (r.reviewer) state.reviewer = r.reviewer;
    n++;
  }
  save(); render(); select(0, false); alert(`Imported ${n} decisions.`);
};
render(); select(0, false);
</script>
</body></html>
"""


def build(index_csv: Path = INDEX_CSV, out_html: Path = OUT_HTML) -> int:
    data = items(index_csv, out_html)
    payload = json.dumps(data, ensure_ascii=True).replace("</", "<\\/")
    Path(out_html).parent.mkdir(parents=True, exist_ok=True)
    Path(out_html).write_text(PAGE.replace("__ITEMS__", payload), encoding="utf-8")
    return len(data)


def main() -> None:
    n = build()
    print(f"{n} images -> {OUT_HTML}  (open it in a browser)")


if __name__ == "__main__":
    main()
