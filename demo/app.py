"""demo/app.py: serve the fine-tuned receipt model as a web API.

Run (needs an NVIDIA GPU):   python demo/app.py
Then open http://localhost:8000 for the demo page, or /docs for the API docs.
"""
import io, json, threading, time

import torch
import uvicorn
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse
from PIL import Image, ImageOps
from json_repair import repair_json
from unsloth import FastVisionModel

import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "eval"))
from score import parse_json, get_items        # from eval/score.py in this repo

REPO = "Ulrichh/qwen3-vl-2b-receipt-lora"
PROMPT = """Extract the information from this receipt.
Return ONLY a JSON object, with no other text, in exactly this format:
{"items": [{"name": "...", "qty": "...", "price": "..."}],
 "subtotal": "...", "tax": "...", "total": "..."}

Rules:
- Copy item names and numbers exactly as printed on the receipt.
- "price" is the amount printed on that item's line.
- Use "" for any field that is not on the receipt.
- Write the JSON on a single line."""

model, tokenizer = FastVisionModel.from_pretrained(REPO, load_in_4bit=False)
FastVisionModel.for_inference(model)


def predict_ft(image, max_new_tokens=512):
    """Ask the model to read one receipt. Returns (raw_text, seconds)."""
    img = image.convert("RGB")
    img.thumbnail((1024, 1024))
    messages = [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": PROMPT},
    ]}]
    input_text = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    inputs = tokenizer(img, input_text, add_special_tokens=False,
                       return_tensors="pt").to("cuda")
    start = time.time()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                             use_cache=True, do_sample=False)
    new_tokens = out[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True), time.time() - start


app = FastAPI(title="Receipt to JSON",
              description="Upload a receipt photo, get structured JSON back.")
gpu_lock = threading.Lock()          # one request on the GPU at a time


@app.get("/health")
def health():
    """Quick check that the server is up."""
    return {"status": "ok"}


@app.post("/extract")
def extract(file: UploadFile = File(...)):
    """Receipt image in -> JSON out."""
    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file.")
    try:
        image = Image.open(io.BytesIO(file.file.read()))
        image = ImageOps.exif_transpose(image)      # phone photos: fix rotation
    except Exception:
        raise HTTPException(status_code=400, detail="Could not open that image.")

    with gpu_lock:
        raw, secs = predict_ft(image)

    data = parse_json(raw) or parse_json(repair_json(raw))
    if data is None:
        raise HTTPException(status_code=422,
                            detail="The model's answer was not valid JSON.")
    return {
        "items": get_items(data),
        "subtotal": data.get("subtotal", ""),
        "tax": data.get("tax", ""),
        "total": data.get("total", ""),
        "seconds": round(secs, 1),
    }


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Receipt to JSON</title>
<style>
  :root {
    --bg: #f6f7f9; --card: #ffffff; --ink: #16181d; --muted: #667085;
    --line: #e4e7ec; --accent: #3b5bdb; --accent-soft: #edf2ff; --bad: #c92a2a;
  }
  @media (prefers-color-scheme: dark) {
    :root { --bg: #111318; --card: #1a1d24; --ink: #e9ecf1; --muted: #98a2b3;
            --line: #2b303a; --accent: #748ffc; --accent-soft: #1f2640; --bad: #ff8787; }
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--ink);
         font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
  .wrap { max-width: 1080px; margin: 0 auto; padding: 32px 20px 48px; }
  header { display: flex; flex-wrap: wrap; align-items: flex-end;
           justify-content: space-between; gap: 12px; margin-bottom: 24px; }
  h1 { margin: 0; font-size: 26px; letter-spacing: -0.01em; }
  .sub { margin: 4px 0 0; color: var(--muted); }
  .stats { display: flex; gap: 8px; flex-wrap: wrap; }
  .stat { background: var(--accent-soft); color: var(--accent); border-radius: 999px;
          padding: 4px 12px; font-size: 13px; font-weight: 600; }
  .grid { display: grid; grid-template-columns: minmax(0, 5fr) minmax(0, 7fr); gap: 20px;
          align-items: start; }
  @media (max-width: 820px) { .grid { grid-template-columns: 1fr; } }
  .card { background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 18px; }
  .drop { display: block; border: 2px dashed var(--line); border-radius: 12px; padding: 28px 16px;
          text-align: center; cursor: pointer; transition: border-color .15s, background .15s; }
  .drop:hover, .drop.over { border-color: var(--accent); background: var(--accent-soft); }
  .drop b { color: var(--accent); }
  .drop small { display: block; color: var(--muted); margin-top: 4px; }
  #preview { display: none; width: 100%; max-height: 520px; object-fit: contain;
             margin-top: 14px; border-radius: 10px; border: 1px solid var(--line); background: #fff; }
  button { font: inherit; border: 0; border-radius: 10px; cursor: pointer; }
  #go { width: 100%; margin-top: 14px; padding: 11px; background: var(--accent);
        color: #fff; font-weight: 600; }
  #go:disabled { opacity: .5; cursor: default; }
  .empty { color: var(--muted); text-align: center; padding: 60px 10px; }
  .status { display: flex; align-items: center; gap: 10px; color: var(--muted); padding: 40px 10px;
            justify-content: center; }
  .spin { width: 18px; height: 18px; border: 2px solid var(--line); border-top-color: var(--accent);
          border-radius: 50%; animation: spin .8s linear infinite; }
  @keyframes spin { to { transform: rotate(360deg); } }
  .err { color: var(--bad); padding: 30px 10px; text-align: center; }
  .totals { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 16px; }
  @media (max-width: 520px) { .totals { grid-template-columns: repeat(2, 1fr); } }
  .tot { border: 1px solid var(--line); border-radius: 10px; padding: 10px 12px; }
  .tot span { display: block; font-size: 12px; color: var(--muted); text-transform: uppercase;
              letter-spacing: .04em; }
  .tot b { font-size: 18px; font-variant-numeric: tabular-nums; }
  .tot.main { background: var(--accent-soft); border-color: transparent; }
  .tot.main b { color: var(--accent); }
  table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
  th, td { text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--line); }
  th { font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }
  td.num, th.num { text-align: right; }
  .bar { display: flex; justify-content: space-between; align-items: center; margin-top: 16px; }
  .link { background: none; color: var(--accent); padding: 0; font-weight: 600; }
  pre { display: none; margin: 10px 0 0; padding: 12px; border-radius: 10px; overflow: auto;
        background: var(--bg); border: 1px solid var(--line); font-size: 12.5px; }
  footer { margin-top: 28px; color: var(--muted); font-size: 13px; text-align: center; }
  footer a { color: var(--accent); text-decoration: none; }
</style></head><body><div class="wrap">

<header>
  <div>
    <h1>Receipt &rarr; JSON</h1>
    <p class="sub">Qwen3-VL-2B fine-tuned with LoRA on CORD receipts</p>
  </div>
  <div class="stats">
    <span class="stat">74% exact match</span>
    <span class="stat">92.2 item F1</span>
    <span class="stat">100% valid JSON</span>
  </div>
</header>

<div class="grid">
  <div class="card">
    <label class="drop" id="drop">
      <input type="file" id="file" accept="image/*" hidden>
      <b>Choose a receipt photo</b> or drag it here
      <small>JPG or PNG</small>
    </label>
    <img id="preview" alt="Receipt preview">
    <button id="go" disabled>Extract</button>
  </div>
  <div class="card" id="out"><div class="empty">Results appear here.</div></div>
</div>

<footer>
  <a href="/docs">API docs</a> &middot; POST an image to <code>/extract</code> to get the same JSON
</footer>
</div>

<script>
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"]/g,
  c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
let chosen = null;

function pick(f) {
  if (!f || !f.type.startsWith("image/")) return;
  chosen = f;
  $("preview").src = URL.createObjectURL(f);
  $("preview").style.display = "block";
  $("go").disabled = false;
  $("out").innerHTML = '<div class="empty">Ready. Click Extract.</div>';
}
$("file").onchange = e => pick(e.target.files[0]);
const drop = $("drop");
drop.ondragover = e => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = e => { e.preventDefault(); drop.classList.remove("over");
                     pick(e.dataTransfer.files[0]); };

$("go").onclick = async () => {
  if (!chosen) return;
  $("go").disabled = true;
  $("out").innerHTML = '<div class="status"><div class="spin"></div>Reading receipt...</div>';
  try {
    const form = new FormData();
    form.append("file", chosen);
    const r = await fetch("/extract", {method: "POST", body: form});
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || "Request failed");
    show(d);
  } catch (e) {
    $("out").innerHTML = '<div class="err">' + esc(e.message) + "</div>";
  }
  $("go").disabled = false;
};

function show(d) {
  const tot = (label, v, main) => '<div class="tot' + (main ? " main" : "") +
    '"><span>' + label + "</span><b>" + (v ? esc(v) : "&ndash;") + "</b></div>";
  const rows = d.items.length
    ? d.items.map(i => "<tr><td>" + esc(i.name) + '</td><td class="num">' + esc(i.qty) +
        '</td><td class="num">' + esc(i.price) + "</td></tr>").join("")
    : '<tr><td colspan="3" style="color:var(--muted)">No items found</td></tr>';
  $("out").innerHTML =
    '<div class="totals">' + tot("Subtotal", d.subtotal) + tot("Tax", d.tax) +
    tot("Total", d.total, true) + tot("Time", d.seconds + " s") + "</div>" +
    '<table><tr><th>Item</th><th class="num">Qty</th><th class="num">Price</th></tr>' +
    rows + "</table>" +
    '<div class="bar"><button class="link" id="tog">Show JSON</button>' +
    '<button class="link" id="copy">Copy JSON</button></div>' +
    '<pre id="json">' + esc(JSON.stringify(d, null, 2)) + "</pre>";
  $("tog").onclick = () => {
    const p = $("json"), open = p.style.display === "block";
    p.style.display = open ? "none" : "block";
    $("tog").textContent = open ? "Show JSON" : "Hide JSON";
  };
  $("copy").onclick = () => navigator.clipboard.writeText(JSON.stringify(d, null, 2))
    .then(() => { $("copy").textContent = "Copied"; });
}
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def home():
    """The demo web page."""
    return PAGE


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
