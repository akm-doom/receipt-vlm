# Receipt → JSON with a fine-tuned vision-language model

![Demo](assets/demo.gif)

I fine-tuned **Qwen3-VL-2B** with **LoRA** so it reads a receipt photo and returns structured JSON: every line item (name, quantity, price), subtotal, tax and total. On the CORD test set, **exact-match accuracy went from 23% to 74%** and **item-level F1 from 76.7 to 92.2**. Every answer was valid JSON. I trained it on one free Kaggle T4 GPU.

**Links:** [Model on Hugging Face](https://huggingface.co/Ulrichh/qwen3-vl-2b-receipt-lora) · [Notebooks](notebooks/) · [Scoring code](eval/score.py) · [FastAPI demo](demo/app.py)

## Results

CORD-v2 test set, 100 receipts. All three methods were scored with the same script, which I wrote before seeing any results.

| Method | Total F1 | Subtotal F1 | Tax F1 | Item F1 | Exact match | Valid JSON | Sec / receipt |
|---|---|---|---|---|---|---|---|
| OCR (EasyOCR) + rules | 37.1 | 42.0 | 3.7 | 0.0 | 0.0 | 100.0 | 0.7 |
| Qwen3-VL-2B, prompt only | 86.2 | 76.4 | 51.7 | 76.7 | 23.0 | 100.0 | 10.1 |
| **Qwen3-VL-2B + LoRA** | **95.3** | **91.7** | **94.0** | **92.2** | **74.0** | **100.0** | **3.3** |

- **74 of 100 receipts are now completely correct**, up from 23 with the prompt alone.
- **Tax improved the most (51.7 → 94.0).** Without training, the model often read discount lines as tax, or invented a tax on receipts that don't list one.
- **Speed:** the fine-tuned model is faster mainly because it writes one compact line of JSON. The base model spread its JSON over many lines inside a code fence. The two runs also used different inference libraries (Unsloth vs plain Transformers), so don't read the speed difference as a pure model comparison.
- **The OCR + rules baseline** finds the numbers with keyword rules. It can't extract line items, and OCR misreads break the keywords (for example `Subtota]`, `ToTaL`, `tak`). That's why it scores so low.

### Training and evaluation (offline, Kaggle T4)

```mermaid
flowchart TD
    A["CORD-v2 receipts<br/>800 train / 100 val / 100 test"] --> B["Flat JSON schema<br/>items, subtotal, tax, total"]
    B --> C["LoRA fine-tune<br/>Qwen3-VL-2B + Unsloth, 2 epochs"]
    C -- "push adapters" --> H[("Hugging Face Hub<br/>epoch 1 + epoch 2")]
    C --> D{"Pick checkpoint<br/>on validation set"}
    D -- "higher item F1" --> E["Test once<br/>100 receipts, score.py"]
    P["Baseline 1<br/>prompt only"] --> E
    O["Baseline 2<br/>EasyOCR + rules"] --> E
    E --> R["Results table<br/>+ error analysis"]
```

### Serving (FastAPI)

```mermaid
flowchart TD
    U["Browser or curl"] -- "POST /extract<br/>image" --> T["Cloudflare<br/>quick tunnel"]
    T --> S["FastAPI + Uvicorn<br/>Kaggle T4"]
    subgraph X ["Inside POST /extract"]
        direction LR
        I["Open image<br/>type check, EXIF fix"] --> M["Qwen3-VL-2B + LoRA<br/>GPU lock, greedy"]
        M --> J["Parse JSON<br/>repair if broken"]
    end
    S --> I
    HF[("Hugging Face Hub<br/>LoRA adapter")] -. "loaded at startup" .-> M
    J -- "JSON response" --> U
```

The server also has `GET /health`, the upload page at `/`, and automatic API docs at `/docs`.

## How it works

```
receipt photo ──► Qwen3-VL-2B + LoRA adapter ──► {"items": [...], "subtotal": "...", "tax": "...", "total": "..."}
```

1. **Data:** [CORD-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) (800 train / 100 validation / 100 test receipts). I converted its nested labels into one flat schema: `items` (name, qty, price), `subtotal`, `tax` and `total`.
2. **Baseline:** Qwen3-VL-2B-Instruct with a fixed prompt and greedy decoding, with no training.
3. **Fine-tuning:** 16-bit LoRA (r = 16, alpha = 16) with [Unsloth](https://github.com/unslothai/unsloth) and TRL's SFTTrainer. Settings: learning rate 2e-4, batch size 2 × gradient accumulation 4, 2 epochs (200 steps), images resized to at most 1024 px (the same size used in testing). The loss is computed only on the model's JSON answer.
4. **Choosing the checkpoint:** I compared epoch 1 and epoch 2 on the **validation** set, using a rule I fixed in advance: pick the higher item F1, or epoch 1 if they're within 1 point. Epoch 2 won (validation item F1 91.8 vs 84.3, exact match 89% vs 81%). I then ran the test set **once**.
5. **Serving:** a FastAPI server with a `/extract` endpoint (image in, JSON out), a `/health` check, automatic API docs at `/docs`, and a small web page on top.

### How it's scored

Defined in [`eval/score.py`](eval/score.py):
- **Numbers** (totals, prices) count as correct when their digits match, so `75,000`, `75.000` and `Rp 75000` are the same number.
- **Item names** are fuzzy-matched (similarity ≥ 85 out of 100), and the item's price must also be right.
- **F1** is micro-averaged over all receipts. A wrong answer counts as both a false positive and a false negative.
- **Exact match** means every field and every item on the receipt is correct, with nothing extra.

### Why Qwen3-VL and not Qwen3.5

I started with Qwen3.5-2B. Most of its layers use linear attention, which needs extra kernels (`flash-linear-attention`, `causal-conv1d`) that weren't available in my Kaggle setup, so it ran on a much slower fallback. Qwen3-VL-2B is a standard transformer that needs nothing extra. I used 16-bit LoRA rather than 4-bit QLoRA because a 2B model fits easily on a T4 in 16-bit, and it keeps the base model identical to the one used for the baseline.

## Training

| Step | 5 | 20 | 50 | 100 (end of epoch 1) | 150 | 200 |
|---|---|---|---|---|---|---|
| Loss | 2.27 | 0.24 | 0.025 | 0.019 | 0.015 | 0.014 |

The loss dropped fast in the first 20 steps, as the model learned the output format, then flattened out. Before training, the model already read this validation receipt correctly, but it wrapped its answer in a code fence over many lines and filled in subtotal and tax that CORD leaves empty. After training, it writes one clean line in the exact schema. **Part of the improvement is the model learning CORD's labelling conventions**, not only reading receipts better.

## Error analysis

Number of test receipts (out of 100) with each type of error. One receipt can have several types.

| Error type | Prompt only | Fine-tuned |
|---|---|---|
| Wrong tax | 45 | 3 |
| Wrong subtotal | 37 | 7 |
| Item name or price wrong | 23 | 7 |
| Extra items | 19 | 6 |
| Wrong total | 16 | 7 |
| Missed items | 1 | 4 |

- **Fine-tuning removed most errors of every type except one.** Missed items went *up*, from 1 to 4. Looking at the examples, these are mostly price-less modifier lines like `=*LARGE*=` and `=*MEDIUM*=`, which CORD labels as separate items and the fine-tuned model leaves out. The real items on those receipts were correct, including multi-quantity prices such as `UDANG RE ×2 = 432,000` (the base model gave the unit price, 216,000).
- **The most common remaining cause is subtotal vs total confusion:** the right number ends up in the wrong field. This happens on one-amount receipts, where CORD labels the single amount as `total` but the model puts it in `subtotal`, and on long bills with several total-like lines (subtotal, service, tax, grand total), where it picks the subtotal as the total.
- **Some "errors" come from CORD's labels.** I found typos in item names and receipts with no total in the label.

## Run it yourself

- **Notebooks** (in order): [`notebooks/`](notebooks/) covers data exploration, the baseline and scorer, LoRA fine-tuning, evaluation, and error analysis plus the OCR baseline. Each runs on a free Kaggle T4. Attach a Kaggle dataset containing `eval/score.py` and `eval/data.py`.
- **API demo** (needs an NVIDIA GPU):
  ```
  bash
  pip install -r demo/requirements.txt
  python demo/app.py
  # open http://localhost:8000, or:
  curl -F "file=@receipt.jpg" http://localhost:8000/extract
  ```
  I tested the demo in a Kaggle T4 notebook. The GIF above is a recording of it.

## Limitations and next steps

- Trained and tested only on CORD, which is Indonesian receipts. Performance on other countries' receipts, such as Indian bills with CGST/SGST, isn't measured yet. That's the next experiment.
- The test set is small (100 receipts), so each receipt moves exact match by 1 point.
- Possible improvements: keep more resolution for long receipts, add non-CORD training data, and use constrained decoding to guarantee the schema.

## Credits

[CORD-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) (Park et al., CC BY 4.0) · [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) (Qwen team, Apache 2.0) · [Unsloth](https://github.com/unslothai/unsloth) · Hugging Face Transformers, TRL, PEFT · EasyOCR · FastAPI



