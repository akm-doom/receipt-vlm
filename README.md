# Receipt → JSON with a fine-tuned vision-language model

Fine-tuned **Qwen3-VL-2B** with **LoRA** (Unsloth) to read receipt photos and
return structured JSON (items, subtotal, tax, total).

## Results (CORD-v2 test set, 100 receipts)
| Method                  | Total F1 | Item F1 | Tax F1 | Exact match | Valid JSON |
|-------------------------|----------|---------|--------|-------------|------------|
| Qwen3-VL-2B, prompted   |   86.2   |  76.7   |  51.7  |    23.0     |   100.0    |
| Qwen3-VL-2B + LoRA      |   95.3   |  92.2   |  94.0  |    74.0     |   100.0    |

Model: https://huggingface.co/Ulrichh/qwen3-vl-2b-receipt-lora

Work in progress: error analysis, a real-world test on Indian bills, and a FastAPI demo are next.