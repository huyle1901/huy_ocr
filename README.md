# huy_ocr

Starter code for invoice detection with YOLO.

## Install with uv

```bash
uv sync
```

## YOLO invoice detection

```bash
uv run python scripts/detect_invoice_yolo.py \
  --source data_raw/val_images \
  --weights yolo11s.pt \
  --output-dir outputs/yolo_detect \
  --invoice-class-id 0 \
  --conf 0.25 \
  --imgsz 1024 \
  --recursive
```

For Ultralytics model names such as `yolo11s.pt` or `yolo26n.pt`, the model is
downloaded automatically on first run. For your own trained model, pass a real
local path such as `runs/detect/train/weights/best.pt`.

Outputs:

- `outputs/yolo_detect/json`: detection metadata per image
- `outputs/yolo_detect/viz`: image with drawn bounding boxes
- `outputs/yolo_detect/crop`: selected invoice crop (best box)

## OCR after crop

Install optional OCR dependencies before running PaddleOCR/VietOCR steps:

```bash
uv sync --extra ocr
```

After YOLO has produced invoice crops, run the OCR pipeline:

```bash
uv run python scripts/run_invoice_ocr_pipeline.py \
  --crop-dir outputs/yolo_detect/crop \
  --output-dir outputs/invoice_ocr \
  --device cpu \
  --vietocr-device cpu
```

Pipeline order:

1. PaddleOCR document orientation classification: corrects 0/90/180/270-degree rotation.
2. OpenCV deskew: corrects small skew angles.
3. PaddleOCR text detection: finds text polygons.
4. VietOCR recognition: recognizes each cropped text line.

Useful debug modes:

```bash
# Only verify orientation + deskew outputs.
uv run python scripts/run_invoice_ocr_pipeline.py --skip-detection --limit 20

# Detect text boxes but skip VietOCR.
uv run python scripts/run_invoice_ocr_pipeline.py --skip-recognition --limit 20
```

Outputs:

- `outputs/invoice_ocr/oriented`: crops after 0/90/180/270 correction
- `outputs/invoice_ocr/deskewed`: crops after OpenCV deskew
- `outputs/invoice_ocr/text_crops`: cropped text lines
- `outputs/invoice_ocr/viz`: detected textbox visualization
- `outputs/invoice_ocr/json`: metadata, boxes, confidence, and recognized text
- `outputs/invoice_ocr/txt`: plain recognized text per invoice crop

Code layout:

- `scripts/run_invoice_ocr_pipeline.py`: CLI entrypoint only
- `scripts/ocr_steps/orientation.py`: Paddle document orientation
- `scripts/ocr_steps/deskew.py`: OpenCV deskew
- `scripts/ocr_steps/text_detection.py`: Paddle text detection and textbox crop
- `scripts/ocr_steps/recognition.py`: VietOCR recognition
- `scripts/ocr_steps/pipeline.py`: wires all steps together

## VLM OCR + line mapping

Install VLM dependencies:

```bash
uv sync --extra vlm
```

Run Vintern on each invoice image to produce a compact markdown field table, then use
Ollama to map those fields back to the original OCR pipeline lines with bboxes:

```bash
ollama pull qwen2.5:7b

uv run python scripts/run_vlm_ocr_mapping.py \
  --input-json-dir outputs/invoice_ocr_full_test20/json \
  --output-dir outputs/vlm_ocr_mapping \
  --vlm-model 5CD-AI/Vintern-1B-v3_5 \
  --llm-model qwen2.5:7b \
  --limit 20
```

Useful options:

```bash
# Only run Vintern OCR, skip Ollama mapping.
uv run python scripts/run_vlm_ocr_mapping.py \
  --input-json outputs/invoice_ocr_full_test20/json/mcocr_val_145114aszbc_best.json \
  --skip-mapping

# Use the old strict JSON VLM prompt.
uv run python scripts/run_vlm_ocr_mapping.py \
  --input-json outputs/invoice_ocr_full_test20/json/mcocr_val_145114aszbc_best.json \
  --vlm-output-mode json

# Use deterministic mapping without Ollama.
uv run python scripts/run_vlm_ocr_mapping.py \
  --input-json outputs/invoice_ocr_full_test20/json/mcocr_val_145114aszbc_best.json \
  --mapping-mode heuristic

# Reuse VLM field JSON already saved in outputs/vlm_ocr_mapping/vlm_json.
uv run python scripts/run_vlm_ocr_mapping.py \
  --input-json-dir outputs/invoice_ocr_full_test20/json \
  --reuse-vlm-json
```

Outputs:

- `outputs/vlm_ocr_mapping/vlm_raw`: raw Vintern response
- `outputs/vlm_ocr_mapping/vlm_json`: validated Vintern field JSON
- `outputs/vlm_ocr_mapping/llm_raw`: raw Ollama mapping response
- `outputs/vlm_ocr_mapping/json`: combined pipeline lines, VLM fields, and `final_extraction`
  with `source_line_ids` and attached `source_bboxes`
