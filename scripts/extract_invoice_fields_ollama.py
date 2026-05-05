#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


OUTPUT_TEMPLATE = {
    "document_id": "string",
    "document_type": "retail_receipt | vat_invoice | sales_invoice | unknown",
    "fields": {
        "merchant_name": {
            "value": "string | null",
            "source_line_ids": ["integer"],
            "confidence": "high | medium | low",
            "raw_text": "string | null",
            "corrected_text": "string | null",
        },
        "merchant_address": "same field object",
        "merchant_phone": "same field object",
        "invoice_no": "same field object",
        "transaction_no": "same field object",
        "invoice_date": "same field object, value must be YYYY-MM-DD or null",
        "invoice_time": "same field object, value must be HH:mm or null",
        "cashier": "same field object",
        "total_amount": "same field object, value integer VND or null",
        "payment_method": "same field object, value cash | card | credit_card | bank_transfer | e_wallet | other | null",
    },
    "warnings": [
        {
            "type": "string",
            "message": "string",
            "source_line_ids": ["integer"],
        }
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract invoice fields from OCR JSON with an Ollama model."
    )
    parser.add_argument(
        "--input-json",
        type=Path,
        required=True,
        help="OCR pipeline JSON file, for example outputs/.../json/*_best.json.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Where to save extracted fields. Defaults to outputs/llm_extract/<stem>.json.",
    )
    parser.add_argument(
        "--model",
        default="qwen2.5:3b",
        help="Ollama model name. Try qwen2.5:3b first.",
    )
    parser.add_argument(
        "--ollama-url",
        default="http://localhost:11434/api/chat",
        help="Ollama chat API URL.",
    )
    parser.add_argument(
        "--max-lines",
        type=int,
        default=120,
        help="Max OCR lines to send to the LLM.",
    )
    return parser.parse_args()


def load_ocr_payload(path: Path, max_lines: int) -> tuple[str, list[dict[str, Any]], dict[int, dict[str, Any]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    document_id = path.stem
    lines = []
    line_map: dict[int, dict[str, Any]] = {}

    for line in data.get("lines", [])[:max_lines]:
        text = str(line.get("text") or "").strip()
        line_id = int(line["line_no"])
        item = {
            "line_id": line_id,
            "text": text,
            "det_score": line.get("score"),
        }
        lines.append(item)
        line_map[line_id] = line

    return document_id, lines, line_map


def build_messages(document_id: str, ocr_lines: list[dict[str, Any]]) -> list[dict[str, str]]:
    system = """
Bạn là hệ thống hậu xử lý OCR cho hóa đơn/phiếu bán hàng tiếng Việt.

Nhiệm vụ:
1. Trích xuất một số trường cốt lõi của hóa đơn/phiếu bán hàng.
2. Sửa lỗi OCR nhẹ ngay trong corrected_text của từng field nếu ngữ cảnh rất rõ.
3. Mỗi trường trích xuất phải có source_line_ids để truy vết về dòng OCR gốc.

Quy tắc tuyệt đối:
- Chỉ được dùng các dòng OCR người dùng cung cấp.
- Không được tự bịa thông tin.
- Không được dịch nội dung sang ngôn ngữ khác.
- Không được tạo line_id mới.
- Không được trả bbox/tọa độ. Backend sẽ tự gắn bbox từ source_line_ids.
- source_line_ids chỉ được chứa các line_id có trong input.
- Chỉ trả về JSON hợp lệ, không markdown, không giải thích ngoài JSON.

Quy tắc field:
- Mỗi field trong fields bắt buộc là object, không được trả string/number trực tiếp.
- Shape của field:
  {"value": ..., "source_line_ids": [...], "confidence": "high|medium|low", "raw_text": ..., "corrected_text": ...}
- Nếu không tìm thấy field: value = null, source_line_ids = [], confidence = "low", raw_text = null, corrected_text = null.
- raw_text là text gốc ghép từ các dòng nguồn.
- corrected_text là text đã sửa ghép từ các dòng nguồn.
- Chỉ sửa lỗi OCR trong corrected_text khi rất chắc.
- Không sửa tên cửa hàng nếu không chắc. Ví dụ không được sửa "Vincommerce" thành "Vincomerci".
- Không đổi nhãn sang nghĩa khác. Ví dụ không được sửa "TIỀN TRẢ LẠI" thành "TIỀN TRẢ TIỀN MẶT".

Quy tắc tiền Việt Nam:
- "22.000" nghĩa là 22000, không phải 220000.
- "305,000" nghĩa là 305000.
- "1.250.000" nghĩa là 1250000.
- Chỉ bỏ dấu phân cách hàng nghìn "." hoặc ",".
- Không tự nhân hoặc đổi đơn vị.

Quy tắc ngày giờ:
- Ngày trả về dạng YYYY-MM-DD nếu parse được.
- Giờ trả về dạng HH:mm nếu parse được.
- Ví dụ "15/08/2020 11:07" -> date "2020-08-15", time "11:07".

Quy tắc document_type:
- Nếu là hóa đơn/phiếu bán hàng siêu thị, cửa hàng, cafe: retail_receipt.
- Nếu có thông tin VAT/MST/người mua/người bán đầy đủ: vat_invoice.
- Nếu không chắc: unknown.

Chỉ trích xuất các field có trong output_json_template. Không thêm field khác.
""".strip()

    user = {
        "document_id": document_id,
        "output_json_template": OUTPUT_TEMPLATE,
        "ocr_lines": ocr_lines,
    }

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
    ]


def call_ollama(url: str, model: str, messages: list[dict[str, str]]) -> str:
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0.0,
        },
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Cannot reach Ollama at {url}. Start Ollama and pull the model first."
        ) from exc

    content = payload.get("message", {}).get("content", "")
    if not content:
        raise RuntimeError(f"Ollama returned no message content: {payload}")
    return content


def parse_llm_json(content: str) -> dict[str, Any]:
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass

    start = content.find("{")
    end = content.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(content[start : end + 1])
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "Ollama returned invalid JSON. The raw response was saved next to "
                "the requested output file."
            ) from exc

    raise RuntimeError("Ollama returned no JSON object in message content.")


def attach_bboxes(value: Any, line_map: dict[int, dict[str, Any]]) -> Any:
    if isinstance(value, dict):
        result = {key: attach_bboxes(item, line_map) for key, item in value.items()}
        source_line_ids = result.get("source_line_ids")
        if isinstance(source_line_ids, list):
            result["source_bboxes"] = [
                line_map[line_id]["polygon"]
                for line_id in source_line_ids
                if isinstance(line_id, int) and line_id in line_map
            ]
        return result
    if isinstance(value, list):
        return [attach_bboxes(item, line_map) for item in value]
    return value


def main() -> None:
    args = parse_args()
    document_id, ocr_lines, line_map = load_ocr_payload(args.input_json, args.max_lines)
    messages = build_messages(document_id, ocr_lines)
    output_json = args.output_json
    if output_json is None:
        output_json = Path("outputs/llm_extract") / f"{args.input_json.stem}.json"
    output_json.parent.mkdir(parents=True, exist_ok=True)

    raw_content = call_ollama(args.ollama_url, args.model, messages)
    raw_path = output_json.with_suffix(".raw.txt")
    raw_path.write_text(raw_content, encoding="utf-8")
    extraction = parse_llm_json(raw_content)
    extraction = attach_bboxes(extraction, line_map)

    output_json.write_text(
        json.dumps(extraction, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(extraction, ensure_ascii=False, indent=2))
    print(f"\n[OK] wrote {output_json}")


if __name__ == "__main__":
    main()
