#!/usr/bin/env python3
from __future__ import annotations

import argparse
import difflib
import json
import re
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError


DEFAULT_VLM_MODEL = "5CD-AI/Vintern-1B-v3_5"
DEFAULT_OLLAMA_MODEL = "qwen2.5:7b"
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


Confidence = Literal["high", "medium", "low"]
DocumentType = Literal["retail_receipt", "vat_invoice", "sales_invoice", "unknown"]
PaymentMethod = Literal["cash", "card", "credit_card", "bank_transfer", "e_wallet", "other"]
TARGET_FIELDS = (
    "shop_name",
    "merchant_address",
    "merchant_phone",
    "invoice_no",
    "invoice_date",
    "invoice_time",
    "cashier",
    "total_amount",
    "payment_method",
)


class LooseBaseModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


class VlmField(LooseBaseModel):
    value: str | int | None = Field(default=None, description="Extracted value, or null.")
    raw_text: str | None = Field(
        default=None,
        description="Exact visible text in the image that supports this field.",
    )
    corrected_text: str | None = Field(
        default=None,
        description="Lightly corrected text when the visual evidence is clear.",
    )
    confidence: Confidence = "low"


class VlmInvoiceFields(LooseBaseModel):
    shop_name: VlmField = Field(default_factory=VlmField)
    merchant_address: VlmField = Field(default_factory=VlmField)
    merchant_phone: VlmField = Field(default_factory=VlmField)
    invoice_no: VlmField = Field(default_factory=VlmField)
    invoice_date: VlmField = Field(
        default_factory=VlmField,
        description="Date value should be YYYY-MM-DD when parseable.",
    )
    invoice_time: VlmField = Field(
        default_factory=VlmField,
        description="Time value should be HH:mm when parseable.",
    )
    cashier: VlmField = Field(default_factory=VlmField)
    total_amount: VlmField = Field(
        default_factory=VlmField,
        description="Integer VND amount when parseable.",
    )
    payment_method: VlmField = Field(
        default_factory=VlmField,
        description="cash, card, credit_card, bank_transfer, e_wallet, other, or null.",
    )


class VlmInvoiceExtraction(LooseBaseModel):
    document_id: str
    document_type: DocumentType = "unknown"
    fields: VlmInvoiceFields = Field(default_factory=VlmInvoiceFields)
    warnings: list[str] = Field(default_factory=list)


VLM_FIELD_ALIASES = {
    "shop_name": (
        "ten_cua_hang",
        "ten_quan",
        "ten_shop",
        "ten_nguoi_ban",
        "shop_name",
        "merchant_name",
        "store_name",
        "restaurant_name",
        "cafe_name",
        "seller_name",
        "brand",
        "name",
    ),
    "merchant_address": ("dia_chi", "dia_chi_cua_hang", "merchant_address", "address", "store_address", "seller_address"),
    "merchant_phone": ("so_dien_thoai", "dien_thoai", "sdt", "merchant_phone", "phone", "telephone", "tel", "hotline"),
    "invoice_no": ("ma_hoa_don", "so_hoa_don", "ma_bill", "invoice_no", "invoice_number", "invoice_code", "receipt_no", "bill_no", "order_no"),
    "invoice_date": ("ngay", "ngay_ban", "ngay_hoa_don", "invoice_date", "date", "transaction_date", "created_date"),
    "invoice_time": ("gio", "gio_ban", "thoi_gian", "invoice_time", "time", "transaction_time", "created_time"),
    "cashier": ("thu_ngan", "nhan_vien", "nguoi_ban", "cashier", "staff", "seller", "employee"),
    "total_amount": ("tong_tien", "tong_cong", "tong_thanh_toan", "total_amount", "total", "grand_total", "amount", "payment_total"),
    "payment_method": ("phuong_thuc_thanh_toan", "hinh_thuc_thanh_toan", "thanh_toan", "payment_method", "payment", "pay_method", "method"),
}

VIETNAMESE_FIELD_TEMPLATE = {
    "ten_cua_hang": None,
    "dia_chi": None,
    "so_dien_thoai": None,
    "ma_hoa_don": None,
    "ngay": None,
    "gio": None,
    "thu_ngan": None,
    "tong_tien": None,
    "phuong_thuc_thanh_toan": None,
}


class FinalMappedField(LooseBaseModel):
    value: str | int | None = None
    source_line_ids: list[int] = Field(default_factory=list)
    source_bboxes: list[list[list[float]]] = Field(
        default_factory=list,
        description="Filled by backend from source_line_ids, not by the LLM.",
    )
    confidence: Confidence = "low"
    raw_text: str | None = None
    corrected_text: str | None = None
    vlm_raw_text: str | None = None
    mapping_status: Literal[
        "mapped_to_pipeline",
        "pipeline_corrected_by_vlm",
        "pipeline_preferred",
        "vlm_only_no_bbox",
        "not_found",
        "conflict",
    ] = "not_found"
    reason: str = ""


class FinalInvoiceFields(LooseBaseModel):
    shop_name: FinalMappedField = Field(default_factory=FinalMappedField)
    merchant_address: FinalMappedField = Field(default_factory=FinalMappedField)
    merchant_phone: FinalMappedField = Field(default_factory=FinalMappedField)
    invoice_no: FinalMappedField = Field(default_factory=FinalMappedField)
    invoice_date: FinalMappedField = Field(default_factory=FinalMappedField)
    invoice_time: FinalMappedField = Field(default_factory=FinalMappedField)
    cashier: FinalMappedField = Field(default_factory=FinalMappedField)
    total_amount: FinalMappedField = Field(default_factory=FinalMappedField)
    payment_method: FinalMappedField = Field(default_factory=FinalMappedField)


class MappingWarning(LooseBaseModel):
    type: str
    message: str
    source_line_ids: list[int] = Field(default_factory=list)
    field_names: list[str] = Field(default_factory=list)


class FinalInvoiceExtraction(LooseBaseModel):
    document_id: str
    document_type: DocumentType = "unknown"
    fields: FinalInvoiceFields = Field(default_factory=FinalInvoiceFields)
    canonical_text: str = ""
    warnings: list[MappingWarning] = Field(default_factory=list)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read invoice text with Vintern VLM, then map it to OCR pipeline lines "
            "with an Ollama LLM."
        )
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--input-json",
        type=Path,
        help="One OCR pipeline JSON file.",
    )
    input_group.add_argument(
        "--input-json-dir",
        type=Path,
        help="Directory containing OCR pipeline JSON files.",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=None,
        help=(
            "Optional image directory. When omitted, image path is read from the OCR "
            "JSON using --image-field with fallback fields."
        ),
    )
    parser.add_argument(
        "--image-field",
        choices=["oriented_path", "deskewed_path", "input_path"],
        default="oriented_path",
        help="Preferred image path field in the OCR JSON.",
    )
    parser.add_argument(
        "--pipeline-txt-dir",
        type=Path,
        default=None,
        help=(
            "Optional txt directory to fill pipeline line text when JSON line text is empty, "
            "for example outputs/invoice_ocr_recognition_only/txt."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/vlm_ocr_mapping"),
        help="Directory for VLM text and mapping JSON outputs.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Process only first N JSON files.")
    parser.add_argument(
        "--reuse-vlm-json",
        action="store_true",
        help="Reuse existing output-dir/vlm_json/<document_id>.json instead of running VLM.",
    )
    parser.add_argument(
        "--reuse-vlm-raw",
        action="store_true",
        help="Reuse existing output-dir/vlm_raw/<document_id>.raw.txt and re-normalize it.",
    )

    parser.add_argument("--vlm-model", default=DEFAULT_VLM_MODEL, help="Hugging Face VLM model id.")
    parser.add_argument(
        "--device",
        default="auto",
        help=(
            "VLM device: auto, cuda, cuda:0, mps, or cpu. "
            "auto uses CUDA when available, otherwise CPU; pass mps explicitly to try Apple GPU."
        ),
    )
    parser.add_argument(
        "--torch-dtype",
        choices=["auto", "bfloat16", "float16", "float32"],
        default="auto",
        help="Torch dtype for the VLM.",
    )
    parser.add_argument(
        "--disable-mps-fallback",
        action="store_true",
        help="Do not retry on CPU when the first VLM attempt fails on Apple MPS.",
    )
    parser.add_argument("--input-size", type=int, default=448, help="Vintern image tile size.")
    parser.add_argument("--max-tiles", type=int, default=6, help="Max image tiles for Vintern.")
    parser.add_argument(
        "--vlm-prompt",
        default=None,
        help="Optional prompt sent to the VLM. Defaults to the selected --vlm-output-mode prompt.",
    )
    parser.add_argument(
        "--vlm-output-mode",
        choices=["markdown", "json"],
        default="markdown",
        help=(
            "VLM response shape. markdown is more stable for small VLMs; json keeps the old strict "
            "schema prompt."
        ),
    )
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)

    parser.add_argument(
        "--skip-mapping",
        action="store_true",
        help="Only run VLM OCR; do not call Ollama for mapping.",
    )
    parser.add_argument(
        "--mapping-mode",
        choices=["heuristic", "ollama"],
        default="ollama",
        help="Use deterministic bbox mapping or Ollama mapping.",
    )
    parser.add_argument("--llm-model", default=DEFAULT_OLLAMA_MODEL, help="Ollama model for mapping.")
    parser.add_argument(
        "--ollama-url",
        default="http://localhost:11434/api/chat",
        help="Ollama chat API URL.",
    )
    parser.add_argument(
        "--max-pipeline-lines",
        type=int,
        default=180,
        help="Max pipeline OCR lines to send to the mapping LLM.",
    )
    return parser.parse_args()


def collect_json_paths(input_json: Path | None, input_json_dir: Path | None, limit: int | None) -> list[Path]:
    if input_json is not None:
        paths = [input_json]
    elif input_json_dir is not None:
        paths = sorted(input_json_dir.glob("*.json"))
    else:
        paths = []

    if limit is not None:
        paths = paths[:limit]
    if not paths:
        raise RuntimeError("No OCR JSON files found.")
    return paths


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_image_path(
    ocr_payload: dict[str, Any],
    ocr_json_path: Path,
    image_dir: Path | None,
    preferred_field: str,
) -> Path:
    document_id = ocr_json_path.stem
    if image_dir is not None:
        for ext in IMAGE_EXTS:
            candidate = image_dir / f"{document_id}{ext}"
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"No image found for {document_id} in {image_dir}")

    fallback_fields = [preferred_field, "oriented_path", "deskewed_path", "input_path"]
    seen: set[str] = set()
    for field in fallback_fields:
        if field in seen:
            continue
        seen.add(field)
        value = ocr_payload.get(field)
        if value:
            candidate = Path(str(value))
            if candidate.exists():
                return candidate
    raise FileNotFoundError(
        f"Cannot resolve image path for {ocr_json_path}. "
        "Pass --image-dir or check oriented_path/deskewed_path/input_path."
    )


def load_pipeline_lines(
    ocr_payload: dict[str, Any],
    document_id: str,
    txt_dir: Path | None,
    max_lines: int,
) -> list[dict[str, Any]]:
    raw_lines = list(ocr_payload.get("lines", []))[:max_lines]
    txt_fallback = load_txt_fallback(document_id, txt_dir)
    lines: list[dict[str, Any]] = []

    for index, line in enumerate(raw_lines):
        line_no = int(line.get("line_no", index + 1))
        text = str(line.get("text") or "").strip()
        if not text and index < len(txt_fallback):
            text = txt_fallback[index].strip()
        if not text:
            continue
        lines.append(
            {
                "line_id": line_no,
                "text": text,
                "det_score": line.get("score"),
            }
        )
    return lines


def load_txt_fallback(document_id: str, txt_dir: Path | None) -> list[str]:
    if txt_dir is None:
        return []
    txt_path = txt_dir / f"{document_id}.txt"
    if not txt_path.exists():
        return []
    return txt_path.read_text(encoding="utf-8").splitlines()


def build_line_map(ocr_payload: dict[str, Any]) -> dict[int, dict[str, Any]]:
    line_map: dict[int, dict[str, Any]] = {}
    for index, line in enumerate(ocr_payload.get("lines", [])):
        line_no = int(line.get("line_no", index + 1))
        line_map[line_no] = line
    return line_map


def ensure_output_dirs(output_dir: Path) -> dict[str, Path]:
    dirs = {
        "vlm_raw": output_dir / "vlm_raw",
        "vlm_json": output_dir / "vlm_json",
        "llm_raw": output_dir / "llm_raw",
        "json": output_dir / "json",
    }
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    return dirs


class VinternReader:
    def __init__(
        self,
        model_id: str,
        device: str,
        torch_dtype: str,
        input_size: int,
        max_tiles: int,
    ) -> None:
        self.model_id = model_id
        self.input_size = input_size
        self.max_tiles = max_tiles

        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = self._resolve_device(device)
        self.dtype = self._resolve_dtype(torch_dtype)

        kwargs: dict[str, Any] = {
            "low_cpu_mem_usage": True,
            "trust_remote_code": True,
            "use_flash_attn": False,
        }
        if self.dtype is not torch.float32:
            kwargs["torch_dtype"] = self.dtype

        self.model = AutoModel.from_pretrained(model_id, **kwargs).eval().to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            trust_remote_code=True,
            use_fast=False,
        )

    def read_text(
        self,
        image_path: Path,
        prompt: str,
        max_new_tokens: int,
        num_beams: int,
        repetition_penalty: float,
    ) -> str:
        pixel_values = load_vintern_image(
            image_path,
            input_size=self.input_size,
            max_tiles=self.max_tiles,
        ).to(device=self.device, dtype=self.dtype)
        generation_config = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "num_beams": num_beams,
            "repetition_penalty": repetition_penalty,
        }
        with self.torch.inference_mode():
            response = self.model.chat(
                self.tokenizer,
                pixel_values,
                prompt,
                generation_config,
                history=None,
                return_history=False,
            )
        if isinstance(response, tuple):
            response = response[0]
        return str(response).strip()

    def _resolve_device(self, device: str) -> str:
        if device != "auto":
            return device
        if self.torch.cuda.is_available():
            return "cuda"
        if getattr(self.torch.backends, "mps", None) and self.torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _resolve_dtype(self, torch_dtype: str) -> Any:
        if torch_dtype == "bfloat16":
            return self.torch.bfloat16
        if torch_dtype == "float16":
            return self.torch.float16
        if torch_dtype == "float32":
            return self.torch.float32
        if self.device.startswith("cuda"):
            return self.torch.bfloat16
        if self.device == "mps":
            return self.torch.float16
        return self.torch.float32


class EraXReader:
    def __init__(
        self,
        model_id: str,
        device: str,
        torch_dtype: str,
        input_size: int,
        max_tiles: int,
    ) -> None:
        self.model_id = model_id
        self.input_size = input_size
        self.max_tiles = max_tiles

        import torch
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        self.torch = torch
        self.device = self._resolve_device(device)
        self.dtype = self._resolve_dtype(torch_dtype)
        min_pixels = input_size * input_size
        max_pixels = min_pixels * max(1, max_tiles)
        self.processor = AutoProcessor.from_pretrained(
            model_id,
            trust_remote_code=True,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )

        kwargs: dict[str, Any] = {
            "device_map": None,
            "attn_implementation": "eager",
        }
        if self.dtype is not None:
            kwargs["torch_dtype"] = self.dtype

        self.model = Qwen2VLForConditionalGeneration.from_pretrained(model_id, **kwargs).eval()
        self.model.to(self.device)

    def read_text(
        self,
        image_path: Path,
        prompt: str,
        max_new_tokens: int,
        num_beams: int,
        repetition_penalty: float,
    ) -> str:
        from qwen_vl_utils import process_vision_info

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": str(image_path)},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self.device)
        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "num_beams": num_beams,
            "repetition_penalty": repetition_penalty,
        }
        with self.torch.inference_mode():
            generated_ids = self.model.generate(**inputs, **generation_kwargs)
        trimmed_ids = [
            output_ids[len(input_ids) :]
            for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            trimmed_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return str(output_text[0]).strip()

    def _resolve_device(self, device: str) -> str:
        if device != "auto":
            return device
        if self.torch.cuda.is_available():
            return "cuda"
        if getattr(self.torch.backends, "mps", None) and self.torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _resolve_dtype(self, torch_dtype: str) -> Any:
        if torch_dtype == "bfloat16":
            return self.torch.bfloat16
        if torch_dtype == "float16":
            return self.torch.float16
        if torch_dtype == "float32":
            return self.torch.float32
        if self.device.startswith("cuda"):
            return self.torch.bfloat16
        if self.device == "mps":
            return self.torch.float16
        return self.torch.bfloat16


def build_vlm_reader(
    model_id: str,
    device: str,
    torch_dtype: str,
    input_size: int,
    max_tiles: int,
) -> VinternReader | EraXReader:
    model_id_lower = model_id.lower()
    if "erax-vl" in model_id_lower or "qwen2-vl" in model_id_lower:
        return EraXReader(
            model_id=model_id,
            device=device,
            torch_dtype=torch_dtype,
            input_size=input_size,
            max_tiles=max_tiles,
    )
    return VinternReader(
        model_id=model_id,
        device=device,
        torch_dtype=torch_dtype,
        input_size=input_size,
        max_tiles=max_tiles,
    )


def cpu_fallback_dtype(reader: VinternReader | EraXReader) -> str:
    if isinstance(reader, EraXReader):
        return "bfloat16"
    return "float32"


def load_vintern_image(image_file: Path, input_size: int, max_tiles: int) -> Any:
    import torch
    import torchvision.transforms as transforms
    from PIL import Image
    from torchvision.transforms.functional import InterpolationMode

    imagenet_mean = (0.485, 0.456, 0.406)
    imagenet_std = (0.229, 0.224, 0.225)
    transform = transforms.Compose(
        [
            transforms.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            transforms.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ]
    )
    image = Image.open(image_file).convert("RGB")
    images = dynamic_preprocess(
        image,
        image_size=input_size,
        use_thumbnail=True,
        max_num=max_tiles,
    )
    pixel_values = [transform(image_item) for image_item in images]
    return torch.stack(pixel_values)


def dynamic_preprocess(
    image: Any,
    min_num: int = 1,
    max_num: int = 12,
    image_size: int = 448,
    use_thumbnail: bool = False,
) -> list[Any]:
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height
    target_ratios = set(
        (i, j)
        for n in range(min_num, max_num + 1)
        for i in range(1, n + 1)
        for j in range(1, n + 1)
        if min_num <= i * j <= max_num
    )
    target_ratios = sorted(target_ratios, key=lambda item: item[0] * item[1])
    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio,
        target_ratios,
        orig_width,
        orig_height,
        image_size,
    )

    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]
    resized_img = image.resize((target_width, target_height))
    processed_images = []

    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size,
        )
        processed_images.append(resized_img.crop(box))

    if use_thumbnail and len(processed_images) != 1:
        processed_images.append(image.resize((image_size, image_size)))
    return processed_images


def find_closest_aspect_ratio(
    aspect_ratio: float,
    target_ratios: list[tuple[int, int]],
    width: int,
    height: int,
    image_size: int,
) -> tuple[int, int]:
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def schema_text(model_cls: type[BaseModel]) -> str:
    return json.dumps(model_cls.model_json_schema(), ensure_ascii=False, indent=2)


def build_vlm_prompt(document_id: str, output_mode: str = "markdown") -> str:
    if output_mode == "markdown":
        return build_vlm_markdown_prompt(document_id)
    return build_vlm_json_prompt(document_id)


def build_vlm_markdown_prompt(document_id: str) -> str:
    return f"""
<image>
Bạn là hệ thống đọc hóa đơn tiếng Việt từ ảnh.
Hãy trích xuất thông tin nhìn thấy trong ảnh.

Chỉ trả về duy nhất một bảng markdown, không giải thích, không code fence.
Bảng có đúng 2 cột: field và value.
Nếu không thấy field nào thì value để null.

Các field bắt buộc:
| field | value |
|---|---|
| ten_cua_hang | null |
| dia_chi | null |
| so_dien_thoai | null |
| ma_hoa_don | null |
| ngay | null |
| gio | null |
| thu_ngan | null |
| tong_tien | null |
| phuong_thuc_thanh_toan | null |

Gợi ý:
- ten_cua_hang là tên cửa hàng/quán/nhãn hiệu ở đầu hóa đơn.
- dia_chi là địa chỉ cửa hàng, thường nằm gần đầu hóa đơn, không lấy tên hàng hóa làm địa chỉ.
- ma_hoa_don là mã/số hóa đơn/giao dịch, thường cạnh Code, Số HĐ, Số GD, Receipt No.
- ngay giữ đúng ngày nhìn thấy hoặc chuẩn YYYY-MM-DD nếu chắc.
- gio giữ dạng HH:mm nếu thấy.
- tong_tien là số tiền cuối cùng khách cần trả.
- phuong_thuc_thanh_toan là tiền mặt, thẻ, chuyển khoản, ví điện tử hoặc nội dung nhìn thấy.

document_id: {document_id}
""".strip()


def build_vlm_json_prompt(document_id: str) -> str:
    compact_template = json.dumps(VIETNAMESE_FIELD_TEMPLATE, ensure_ascii=False, separators=(",", ":"))
    return f"""
<image>
Bạn là hệ thống đọc hóa đơn tiếng Việt.
Chỉ trả JSON hợp lệ, không markdown, không giải thích.
Chỉ lấy đúng các trường trong JSON mẫu, không thêm trường khác.
Nếu không thấy trường nào thì để null.
ten_cua_hang là tên cửa hàng/quán/nhãn hiệu ở đầu hóa đơn, ví dụ Joma, Vincommerce.
ma_hoa_don là mã/số hóa đơn, thường cạnh nhãn Code, Số HĐ, Receipt No.
ngay trả YYYY-MM-DD nếu đọc được. gio trả HH:mm nếu đọc được.
tong_tien trả số nguyên VND, bỏ dấu chấm/phẩy ngăn cách hàng nghìn.
phuong_thuc_thanh_toan trả tiền mặt, thẻ, chuyển khoản, ví điện tử hoặc nội dung nhìn thấy.
JSON mẫu cho document_id {document_id}:
{compact_template}
""".strip()


def parse_pydantic_json(
    content: str,
    model_cls: type[BaseModel],
    raw_path: Path | None = None,
) -> BaseModel:
    try:
        data = parse_json_object(content)
    except Exception as exc:
        suffix = f" Raw response: {raw_path}" if raw_path else ""
        raise RuntimeError(
            f"{model_cls.__name__} parse failed. Expected JSON object.{suffix} {exc}"
        ) from exc
    if model_cls is FinalInvoiceExtraction:
        data = sanitize_final_payload(data)
    try:
        return model_cls.model_validate(data)
    except ValidationError as exc:
        suffix = f" Raw response: {raw_path}" if raw_path else ""
        raise RuntimeError(
            f"{model_cls.__name__} validation failed: {exc}.{suffix}"
        ) from exc


def sanitize_final_payload(data: dict[str, Any]) -> dict[str, Any]:
    fields = data.get("fields")
    if not isinstance(fields, dict):
        return data
    allowed = set(TARGET_FIELDS)
    for field_name in list(fields.keys()):
        if field_name not in allowed:
            fields.pop(field_name, None)
            continue
        if isinstance(fields[field_name], dict):
            fields[field_name].pop("source_bboxes", None)
    return data


def parse_vlm_extraction(
    content: str,
    document_id: str,
    raw_path: Path | None = None,
) -> VlmInvoiceExtraction:
    try:
        data = parse_json_object(content)
    except Exception as exc:
        suffix = f" Raw response: {raw_path}" if raw_path else ""
        raise RuntimeError(
            f"VlmInvoiceExtraction parse failed. Expected JSON object.{suffix} {exc}"
        ) from exc

    normalized = normalize_vlm_payload(data, document_id)
    try:
        return VlmInvoiceExtraction.model_validate(normalized)
    except ValidationError as exc:
        suffix = f" Raw response: {raw_path}" if raw_path else ""
        raise RuntimeError(
            f"VlmInvoiceExtraction validation failed after normalization: {exc}.{suffix}"
        ) from exc


def parse_vlm_response(
    content: str,
    document_id: str,
    output_mode: str,
    raw_path: Path | None = None,
) -> VlmInvoiceExtraction:
    if output_mode == "json":
        return parse_vlm_extraction(content, document_id, raw_path=raw_path)

    markdown_fields = parse_vlm_markdown_fields(content)
    if markdown_fields:
        normalized = normalize_vlm_payload(markdown_fields, document_id)
        try:
            return VlmInvoiceExtraction.model_validate(normalized)
        except ValidationError as exc:
            suffix = f" Raw response: {raw_path}" if raw_path else ""
            raise RuntimeError(
                f"VlmInvoiceExtraction validation failed after markdown normalization: {exc}.{suffix}"
            ) from exc

    return parse_vlm_extraction(content, document_id, raw_path=raw_path)


def parse_vlm_markdown_fields(content: str) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or not line.startswith("|") or "|" not in line[1:]:
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) < 2:
            continue
        key, value = cells[0], cells[1]
        key_norm = normalize_text(key).replace(" ", "_")
        value = clean_markdown_value(value)
        if key_norm in {"field", "truong", "ten_truong"}:
            continue
        if set(key_norm) <= {"-", ":"} or not key_norm:
            continue
        fields[key_norm] = value

    if fields:
        return fields

    for raw_line in content.splitlines():
        if ":" not in raw_line:
            continue
        key, value = raw_line.split(":", 1)
        key_norm = normalize_text(key).replace(" ", "_")
        if not key_norm:
            continue
        fields[key_norm] = clean_markdown_value(value)
    return fields


def clean_markdown_value(value: str) -> str | None:
    value = value.strip().strip("`").strip()
    if value.lower() in {"", "null", "none", "n/a", "na", "-", "khong", "không", "khong co", "không có"}:
        return None
    return value


def normalize_vlm_payload(data: dict[str, Any], document_id: str) -> dict[str, Any]:
    data = normalize_keys(data)
    if "fields" in data and isinstance(data["fields"], dict):
        normalized = dict(data)
        normalized["document_id"] = str(normalized.get("document_id") or document_id)
        normalized["document_type"] = normalize_document_type(normalized)
        normalized["fields"] = normalize_vlm_fields(normalize_keys(normalized["fields"]), data)
        normalized["warnings"] = normalize_warnings(normalized.get("warnings"))
        return normalized

    return {
        "document_id": str(data.get("document_id") or document_id),
        "document_type": normalize_document_type(data),
        "fields": normalize_vlm_fields(data, data),
        "warnings": normalize_warnings(data.get("warnings")),
    }


def normalize_vlm_fields(raw_fields: dict[str, Any], full_payload: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for field_name, aliases in VLM_FIELD_ALIASES.items():
        value = first_present(raw_fields, aliases)
        result[field_name] = make_vlm_field(field_name, value)

    if result["merchant_address"]["value"] is None:
        address = first_present(full_payload, ("address", "store_address", "seller_address"))
        result["merchant_address"] = make_vlm_field("merchant_address", address)

    return result


def normalize_keys(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key).strip().lower(): normalize_keys(item) for key, item in value.items()}
    if isinstance(value, list):
        return [normalize_keys(item) for item in value]
    return value


def first_present(source: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in source and source[key] not in ("", [], {}):
            return source[key]
    return None


def make_vlm_field(field_name: str, value: Any) -> dict[str, Any]:
    if isinstance(value, dict) and any(
        key in value for key in ("value", "raw_text", "corrected_text", "confidence")
    ):
        normalized = dict(value)
        normalized.setdefault("value", None)
        normalized.setdefault("raw_text", stringify_value(normalized.get("value")))
        normalized.setdefault("corrected_text", stringify_value(normalized.get("value")))
        normalized["confidence"] = normalize_confidence(normalized.get("confidence"))
        normalized["value"] = normalize_field_value(field_name, normalized.get("value"))
        return normalized

    normalized_value = normalize_field_value(field_name, value)
    raw_text = stringify_value(value)
    return {
        "value": normalized_value,
        "raw_text": raw_text,
        "corrected_text": stringify_value(normalized_value),
        "confidence": "medium" if normalized_value is not None else "low",
    }


def normalize_field_value(field_name: str, value: Any) -> str | int | None:
    if value is None or value == "":
        return None
    if field_name == "merchant_address" and isinstance(value, dict):
        parts = [str(item).strip() for item in value.values() if str(item).strip()]
        return ", ".join(parts) if parts else None
    if field_name == "invoice_date":
        return normalize_date(str(value))
    if field_name == "invoice_time":
        return normalize_time(str(value))
    if field_name == "invoice_no":
        return normalize_invoice_no(str(value))
    if field_name == "total_amount":
        return normalize_amount(value)
    if field_name == "payment_method":
        return normalize_payment_method(str(value))
    if isinstance(value, (dict, list)):
        return stringify_value(value)
    return str(value).strip()


def normalize_date(value: str) -> str | None:
    text = value.strip()
    iso_match = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", text)
    if iso_match:
        year, month, day = iso_match.groups()
        return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"
    match = re.search(r"(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})", text)
    if not match:
        return text or None
    day, month, year = match.groups()
    if len(year) == 2:
        year = f"20{year}"
    return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"


def normalize_time(value: str) -> str | None:
    match = re.search(r"(\d{1,2}):(\d{2})", value)
    if not match:
        return None
    hour, minute = match.groups()
    return f"{int(hour):02d}:{int(minute):02d}"


def normalize_invoice_no(value: str) -> str | None:
    text = value.strip()
    label_match = re.search(
        r"(?:s[oố]\s*(?:gd|giao\s*d[iị]ch)?|m[aã]\s*(?:h[oó]a\s*[dđ][oơ]n|gd)|code)\s*[:#-]?\s*([A-Za-z0-9]+)",
        text,
        flags=re.IGNORECASE,
    )
    if label_match:
        return label_match.group(1)
    alpha_digit_runs = re.findall(r"[A-Za-z]*\d[A-Za-z0-9]*", text)
    alpha_digit_runs = [item for item in alpha_digit_runs if len(re.sub(r"\D", "", item)) >= 4]
    if alpha_digit_runs:
        return max(alpha_digit_runs, key=len)
    digit_runs = re.findall(r"\d{4,}", text)
    if digit_runs:
        return max(digit_runs, key=len)
    return text or None


def normalize_amount(value: Any) -> int | None:
    if isinstance(value, int):
        return value
    digits = re.sub(r"[^\d]", "", str(value))
    return int(digits) if digits else None


def normalize_payment_method(value: str) -> PaymentMethod | None:
    text = value.lower()
    if "credit" in text:
        return "credit_card"
    if "card" in text or "thẻ" in text:
        return "card"
    if "cash" in text or "tiền mặt" in text:
        return "cash"
    if "bank" in text or "transfer" in text or "chuyển khoản" in text:
        return "bank_transfer"
    if "wallet" in text or "momo" in text or "zalo" in text or "ví" in text:
        return "e_wallet"
    return "other" if value.strip() else None


def normalize_document_type(data: dict[str, Any]) -> DocumentType:
    value = str(data.get("document_type") or "").strip()
    if value in ("retail_receipt", "vat_invoice", "sales_invoice", "unknown"):
        return value  # type: ignore[return-value]
    if data.get("vat_invoice") is True:
        return "vat_invoice"
    return "unknown"


def normalize_confidence(value: Any) -> Confidence:
    if value in ("high", "medium", "low"):
        return value
    return "low"


def normalize_warnings(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if value:
        return [str(value)]
    return []


def stringify_value(value: Any) -> str | None:
    if value is None or value == "":
        return None
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        return ", ".join(str(item).strip() for item in value.values() if str(item).strip())
    if isinstance(value, list):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def build_mapping_messages(
    document_id: str,
    pipeline_lines: list[dict[str, Any]],
    vlm_extraction: VlmInvoiceExtraction,
    vlm_raw_response: str,
) -> list[dict[str, str]]:
    schema = schema_text(FinalInvoiceExtraction)
    system = """
Bạn là hệ thống đối soát OCR hóa đơn tiếng Việt cho UI có hover bbox.

Nhiệm vụ:
- Nhận output thô do VLM đọc từ ảnh hóa đơn, thường là bảng markdown.
- Nhận thêm vlm_extraction đã normalize từ output thô đó.
- Map từng field đó về các dòng pipeline_lines có bbox.
- Trả final extraction JSON để frontend hover field nào thì backend có source_line_ids để lấy bbox.

Quy tắc:
- Chỉ dùng vlm_raw_response, vlm_extraction và pipeline_lines được cung cấp.
- source_line_ids chỉ được chứa line_id có trong pipeline_lines.
- Không trả bbox/tọa độ. Backend sẽ tự attach source_bboxes từ source_line_ids.
- Không map địa chỉ vào dòng tên hàng/sản phẩm; địa chỉ thường nằm ở phần header trước khu vực hàng hóa.
- total_amount ưu tiên dòng gần nhãn "Tổng cộng", "Tổng thanh toán", "Phải thanh toán"; tránh lấy đơn giá sản phẩm.
- invoice_no ưu tiên mã cạnh "Số GD", "Số HĐ", "Code", "Receipt No"; không lấy năm trong ngày làm mã hóa đơn.
- invoice_date và invoice_time có thể cùng nằm trên một dòng OCR.
- Nếu field có trong VLM và match được dòng pipeline: mapping_status="mapped_to_pipeline".
- Nếu VLM sửa lỗi pipeline rõ ràng: mapping_status="pipeline_corrected_by_vlm".
- Nếu pipeline rõ hơn VLM: mapping_status="pipeline_preferred".
- Nếu VLM bỏ sót field nhưng pipeline_lines có rõ, vẫn được điền từ pipeline và mapping_status="pipeline_preferred".
- shop_name là tên shop/quán/thương hiệu, thường nằm ở các dòng đầu, ví dụ "Joma", "Bakery", "café" có thể ghép thành "Joma Bakery café".
- Chỉ trả các field trong output schema, không thêm field khác.
- Nếu VLM thấy field nhưng không map được dòng pipeline: mapping_status="vlm_only_no_bbox", source_line_ids=[].
- Nếu hai nguồn mâu thuẫn và không chắc: mapping_status="conflict", confidence="low".
- Nếu không tìm thấy field: value=null, source_line_ids=[], mapping_status="not_found".
- raw_text là text gốc từ pipeline_lines nếu map được, ngược lại là text VLM.
- vlm_raw_text là raw_text của VLM field.
- corrected_text là text đã sửa nhẹ và sẽ hiển thị cho user nếu value chưa đủ biểu đạt.
- Chỉ trả về JSON hợp lệ, không markdown, không giải thích ngoài JSON.
""".strip()
    user = {
        "document_id": document_id,
        "pipeline_lines": pipeline_lines,
        "vlm_raw_response": vlm_raw_response,
        "vlm_extraction": vlm_extraction.model_dump(mode="json"),
        "output_json_schema": json.loads(schema),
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
        "options": {"temperature": 0.0},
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
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Ollama returned HTTP {exc.code} for model {model}. "
            f"Pull/check the model first. Response: {detail}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Cannot reach Ollama at {url}. Start Ollama and pull the model first."
        ) from exc

    content = payload.get("message", {}).get("content", "")
    if not content:
        raise RuntimeError(f"Ollama returned no message content: {payload}")
    return content


def parse_json_object(content: str) -> dict[str, Any]:
    if not content.strip():
        raise RuntimeError("Model returned an empty response; expected a JSON object.")
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        start = content.find("{")
        end = content.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(content[start : end + 1])
            except json.JSONDecodeError as exc:
                snippet = content[:300].replace("\n", "\\n")
                raise RuntimeError(
                    f"Model returned invalid JSON object. First 300 chars: {snippet!r}"
                ) from exc
        snippet = content[:300].replace("\n", "\\n")
        raise RuntimeError(
            f"Model returned no JSON object. First 300 chars: {snippet!r}"
        )


def attach_source_bboxes(
    extraction: FinalInvoiceExtraction,
    line_map: dict[int, dict[str, Any]],
) -> FinalInvoiceExtraction:
    for field in extraction.fields.model_dump().keys():
        mapped_field = getattr(extraction.fields, field)
        mapped_field.source_bboxes = [
            line_map[line_id]["polygon"]
            for line_id in mapped_field.source_line_ids
            if line_id in line_map and "polygon" in line_map[line_id]
        ]
    return extraction


def build_heuristic_extraction(
    document_id: str,
    vlm_extraction: VlmInvoiceExtraction,
    pipeline_lines: list[dict[str, Any]],
    line_map: dict[int, dict[str, Any]],
) -> FinalInvoiceExtraction:
    fields: dict[str, Any] = {}
    vlm_fields = vlm_extraction.fields
    for field_name in TARGET_FIELDS:
        vlm_field: VlmField = getattr(vlm_fields, field_name)
        value = vlm_field.value
        line_ids = heuristic_line_ids(field_name, value, pipeline_lines)
        pipeline_value = infer_pipeline_value(field_name, line_ids, pipeline_lines)
        pipeline_preferred_fields = {
            "merchant_phone",
            "invoice_no",
            "invoice_date",
            "invoice_time",
            "total_amount",
            "payment_method",
        }
        if field_name in pipeline_preferred_fields and pipeline_value is not None:
            value = pipeline_value
        elif value is None:
            value = pipeline_value
        elif not line_ids:
            fallback_ids = heuristic_line_ids(field_name, None, pipeline_lines)
            if fallback_ids:
                line_ids = fallback_ids
                pipeline_value = infer_pipeline_value(field_name, line_ids, pipeline_lines)
                if pipeline_value is not None:
                    value = pipeline_value
        confidence = vlm_field.confidence if vlm_field.value is not None else "low"
        if line_ids and value is not None and confidence == "low":
            confidence = "medium"
        fields[field_name] = {
            "value": value,
            "source_line_ids": line_ids,
            "confidence": confidence if value is not None else "low",
            "raw_text": joined_line_text(line_ids, pipeline_lines) or vlm_field.raw_text,
            "corrected_text": stringify_value(value),
            "vlm_raw_text": vlm_field.raw_text,
            "mapping_status": "mapped_to_pipeline" if line_ids else "vlm_only_no_bbox",
            "reason": "heuristic mapping",
        }

    extraction = FinalInvoiceExtraction.model_validate(
        {
            "document_id": document_id,
            "document_type": vlm_extraction.document_type,
            "fields": fields,
            "canonical_text": "\n".join(line["text"] for line in pipeline_lines),
            "warnings": [],
        }
    )
    return attach_source_bboxes(extraction, line_map)


def repair_final_extraction(
    extraction: FinalInvoiceExtraction,
    vlm_extraction: VlmInvoiceExtraction,
    pipeline_lines: list[dict[str, Any]],
) -> FinalInvoiceExtraction:
    valid_line_ids = {int(line["line_id"]) for line in pipeline_lines}
    pipeline_preferred_fields = {
        "merchant_phone",
        "invoice_no",
        "invoice_date",
        "invoice_time",
        "total_amount",
        "payment_method",
    }
    for field_name in TARGET_FIELDS:
        mapped_field: FinalMappedField = getattr(extraction.fields, field_name)
        vlm_field: VlmField = getattr(vlm_extraction.fields, field_name)
        mapped_field.source_line_ids = unique(
            [line_id for line_id in mapped_field.source_line_ids if line_id in valid_line_ids]
        )

        if field_name == "shop_name" and mapped_field.source_line_ids:
            if not shop_line_ids_are_safe(mapped_field.source_line_ids, pipeline_lines):
                mapped_field.source_line_ids = heuristic_line_ids(
                    field_name,
                    vlm_field.value,
                    pipeline_lines,
                )
        if field_name == "merchant_address" and mapped_field.source_line_ids:
            if not address_line_ids_are_safe(mapped_field.source_line_ids, pipeline_lines):
                mapped_field.source_line_ids = heuristic_line_ids(
                    field_name,
                    stringify_value(mapped_field.value) or vlm_field.raw_text,
                    pipeline_lines,
                )
        if field_name == "cashier" and mapped_field.source_line_ids:
            if not cashier_line_ids_are_safe(mapped_field.source_line_ids, pipeline_lines):
                mapped_field.source_line_ids = heuristic_line_ids(
                    field_name,
                    stringify_value(mapped_field.value) or vlm_field.raw_text,
                    pipeline_lines,
                )
        if field_name == "total_amount":
            amount_ids = total_amount_lines(vlm_field.value or mapped_field.value, pipeline_lines)
            if amount_ids:
                mapped_field.source_line_ids = amount_ids

        if not mapped_field.source_line_ids:
            fallback_ids = heuristic_line_ids(field_name, mapped_field.value or vlm_field.value, pipeline_lines)
            if fallback_ids:
                mapped_field.source_line_ids = fallback_ids
                if mapped_field.mapping_status in ("not_found", "vlm_only_no_bbox"):
                    mapped_field.mapping_status = "pipeline_preferred"

        pipeline_value = infer_pipeline_value(field_name, mapped_field.source_line_ids, pipeline_lines)
        if field_name in pipeline_preferred_fields | {"shop_name", "merchant_address"} and pipeline_value is not None:
            mapped_field.value = pipeline_value
        elif mapped_field.value is None and pipeline_value is not None:
            mapped_field.value = pipeline_value

        raw_text = joined_line_text(mapped_field.source_line_ids, pipeline_lines)
        if raw_text:
            mapped_field.raw_text = raw_text
        if mapped_field.value is not None:
            mapped_field.corrected_text = stringify_value(mapped_field.value)
            if mapped_field.confidence == "low":
                mapped_field.confidence = "medium"
        mapped_field.vlm_raw_text = mapped_field.vlm_raw_text or vlm_field.raw_text
    return extraction


def address_line_ids_are_safe(line_ids: list[int], pipeline_lines: list[dict[str, Any]]) -> bool:
    lookup = {int(line["line_id"]): str(line["text"]) for line in pipeline_lines}
    for line_id in line_ids:
        text = lookup.get(line_id, "")
        normalized = normalize_text(text)
        if is_content_boundary(normalized) or not looks_like_header_address(text):
            return False
    return True


def shop_line_ids_are_safe(line_ids: list[int], pipeline_lines: list[dict[str, Any]]) -> bool:
    lookup = {int(line["line_id"]): str(line["text"]) for line in pipeline_lines}
    for line_id in line_ids:
        text = lookup.get(line_id, "")
        normalized = normalize_text(text)
        if is_content_boundary(normalized) or looks_like_header_address(text):
            return False
        if re.search(r"\d", normalized) and len(normalized.split()) > 2:
            return False
    return bool(line_ids)


def cashier_line_ids_are_safe(line_ids: list[int], pipeline_lines: list[dict[str, Any]]) -> bool:
    lookup = {int(line["line_id"]): str(line["text"]) for line in pipeline_lines}
    for line_id in line_ids:
        text = normalize_text(lookup.get(line_id, ""))
        if "thu ngan" in text or "cashier" in text or "nhan vien" in text:
            return True
    return False


def heuristic_line_ids(
    field_name: str,
    value: str | int | None,
    pipeline_lines: list[dict[str, Any]],
) -> list[int]:
    if field_name == "shop_name":
        ids = best_value_lines(value, pipeline_lines[:8], threshold=0.45)
        return ids or infer_shop_name_lines(pipeline_lines)
    if field_name == "merchant_address":
        ids = best_address_value_lines(value, pipeline_lines)
        return ids or infer_address_lines(pipeline_lines)
    if field_name == "merchant_phone":
        return first_regex_lines(pipeline_lines, r"\b0\d{8,11}\b")
    if field_name == "invoice_no":
        ids = best_value_lines(value, pipeline_lines, threshold=0.85)
        return ids or lines_after_label(pipeline_lines, ("code", "invoice no"))
    if field_name in ("invoice_date", "invoice_time"):
        return first_regex_lines(pipeline_lines, r"\d{1,2}[-/]\d{1,2}[-/]\d{2,4}.*\d{1,2}:\d{2}")
    if field_name == "cashier":
        ids = best_value_lines(value, pipeline_lines, threshold=0.7)
        return ids or lines_after_label(pipeline_lines, ("cashier",))
    if field_name == "total_amount":
        return total_amount_lines(value, pipeline_lines)
    if field_name == "payment_method":
        ids = best_value_lines(value, pipeline_lines, threshold=0.45)
        return ids or payment_method_lines(pipeline_lines) or lines_after_label(pipeline_lines, ("payment method",))
    return best_value_lines(value, pipeline_lines)


def best_value_lines(
    value: str | int | None,
    lines: list[dict[str, Any]],
    threshold: float = 0.65,
) -> list[int]:
    if value is None:
        return []
    value_norm = normalize_text(str(value))
    value_words = set(value_norm.split())
    matches: list[int] = []
    for line in lines:
        text_norm = normalize_text(str(line["text"]))
        if not text_norm or len(text_norm) <= 1:
            continue
        score = difflib.SequenceMatcher(None, value_norm, text_norm).ratio()
        words = set(text_norm.split())
        overlap = len(value_words & words) / max(1, min(len(value_words), len(words)))
        if text_norm in value_norm or value_norm in text_norm or score >= threshold or overlap >= threshold:
            matches.append(int(line["line_id"]))
    return unique(matches)


def infer_shop_name_lines(lines: list[dict[str, Any]]) -> list[int]:
    stop_words = {
        "invoice",
        "hoa don",
        "ngay ban",
        "code",
        "serve",
        "cashier",
        "quay",
        "hotline",
    }
    for line in lines[:10]:
        text = normalize_text(str(line["text"]))
        if not text or any(stop in text for stop in stop_words):
            continue
        if re.search(r"\d", text) and len(text.split()) > 2:
            continue
        return [int(line["line_id"])]
    return [int(lines[0]["line_id"])] if lines else []


def infer_address_lines(lines: list[dict[str, Any]]) -> list[int]:
    result: list[int] = []
    start_seen = False
    for line in lines[:12]:
        line_id = int(line["line_id"])
        raw = str(line["text"]).strip()
        text = normalize_text(raw)
        if not text:
            continue
        if not start_seen:
            if line_id in infer_shop_name_lines(lines):
                start_seen = True
            continue
        if re.search(r"\b0\d{8,11}\b", raw):
            break
        if is_content_boundary(text):
            break
        if looks_like_header_address(raw):
            result.append(line_id)
    return result


def best_address_value_lines(value: str | int | None, lines: list[dict[str, Any]]) -> list[int]:
    if value is None:
        return []
    header_lines: list[dict[str, Any]] = []
    for line in lines[:12]:
        text = normalize_text(str(line["text"]))
        if is_content_boundary(text):
            break
        header_lines.append(line)
    return best_value_lines(value, header_lines, threshold=0.42)


def is_content_boundary(text: str) -> bool:
    boundary_markers = (
        "invoice",
        "hoa don",
        "ten hang",
        "thanh tien",
        "tong so",
        "tong cong",
        "ngay ban",
        "code",
        "cashier",
        "thu ngan",
    )
    return any(marker in text for marker in boundary_markers)


def looks_like_header_address(text: str) -> bool:
    normalized = normalize_text(text)
    if normalize_amount(text) is not None and len(normalized.split()) <= 2:
        return False
    if re.match(r"^\d{8,}\b", normalized):
        return False
    address_markers = (
        "cho ",
        "so ",
        "to ",
        "khu ",
        "duong ",
        "pho ",
        "phuong ",
        "quan ",
        "tp ",
        "thanh pho ",
        "thi ",
        "phu ",
        "gia lam",
        "ngoc van",
        "hanoi",
        "ha noi",
        "west lake",
    )
    if any(marker in f"{normalized} " for marker in address_markers):
        return True
    words = normalized.split()
    return 3 <= len(words) <= 10 and not re.search(r"\d", normalized)


def first_regex_lines(lines: list[dict[str, Any]], pattern: str) -> list[int]:
    regex = re.compile(pattern, re.IGNORECASE)
    for line in lines:
        if regex.search(str(line["text"])):
            return [int(line["line_id"])]
    return []


def lines_after_label(lines: list[dict[str, Any]], labels: tuple[str, ...]) -> list[int]:
    normalized_labels = tuple(normalize_text(label) for label in labels)
    for index, line in enumerate(lines[:-1]):
        text = normalize_text(str(line["text"]))
        if any(label in text for label in normalized_labels):
            return [int(lines[index + 1]["line_id"])]
    return []


def total_amount_lines(value: str | int | None, lines: list[dict[str, Any]]) -> list[int]:
    amount = normalize_amount(value) if value is not None else None
    for index, line in enumerate(lines[:-1]):
        text = normalize_text(str(line["text"]))
        if text == "total" or "tong tien phai" in text or "tong thanh toan" in text:
            next_line = lines[index + 1]
            if amount is None or normalize_amount(next_line["text"]) == amount:
                return [int(next_line["line_id"])]
    for index, line in enumerate(lines[:-1]):
        text = normalize_text(str(line["text"]))
        if "gross total" in text or text == "tong cong":
            next_line = lines[index + 1]
            if amount is None or normalize_amount(next_line["text"]) == amount:
                return [int(next_line["line_id"])]
    return best_value_lines(amount, lines, threshold=0.95)


def payment_method_lines(lines: list[dict[str, Any]]) -> list[int]:
    for line in lines:
        text = normalize_text(str(line["text"]))
        if "tien mat" in text or "credit" in text or "card" in text or "the" == text:
            return [int(line["line_id"])]
    return []


def infer_pipeline_value(
    field_name: str,
    line_ids: list[int],
    pipeline_lines: list[dict[str, Any]],
) -> str | int | None:
    text = joined_line_text(line_ids, pipeline_lines)
    if not text:
        return None
    if field_name == "total_amount":
        return normalize_amount(text)
    if field_name == "payment_method":
        return normalize_payment_method(text)
    if field_name == "invoice_no":
        return normalize_invoice_no(text)
    if field_name == "invoice_date":
        return normalize_date(text)
    if field_name == "invoice_time":
        return normalize_time(text)
    return text


def joined_line_text(line_ids: list[int], pipeline_lines: list[dict[str, Any]]) -> str | None:
    lookup = {int(line["line_id"]): str(line["text"]) for line in pipeline_lines}
    parts = [lookup[line_id] for line_id in line_ids if line_id in lookup]
    return " ".join(parts) if parts else None


def normalize_text(text: str) -> str:
    text = text.lower().replace("đ", "d")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def unique(values: list[int]) -> list[int]:
    result: list[int] = []
    for value in values:
        if value not in result:
            result.append(value)
    return result


def main() -> None:
    args = parse_args()
    json_paths = collect_json_paths(args.input_json, args.input_json_dir, args.limit)
    dirs = ensure_output_dirs(args.output_dir)
    reader: VinternReader | EraXReader | None = None

    for ocr_json_path in json_paths:
        document_id = ocr_json_path.stem
        ocr_payload = load_json(ocr_json_path)
        line_map = build_line_map(ocr_payload)
        image_path = resolve_image_path(
            ocr_payload,
            ocr_json_path,
            args.image_dir,
            args.image_field,
        )
        vlm_raw_path = dirs["vlm_raw"] / f"{document_id}.raw.txt"
        vlm_json_path = dirs["vlm_json"] / f"{document_id}.json"

        if args.reuse_vlm_json and vlm_json_path.exists():
            vlm_extraction = VlmInvoiceExtraction.model_validate(load_json(vlm_json_path))
            vlm_raw_response = vlm_raw_path.read_text(encoding="utf-8") if vlm_raw_path.exists() else ""
            print(f"[VLM:reuse] {document_id}: {vlm_json_path}")
        elif args.reuse_vlm_raw and vlm_raw_path.exists():
            vlm_raw_response = vlm_raw_path.read_text(encoding="utf-8")
            vlm_extraction = parse_vlm_response(
                vlm_raw_response,
                document_id,
                args.vlm_output_mode,
                raw_path=vlm_raw_path,
            )
            vlm_json_path.write_text(
                json.dumps(vlm_extraction.model_dump(mode="json"), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"[VLM:raw] {document_id}: wrote {vlm_json_path}")
        else:
            if reader is None:
                reader = build_vlm_reader(
                    model_id=args.vlm_model,
                    device=args.device,
                    torch_dtype=args.torch_dtype,
                    input_size=args.input_size,
                    max_tiles=args.max_tiles,
                )
                print(f"[VLM] loaded {args.vlm_model} on {reader.device} ({reader.dtype})")
                if reader.device == "mps":
                    print(
                        "[WARN] MPS is enabled. If the VLM returns gibberish or parse fails, "
                        "the script will retry on CPU unless --disable-mps-fallback is set."
                    )
            vlm_prompt = args.vlm_prompt or build_vlm_prompt(document_id, args.vlm_output_mode)
            vlm_raw_response = ""
            try:
                vlm_raw_response = reader.read_text(
                    image_path=image_path,
                    prompt=vlm_prompt,
                    max_new_tokens=args.max_new_tokens,
                    num_beams=args.num_beams,
                    repetition_penalty=args.repetition_penalty,
                )
                vlm_raw_path.write_text(vlm_raw_response + "\n", encoding="utf-8")
                vlm_extraction = parse_vlm_response(
                    vlm_raw_response,
                    document_id,
                    args.vlm_output_mode,
                    raw_path=vlm_raw_path,
                )
            except Exception as exc:
                if reader.device != "mps" or args.disable_mps_fallback:
                    raise
                failed_raw_path = vlm_raw_path.with_suffix(".mps_failed.raw.txt")
                if vlm_raw_response:
                    failed_raw_path.write_text(vlm_raw_response + "\n", encoding="utf-8")
                print(f"[WARN] {document_id}: MPS VLM failed ({exc}). Retrying on CPU...")
                reader = build_vlm_reader(
                    model_id=args.vlm_model,
                    device="cpu",
                    torch_dtype=cpu_fallback_dtype(reader),
                    input_size=args.input_size,
                    max_tiles=args.max_tiles,
                )
                print(f"[VLM] reloaded {args.vlm_model} on {reader.device} ({reader.dtype})")
                vlm_raw_response = reader.read_text(
                    image_path=image_path,
                    prompt=vlm_prompt,
                    max_new_tokens=args.max_new_tokens,
                    num_beams=args.num_beams,
                    repetition_penalty=args.repetition_penalty,
                )
                vlm_raw_path.write_text(vlm_raw_response + "\n", encoding="utf-8")
                vlm_extraction = parse_vlm_response(
                    vlm_raw_response,
                    document_id,
                    args.vlm_output_mode,
                    raw_path=vlm_raw_path,
                )
            vlm_json_path.write_text(
                json.dumps(vlm_extraction.model_dump(mode="json"), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"[VLM] {document_id}: wrote {vlm_json_path}")

        pipeline_lines = load_pipeline_lines(
            ocr_payload,
            document_id,
            args.pipeline_txt_dir,
            args.max_pipeline_lines,
        )

        final_extraction: FinalInvoiceExtraction | None = None
        if not args.skip_mapping:
            if args.mapping_mode == "heuristic":
                final_extraction = build_heuristic_extraction(
                    document_id=document_id,
                    vlm_extraction=vlm_extraction,
                    pipeline_lines=pipeline_lines,
                    line_map=line_map,
                )
                print(f"[MAP:heuristic] {document_id}: mapped fields to {len(pipeline_lines)} pipeline lines")
            else:
                messages = build_mapping_messages(
                    document_id,
                    pipeline_lines,
                    vlm_extraction,
                    vlm_raw_response,
                )
                raw_mapping = call_ollama(args.ollama_url, args.llm_model, messages)
                (dirs["llm_raw"] / f"{document_id}.raw.txt").write_text(raw_mapping, encoding="utf-8")
                final_extraction = parse_pydantic_json(
                    raw_mapping,
                    FinalInvoiceExtraction,
                    raw_path=dirs["llm_raw"] / f"{document_id}.raw.txt",
                )
                final_extraction = repair_final_extraction(
                    final_extraction,
                    vlm_extraction,
                    pipeline_lines,
                )
                final_extraction = attach_source_bboxes(final_extraction, line_map)
                print(f"[MAP:ollama] {document_id}: mapped fields to {len(pipeline_lines)} pipeline lines")

        output_payload = {
            "document_id": document_id,
            "ocr_json_path": str(ocr_json_path),
            "image_path": str(image_path),
            "vlm_model": args.vlm_model,
            "vlm_output_mode": args.vlm_output_mode,
            "llm_model": None if args.skip_mapping else args.llm_model,
            "pipeline_lines": pipeline_lines,
            "vlm_raw_response": vlm_raw_response,
            "vlm_extraction": vlm_extraction.model_dump(mode="json"),
            "final_extraction": (
                None
                if final_extraction is None
                else final_extraction.model_dump(mode="json")
            ),
        }
        out_path = dirs["json"] / f"{document_id}.json"
        out_path.write_text(
            json.dumps(output_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[OK] {document_id}: wrote {out_path}")


if __name__ == "__main__":
    main()
