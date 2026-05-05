import json
import re
import unicodedata
from pathlib import Path
from difflib import SequenceMatcher


# =========================
# Normalize helpers
# =========================

def remove_accents(text: str) -> str:
    text = unicodedata.normalize("NFD", str(text))
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return text.replace("đ", "d").replace("Đ", "D")


def norm(text: str) -> str:
    text = remove_accents(str(text).lower())
    text = text.replace(":", " ")
    text = text.replace("-", " ")
    text = re.sub(r"[^a-z0-9/.\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def digits(text: str) -> str:
    return re.sub(r"\D", "", str(text))


def money_digits(text: str) -> str:
    return re.sub(r"\D", "", str(text))


def sim(a, b) -> float:
    a = norm(a)
    b = norm(b)

    if not a or not b:
        return 0.0

    if a in b or b in a:
        return 0.85

    return SequenceMatcher(None, a, b).ratio()


# =========================
# OCR helpers
# =========================

def build_ocr_lines(ocr_json: dict) -> list[dict]:
    lines = []

    for line in ocr_json.get("lines", []):
        line_no = int(line["line_no"])

        lines.append({
            "line_id": f"line_{line_no:03d}",
            "line_no": line_no,
            "text": line.get("text", ""),
            "norm_text": norm(line.get("text", "")),
            "polygon": line.get("polygon", []),
            "score": line.get("score"),
            "crop_path": line.get("crop_path"),
        })

    return lines


def make_field(value, matched_lines=None, match_score=0.0, warning=None):
    matched_lines = matched_lines or []

    return {
        "value": value,
        "matched": len(matched_lines) > 0,
        "source_line_ids": [x["line_id"] for x in matched_lines],
        "bbox": [x["polygon"] for x in matched_lines],
        "ocr_text": [x["text"] for x in matched_lines],
        "ocr_score": [x["score"] for x in matched_lines],
        "match_score": round(float(match_score), 4),
        "warning": warning,
    }


def find_first(lines, pattern):
    rgx = re.compile(pattern, re.IGNORECASE)

    for line in lines:
        if rgx.search(line["text"]) or rgx.search(line["norm_text"]):
            return line

    return None


def find_best_value_match(value, lines, min_score=0.72):
    best = None
    best_score = 0.0

    for line in lines:
        score = sim(value, line["text"])

        if score > best_score:
            best = line
            best_score = score

    if best and best_score >= min_score:
        return best, best_score

    return None, best_score


def find_label_and_value(lines, label_pattern, expected_value=None):
    """
    Dùng cho field kiểu:
    TỔNG TIỀN PHẢI T. TOÁN     22.000
    TIỀN MẶT                  22.000
    """
    label = find_first(lines, label_pattern)
    if not label:
        return None, None, 0.0

    lx = [p[0] for p in label["polygon"]]
    ly = [p[1] for p in label["polygon"]]

    label_xmax = max(lx)
    label_ycenter = (min(ly) + max(ly)) / 2

    expected_money = money_digits(expected_value) if expected_value else ""

    candidates = []

    for line in lines:
        if line["line_id"] == label["line_id"]:
            continue

        if not re.search(r"\d", line["text"]):
            continue

        px = [p[0] for p in line["polygon"]]
        py = [p[1] for p in line["polygon"]]

        x_min = min(px)
        y_center = (min(py) + max(py)) / 2

        same_row = abs(y_center - label_ycenter) <= 35
        below_near = 0 <= y_center - label_ycenter <= 70
        right_side = x_min >= label_xmax - 30

        score = 0.0

        if same_row and right_side:
            score += 0.65
        elif below_near:
            score += 0.45

        if expected_money and money_digits(line["text"]) == expected_money:
            score += 0.35

        if score > 0:
            candidates.append((score, line))

    if not candidates:
        return label, None, 0.4

    candidates.sort(key=lambda x: x[0], reverse=True)
    score, value_line = candidates[0]

    return label, value_line, min(score, 1.0)


# =========================
# Parse VLM text / markdown
# =========================

def parse_vlm_markdown(text: str) -> dict:
    """
    Parse VLM markdown kiểu:

    **Thông tin cửa hàng:**
    * VM+QNH ...
    * 024...

    **Thông tin hóa đơn:**
    * Ngày bán: 12/08/2020 17:08
    * Quầy: 001
    * Mã hóa đơn: H:00072851
    * NVBH: 09021213

    **Tổng cộng:**
    * Tổng tiền phải trả: 12.000
    * Tiền mặt: 12.000
    """
    result = {
        "shop_name": None,
        "merchant_address": None,
        "merchant_phone": None,
        "invoice_no": None,
        "invoice_date": None,
        "invoice_time": None,
        "cashier": None,
        "total_amount": None,
        "payment_method": None,
    }

    section = None
    store_lines = []

    raw_lines = [x.strip() for x in text.splitlines() if x.strip()]

    for line in raw_lines:
        line_norm = norm(line)

        if "thong tin cua hang" in line_norm:
            section = "store"
            continue

        if "thong tin hoa don" in line_norm:
            section = "invoice"
            continue

        if "tong cong" in line_norm:
            section = "payment"
            continue

        if "thong tin khac" in line_norm:
            section = "other"
            continue

        if not line.startswith("*"):
            continue

        content = line.lstrip("*").strip()

        if section == "store":
            store_lines.append(content)

        elif section == "invoice":
            content_norm = norm(content)

            if "ngay ban" in content_norm:
                date_match = re.search(r"\d{1,2}/\d{1,2}/\d{4}", content)
                time_match = re.search(r"\d{1,2}:\d{2}", content)

                if date_match:
                    result["invoice_date"] = date_match.group(0)

                if time_match:
                    result["invoice_time"] = time_match.group(0)

            elif "ma hoa don" in content_norm:
                result["invoice_no"] = content.split(":", 1)[-1].strip()

            elif "nvbh" in content_norm or "thu ngan" in content_norm:
                result["cashier"] = content.split(":", 1)[-1].strip()

        elif section == "payment":
            content_norm = norm(content)

            if "tong tien phai tra" in content_norm or "tong tien phai thanh toan" in content_norm:
                result["total_amount"] = content.split(":", 1)[-1].strip()

            elif "tien mat" in content_norm:
                result["payment_method"] = "Tiền mặt"

    # Store heuristic từ VLM
    # Dòng đầu là tên cửa hàng/chi nhánh, các dòng giữa là địa chỉ, dòng có nhiều số là phone
    phone_lines = [x for x in store_lines if len(digits(x)) >= 8]
    non_phone_lines = [x for x in store_lines if x not in phone_lines]

    if non_phone_lines:
        result["shop_name"] = non_phone_lines[0]

    if len(non_phone_lines) > 1:
        result["merchant_address"] = ", ".join(non_phone_lines[1:])

    if phone_lines:
        result["merchant_phone"] = phone_lines[0]

    return result


def load_vlm(path: str) -> dict:
    path = Path(path)
    raw = path.read_text(encoding="utf-8")

    if path.suffix.lower() == ".json":
        data = json.loads(raw)

        # Nếu JSON đã có đúng key English
        keys = {
            "shop_name",
            "merchant_address",
            "merchant_phone",
            "invoice_no",
            "invoice_date",
            "invoice_time",
            "cashier",
            "total_amount",
            "payment_method",
        }

        if keys.intersection(data.keys()):
            return {k: data.get(k) for k in keys}

        # Nếu JSON dạng nested thì bạn có thể custom thêm ở đây
        return data

    return parse_vlm_markdown(raw)


# =========================
# Main mapping
# =========================

FIELD_VI = {
    "shop_name": "ten_cua_hang",
    "merchant_address": "dia_chi_cua_hang",
    "merchant_phone": "so_dien_thoai_cua_hang",
    "invoice_no": "so_hoa_don",
    "invoice_date": "ngay_hoa_don",
    "invoice_time": "gio_hoa_don",
    "cashier": "thu_ngan",
    "total_amount": "tong_tien",
    "payment_method": "phuong_thuc_thanh_toan",
}


LABEL_VI = {
    "ten_cua_hang": "Tên cửa hàng",
    "dia_chi_cua_hang": "Địa chỉ cửa hàng",
    "so_dien_thoai_cua_hang": "Số điện thoại cửa hàng",
    "so_hoa_don": "Số hóa đơn",
    "ngay_hoa_don": "Ngày hóa đơn",
    "gio_hoa_don": "Giờ hóa đơn",
    "thu_ngan": "Thu ngân",
    "tong_tien": "Tổng tiền",
    "phuong_thuc_thanh_toan": "Phương thức thanh toán",
}


def map_vlm_to_ocr(vlm_data: dict, ocr_json: dict) -> dict:
    lines = build_ocr_lines(ocr_json)

    mapped = {}

    for eng_key, vi_key in FIELD_VI.items():
        vlm_value = vlm_data.get(eng_key)

        mapped[vi_key] = make_field(
            value=vlm_value,
            matched_lines=[],
            warning="Chưa map được bbox"
        )
        mapped[vi_key]["label"] = LABEL_VI[vi_key]

    # 1. Tên cửa hàng
    value = vlm_data.get("shop_name")
    shop_line = find_first(lines, r"vincommerce|vinmart")

    if shop_line:
        score = sim(value or shop_line["text"], shop_line["text"])
        mapped["ten_cua_hang"] = make_field(value, [shop_line], score)
        mapped["ten_cua_hang"]["label"] = LABEL_VI["ten_cua_hang"]

    # 2. Địa chỉ
    value = vlm_data.get("merchant_address")

    # Với receipt Vincommerce, header address hay nằm quanh line 1, 3, 4
    address_lines = [
        x for x in lines
        if x["line_no"] in [1, 3, 4]
    ]

    if address_lines:
        ocr_address = ", ".join(x["text"] for x in address_lines)
        score = sim(value or ocr_address, ocr_address)
        mapped["dia_chi_cua_hang"] = make_field(value, address_lines, score)
        mapped["dia_chi_cua_hang"]["label"] = LABEL_VI["dia_chi_cua_hang"]

        if value and score < 0.65:
            mapped["dia_chi_cua_hang"]["warning"] = "Địa chỉ VLM khác khá nhiều so với OCR"

    # 3. SĐT
    value = vlm_data.get("merchant_phone")
    phone_candidates = [
        x for x in lines
        if x["line_no"] <= 6 and len(digits(x["text"])) >= 8
    ]

    if phone_candidates:
        phone_line = phone_candidates[-1]
        score = 1.0 if digits(value) and digits(value) in digits(phone_line["text"]) else sim(value or "", phone_line["text"])
        mapped["so_dien_thoai_cua_hang"] = make_field(value, [phone_line], score)
        mapped["so_dien_thoai_cua_hang"]["label"] = LABEL_VI["so_dien_thoai_cua_hang"]

        if value and score < 0.75:
            mapped["so_dien_thoai_cua_hang"]["warning"] = "SĐT VLM khác OCR"

    # 4. Số hóa đơn
    value = vlm_data.get("invoice_no")
    invoice_digits = digits(value)

    invoice_candidates = []

    for x in lines:
        line_digits = digits(x["text"])

        if 7 <= x["line_no"] <= 10 and line_digits and "nvbh" not in x["norm_text"]:
            invoice_candidates.append(x)

    exact = [
        x for x in invoice_candidates
        if invoice_digits and invoice_digits == digits(x["text"])
    ]

    if exact:
        line = exact[0]
        mapped["so_hoa_don"] = make_field(value, [line], 1.0)
    elif invoice_candidates:
        line = invoice_candidates[0]
        score = sim(value or "", line["text"])
        mapped["so_hoa_don"] = make_field(
            value,
            [line],
            score,
            warning="Số hóa đơn VLM khác OCR"
        )

    mapped["so_hoa_don"]["label"] = LABEL_VI["so_hoa_don"]

    # 5 + 6. Ngày / giờ hóa đơn
    date_line = find_first(lines, r"ngay ban|ngày bán")

    if date_line:
        date_score = sim(vlm_data.get("invoice_date") or "", date_line["text"])
        time_score = sim(vlm_data.get("invoice_time") or "", date_line["text"])

        mapped["ngay_hoa_don"] = make_field(
            vlm_data.get("invoice_date"),
            [date_line],
            date_score,
            warning="Ngày VLM khác OCR" if date_score < 0.75 else None
        )
        mapped["ngay_hoa_don"]["label"] = LABEL_VI["ngay_hoa_don"]

        mapped["gio_hoa_don"] = make_field(
            vlm_data.get("invoice_time"),
            [date_line],
            time_score,
            warning="Giờ VLM khác OCR" if time_score < 0.75 else None
        )
        mapped["gio_hoa_don"]["label"] = LABEL_VI["gio_hoa_don"]

    # 7. Thu ngân
    value = vlm_data.get("cashier")
    cashier_line = find_first(lines, r"nvbh|thu ngan|thu ngân|cashier")

    if cashier_line:
        score = 1.0 if digits(value) and digits(value) in digits(cashier_line["text"]) else sim(value or "", cashier_line["text"])

        mapped["thu_ngan"] = make_field(
            value,
            [cashier_line],
            score,
            warning="Thu ngân VLM khác OCR" if score < 0.75 else None
        )
        mapped["thu_ngan"]["label"] = LABEL_VI["thu_ngan"]

    # 8. Tổng tiền
    value = vlm_data.get("total_amount")
    label_line, value_line, score = find_label_and_value(
        lines,
        r"tong tien phai|tổng tiền phải",
        expected_value=value
    )

    if label_line and value_line:
        warning = None

        if value and money_digits(value) != money_digits(value_line["text"]):
            warning = "Tổng tiền VLM khác OCR"

        mapped["tong_tien"] = make_field(
            value,
            [label_line, value_line],
            score,
            warning=warning
        )
        mapped["tong_tien"]["label"] = LABEL_VI["tong_tien"]

    # 9. Phương thức thanh toán
    value = vlm_data.get("payment_method")
    cash_label, cash_value, score = find_label_and_value(
        lines,
        r"tien mat|tiền mặt",
        expected_value=None
    )

    if cash_label:
        matched = [cash_label]
        if cash_value:
            matched.append(cash_value)

        mapped["phuong_thuc_thanh_toan"] = make_field(
            value or "Tiền mặt",
            matched,
            score
        )
        mapped["phuong_thuc_thanh_toan"]["label"] = LABEL_VI["phuong_thuc_thanh_toan"]

    return mapped


def map_files(vlm_path: str, ocr_path: str, out_path: str):
    vlm_data = load_vlm(vlm_path)

    with open(ocr_path, "r", encoding="utf-8") as f:
        ocr_json = json.load(f)

    mapped = map_vlm_to_ocr(vlm_data, ocr_json)

    output = {
        "image_path": (
            ocr_json.get("deskewed_path")
            or ocr_json.get("oriented_path")
            or ocr_json.get("input_path")
        ),
        "vlm_fields": vlm_data,
        "fields": mapped
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    return output


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--vlm", required=True, help="File text/markdown/json do VLM trích xuất")
    parser.add_argument("--ocr", required=True, help="File JSON OCR pipeline có lines + polygon")
    parser.add_argument("--out", required=True, help="File output JSON đã gắn bbox")

    args = parser.parse_args()

    map_files(args.vlm, args.ocr, args.out)

    print(f"Đã lưu file mapping: {args.out}")