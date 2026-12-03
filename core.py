import csv
import io
import os
import re
import time
import unicodedata

os.environ.setdefault("PADDLE_PDX_CACHE_HOME", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".paddlex"))
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

MODELS = {
    "PP-OCRv5 Mobile": "PP-OCRv5_mobile_rec",
    "PP-OCRv5 Server": "PP-OCRv5_server_rec",
    "PP-OCRv3 日本語": "japan_PP-OCRv3_mobile_rec",
    "PP-OCRv6 Small": "PP-OCRv6_small_rec",
    "PP-OCRv6 Medium": "PP-OCRv6_medium_rec",
}


DETECTORS = {
    "v5 Mobile": "PP-OCRv5_mobile_det",
    "v5 Server": "PP-OCRv5_server_det",
    "v6 Tiny": "PP-OCRv6_tiny_det",
    "v6 Small": "PP-OCRv6_small_det",
    "v6 Medium": "PP-OCRv6_medium_det",
}


def make_engine(model, detector="v5 Mobile"):
    from paddleocr import PaddleOCR
    return PaddleOCR(text_detection_model_name=DETECTORS[detector],
                     text_recognition_model_name=MODELS[model], device="cpu",
                     use_doc_orientation_classify=False, use_doc_unwarping=False,
                     use_textline_orientation=False)


def recognize(engine, image):
    import numpy as np
    start = time.perf_counter()
    result = engine.predict(np.asarray(image.convert("RGB")))
    elapsed = time.perf_counter() - start
    lines = []
    for page in result:
        for text, score in zip(page.get("rec_texts", []), page.get("rec_scores", [])):
            lines.append((str(text), float(score)))
    return {"text": "\n".join(t for t, _ in lines), "seconds": elapsed,
            "confidence": sum(s for _, s in lines) / len(lines) if lines else None,
            "line_count": len(lines)}


def pages_from_file(name, data, dpi):
    from PIL import Image, ImageOps
    if name.lower().endswith(".pdf"):
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(data)
        try:
            for i in range(len(pdf)):
                page = pdf[i]
                try:
                    image = page.render(scale=dpi / 72).to_pil().convert("RGB")
                    yield i + 1, image
                finally:
                    page.close()
        finally:
            pdf.close()
    else:
        with Image.open(io.BytesIO(data)) as image:
            yield 1, ImageOps.exif_transpose(image).convert("RGB").copy()


def suggest_fields(text):
    text = unicodedata.normalize("NFKC", text)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    date = re.search(r"(?<!\d)(20\d{2})\s*[年/.-]\s*(\d{1,2})\s*[月/.-]\s*(\d{1,2})\s*日?", text)
    amount = ""
    for i, line in enumerate(lines):
        if re.search(r"(?:お支払|お買上|合計|総額|領収金額)", line) and not re.search(r"小計|内税|消費税", line):
            nums = re.findall(r"(?:[¥￥] ?)?\d[\d,]*(?:円)?", line)
            if not nums and i + 1 < len(lines):
                nums = re.findall(r"(?:[¥￥] ?)?\d[\d,]*(?:円)?", lines[i + 1])
            if nums:
                amount = re.sub(r"\D", "", nums[-1])
                break
    return {"date": "-".join([date.group(1), date.group(2).zfill(2), date.group(3).zfill(2)]) if date else "",
            "merchant": lines[0] if lines else "", "amount": amount}


def character_error_rate(reference, hypothesis):
    # Whitespace is ignored to make line wrapping irrelevant.
    a = re.sub(r"\s+", "", unicodedata.normalize("NFKC", reference))
    b = re.sub(r"\s+", "", unicodedata.normalize("NFKC", hypothesis))
    if not a:
        return None
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1] / len(a)


def to_csv(rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=["ファイル", "ページ", "モデル", "検出モデル", "日付", "店名", "金額", "OCR秒", "平均信頼度", "文字起こし"])
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8-sig")
