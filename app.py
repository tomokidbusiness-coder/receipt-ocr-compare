import os
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

import streamlit as st
from core import DETECTORS, MODELS, make_engine, recognize, pages_from_file, suggest_fields, character_error_rate, to_csv

st.set_page_config(page_title="領収書 OCR 比較", page_icon="🧾", layout="wide")
st.title("🧾 領収書 OCR 比較")
st.caption("PDF・画像を同じ条件で読み取り、文字認識モデルを比較します。処理はこのパソコン上で行います。")

with st.sidebar:
    st.header("読み取り設定")
    detector = st.selectbox("文字の位置を見つけるモデル", list(DETECTORS))
    models = st.multiselect("比較する文字認識モデル", list(MODELS), default=["PP-OCRv5 Mobile", "PP-OCRv3 日本語"])
    dpi = st.slider("PDFの画像化解像度（DPI）", 100, 300, 200, 25)
    st.caption("選んだ検出モデルをすべての文字認識モデルに使います。CPUで実行します。初回はモデルのダウンロードが必要です。")
    st.caption("所要時間は各ページのOCR処理のみ。モデルの読み込み・PDF画像化は含みません。")

uploads = st.file_uploader("PDFまたは画像を選択", type=["pdf", "png", "jpg", "jpeg"], accept_multiple_files=True)
if st.button("比較を実行", type="primary", disabled=not uploads or not models):
    st.session_state.pop("results", None)
    records, errors = [], []
    progress = st.empty()
    for upload in uploads:
        try:
            for page_no, image in pages_from_file(upload.name, upload.getvalue(), dpi):
                records.append({"name": upload.name, "page": page_no, "image": image, "results": {}})
        except Exception as exc:
            errors.append(f"{upload.name}: 画像化に失敗しました: {exc}")
    for model in models:
        progress.info(f"{model} を準備しています。初回はダウンロードに時間がかかります。")
        try:
            engine = make_engine(model, detector)
        except Exception as exc:
            errors.append(f"{model}: モデルを読み込めませんでした: {exc}")
            continue
        for record in records:
            progress.info(f"{model}：{record['name']} / {record['page']} ページを読み取り中")
            try:
                result = recognize(engine, record["image"])
                result["fields"] = suggest_fields(result["text"])
                record["results"][model] = result
            except Exception as exc:
                errors.append(f"{model} / {record['name']} / {record['page']}ページ: {exc}")
        del engine
    progress.empty()
    st.session_state["run_detector"] = detector
    st.session_state["results"] = records
    st.session_state["errors"] = errors
    st.session_state["run_id"] = st.session_state.get("run_id", 0) + 1

for error in st.session_state.get("errors", []):
    st.error(error)

records = st.session_state.get("results", [])
if records:
    st.subheader("比較結果")
    run_detector = st.session_state.get("run_detector", "v5 Mobile")
    st.caption(f"使用した文字検出モデル：{run_detector}")
    st.info("日付・店名・金額は簡易的な推定です。必ず原本と照合してください。平均信頼度は正解率ではなく、モデル間の数値も直接比較できません。")
    labels = [f"{i + 1}. {r['name']} — {r['page']}ページ" for i, r in enumerate(records)]
    selected = st.selectbox("確認するページ", range(len(records)), format_func=lambda i: labels[i])
    record = records[selected]
    left, right = st.columns([1, 2])
    with left:
        st.image(record["image"], caption=labels[selected], use_container_width=True)
        reference = st.text_area("正解テキスト（任意）", key=f"ref_{st.session_state['run_id']}_{selected}", help="入力すると文字誤り率を計算します。空白・改行は無視します。")
    with right:
        if not record["results"]:
            st.warning("このページには読み取り結果がありません。")
        else:
            tabs = st.tabs(list(record["results"]))
            for tab, (model, result) in zip(tabs, record["results"].items()):
                with tab:
                    confidence = result["confidence"]
                    st.write(f"OCR {result['seconds']:.2f} 秒 · {result['line_count']} 行 · 平均信頼度 " + (f"{confidence:.1%}" if confidence is not None else "—"))
                    cer = character_error_rate(reference, result["text"])
                    if cer is not None:
                        st.write(f"文字誤り率: {cer:.1%}（小さいほど正解に近い）")
                    prefix = f"{st.session_state['run_id']}_{selected}_{model}"
                    def save_edit(key, field, result=result):
                        if field == "text":
                            result["edited_text"] = st.session_state[key]
                        else:
                            result["fields"][field] = st.session_state[key]
                    text_key = "text_" + prefix
                    st.text_area("文字起こし（編集可）", value=result.get("edited_text", result["text"]), height=240, key=text_key, on_change=save_edit, args=(text_key, "text"))
                    a, b, c = st.columns(3)
                    for col, label, field in [(a, "日付", "date"), (b, "店名", "merchant"), (c, "金額", "amount")]:
                        key = field + "_" + prefix
                        col.text_input(label, value=result["fields"][field], key=key, on_change=save_edit, args=(key, field))
    rows = []
    for i, rec in enumerate(records):
        for model, result in rec["results"].items():
            prefix = f"{st.session_state['run_id']}_{i}_{model}"
            rows.append({"ファイル": rec["name"], "ページ": rec["page"], "モデル": model, "検出モデル": run_detector,
                         "日付": st.session_state.get("date_" + prefix, result["fields"]["date"]),
                         "店名": st.session_state.get("merchant_" + prefix, result["fields"]["merchant"]),
                         "金額": st.session_state.get("amount_" + prefix, result["fields"]["amount"]),
                         "OCR秒": round(result["seconds"], 3), "平均信頼度": result["confidence"],
                         "文字起こし": st.session_state.get("text_" + prefix, result.get("edited_text", result["text"]))})
    st.download_button("全結果をCSVで保存", to_csv(rows), "ocr_comparison.csv", "text/csv")
elif "results" not in st.session_state:
    st.write("ファイルを選び、比較するモデルを設定して「比較を実行」を押してください。")
