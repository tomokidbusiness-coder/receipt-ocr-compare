# 領収書 OCR 比較

PDFや画像をローカルで読み取り、PaddleOCRの複数の文字認識モデルを比較するMac向け試作です。PDFは各ページを画像化して同一条件でOCRします。原本と結果の照合、日付・店名・金額の修正、全結果のCSV出力ができます。

## ブラウザ版

[GitHub Pages で領収書を比較する](https://tomokidbusiness-coder.github.io/receipt-ocr-compare/try/)

「サンプルで試す」かファイル選択の後、モデルを選んで「比較を実行」を押します。PDF、JPEG、PNG、WebPを合計10ページまで読み込み、長辺最大1800pxに縮小します。原本を拡大でき、結果のモデル名を押すと検出枠が切り替わります。文字F1はNFKC正規化と空白除去の後、順序を無視して文字ごとの共通出現数の合計を2倍し、双方の文字数の和で割ります。秒数はモデル準備後のページ単位の処理時間です。

- [国立国会図書館 NDLOCR-Lite](https://github.com/ndl-lab/ndlocr-lite/tree/339d8e458774f8f63b833135df16ccae500eb04a) の検出器と24×384の認識器を使用。NDLmoji.yamlの文字集合をJSON化し、前後処理と読み順をブラウザ用に簡略化しています。[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) および [DINOv3ライセンス](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) 参照。
- PaddleOCR PP-OCRv6 Medium の [検出](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det_onnx) と [認識](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_onnx) を使用。文字辞書はinference.ymlから変換。検出確率マップの連結領域を矩形に変換するため、傾いた行や密集した文字では精度が落ちることがあります。[Apache 2.0](https://github.com/PaddlePaddle/PaddleOCR/blob/main/LICENSE)
- [Qwen3-VL 4B Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF) はQ4_K_Mと画像エンコーダーQ8_0を使用。約3GBの取得と十分な空き容量・GPUメモリが必要です。画像は長辺832pxまで、生成は1024トークンまでです。WebGPU対応のPC版Chrome推奨。結果に生成モデルによる誤記や欠落があり得ます。

画像、正解、結果を送信するAPIはありません。ライブラリ（PDF.js、ONNX Runtime Web、wllama）はjsDelivr、モデルはGitHubとHugging Faceから取得します。モデルがブラウザにキャッシュされます。クリアで入力・結果を画面から破棄します。保存したCSVとモデルは消えません。ローカルPython版とは処理条件が異なり、既存のレポートの数値はブラウザ版の測定値ではありません。

開発時はリポジトリのルートで `python3 -m http.server 8000 --bind 127.0.0.1` を実行し、http://127.0.0.1:8000/try/ を開きます。

## 起動

「起動.command」をダブルクリックし、表示されたURLをブラウザで開きます。画面を閉じるときはターミナルで `control + C` を押します。ネットワーク上の他の端末から接続できないよう、画面はこのパソコンのみに公開します。

## 初回セットアップ

Python 3.10〜3.12を用意し、このフォルダで以下を実行してください。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

ライブラリのインストールと各モデルの初回実行時にはインターネット接続が必要です。モデル取得後のOCR処理はローカルで行います。初回はモデルごとにダウンロードと準備に時間がかかります。未取得のモデルをオフラインで使うことはできません。

## 使い方

1. 左側で2つ以上のモデルを選び、PDFまたは画像を追加します。複数ファイルと複数ページに対応しています。
2. 「比較を実行」を押し、ページごとに画像と各モデルの文字起こしを見比べます。
3. 必要なら正解テキストを入力すると、空白と改行を無視した文字誤り率を表示します。OCR結果の修正は、各モデルの欄で行えます。
4. 日付・店名・金額の候補を確認・修正し、「全結果をCSVで保存」を押します。CSVはファイル・ページ・モデルごとに1行です。

文字検出はサイドバーで選べます（初期値 v5 Mobile）。検出を比較する場合は、認識モデルとDPIを固定し、検出モデルを切り替えて実行してください。速度はページ単位のOCR時間で、モデルの初期化・ダウンロード・PDF画像化を含みません。連続処理時のキャッシュなどの影響を受けるため、目安としてご利用ください。信頼度は正解率ではありません。正解テキストによる文字誤り率が100%を超える場合もあります。

日付・店名・金額は単純なルールによる候補です。誤りや空欄があり、複数の領収書が1ページに写っている場合はまとめて1件として扱います。回転・傾き・複雑なレイアウトにも未対応です。結果はブラウザのセッション内に保持されるため、閉じる前にCSVを保存してください。再実行すると前回の画面上の結果は置き換わります。
