#!/bin/bash
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
  echo "Python環境が見つかりません。README.md のセットアップを実行してください。"
  read -r -p "Enterキーで終了します。"
  exit 1
fi
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.headless true --browser.gatherUsageStats false
