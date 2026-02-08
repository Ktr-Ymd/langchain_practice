# LangChain Practice: RAG Chatbot

このリポジトリは、LangChainを使用したRAG (Retrieval-Augmented Generation) チャットボットの実践練習用プロジェクトです。
ユーザーがアップロードしたドキュメントに基づいて、AIが質問に回答します。

## 機能

*   **RAGパイプライン**: ドキュメントの読み込み、分割、ベクトル化、検索、回答生成の一連の流れを可視化。
*   **ファイルアップロード**: テキストファイル (.txt) や Markdownファイル (.md) に対応。
*   **Advanced RAG (Phase 2)**:
    *   **Hybrid Search**: ChromaDB (ベクトル検索) と BM25 (キーワード検索) のハイブリッド検索。
    *   **Query Transformation**: Multi-Query, HyDE などのクエリ拡張手法。
*   **ログ保存**: 各ステップの処理結果を `output/` フォルダに保存。

## 環境構築

1.  Python 3.10以上を推奨。
2.  リポジトリをクローンまたはダウンロード。
3.  仮想環境を作成し、依存ライブラリをインストール。

```bash
python -m venv venv
# Windows
.\venv\Scripts\activate
# Mac/Linux
source venv/bin/activate

pip install -r requirements.txt
```

4.  `.env` ファイルを作成し、OpenAI APIキーを設定。

```env
OPENAI_API_KEY=your_api_key_here
```

## 実行方法

```bash
streamlit run src/app.py
```

ブラウザが立ち上がり、チャットボットが使用可能になります。サイドバーから「Basic RAG」または「Advanced RAG」モードを選択してください。

## 構成

*   `src/`: ソースコード
*   `input/`: 入力ファイル（アップロード用サンプルなど）
*   `output/`: 実行ログ出力先
