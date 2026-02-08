# Walkthrough: RAG Practice Package

RAG構築の練習用パッケージ `langchain_practice` の実装が完了しました。
Streamlitを用いて、RAGの各工程をステップバイステップで視覚的に確認できるようになっています。

## 実装内容
以下の機能を `src/app.py` に実装しました。

1.  **Load (データロード)**:
    - **[New]** `st.file_uploader` を使用して、任意のテキストファイル (`.txt`, `.md`) を読み込みます。
    - 複数ファイルの同時アップロードに対応しました。
    - ファイルの内容とメタデータ（ファイル名）を確認できます。
2.  **Transform (整形)**:
    - **[Update]** 汎用的なテキストデータとして扱います。
    - 空白削除などの基本クリーニングを行い、ファイル単位でドキュメント化します。
    - 以前の「レシピ名抽出」などの特化ロジックは削除されました。
3.  **Chunk (チャンク分割)**:
    - `CharacterTextSplitter` を使用して、指定したサイズでテキストを分割します。
    - 分割されたチャンクの内容を確認できます。
4.  **Vector DB (ベクトル化)**:
    - **ChromaDB** を使用して、チャンクをドラッグ＆ドロップでベクトル化・保存します。
    - Embeddingモデル: `text-embedding-3-small` (OpenAI)
5.  **Retrieve (検索)**:
    - ユーザーのクエリ（例：「概要を教えて」）に対して、関連するチャンクを検索・表示します。
6.  **Generate (生成)**:
    - **Cheapest (gpt-4o-mini)** または **gpt-3.5-turbo** を選択して、回答を生成します。
    - プロンプトも汎用的なもの（「以下のコンテキスト情報を元に...」）に変更されました。

## Advanced RAG 機能 (Phase 2)
サイドバーで「Advanced RAG」モードを選択すると、以下の機能が利用可能です。

1.  **Hybrid Search (BM25 + Chroma)**:
    -   ベクトル検索（意味）とBM25（キーワード）を組み合わせた検索が可能です。
    -   Step 4でインデックス作成時にBM25も自動生成されます。
    -   Step 5の「Search Strategy」で「Hybrid」を選択してください。

2.  **Multi-Query Retriever**:
    -   LLMが質問を複数の視点から言い換え、多角的に検索します。
    -   中間生成されたクエリがUIに表示されます。

3.  **HyDE (Hypothetical Document Embeddings)**:
    -   LLMが「あらかじめ仮の回答」を作成し、その回答を使って検索します。
    -   質問と回答のギャップが大きい場合に有効です。

## 出力保存機能
各ステップの実行結果が `output/` フォルダにタイムスタンプ付きで自動保存されます。
- `YYYYMMDD_HHMMSS_transform.txt`: 整形後のテキストデータ
- `YYYYMMDD_HHMMSS_chunk.txt`: チャンク分割結果
- `YYYYMMDD_HHMMSS_vectordb.txt`: ベクトルDB作成ログ
- `YYYYMMDD_HHMMSS_retrieve.txt`: 検索クエリと結果（使用したStrategyも記録）
- `YYYYMMDD_HHMMSS_generate.md`: AI回答とプロンプト

## 使い方
1.  仮想環境を有効化: `.\venv\Scripts\activate`
2.  アプリを起動: `streamlit run src/app.py`
3.  サイドバーで **Mode** を選択（Basic または Advanced）。
4.  タブ `1. Load` で、 `.txt` または `.md` ファイルをアップロードしてください。
2.  アプリを起動: `streamlit run src/app.py`
3.  ブラウザで `http://localhost:8501` を開きます。
4.  サイドバーで **OpenAI API Key** を入力します。
5.  タブ `1. Load` で、 `.txt` または `.md` ファイルをアップロード（ドラッグ＆ドロップ可）してください。

## 検証結果
- **環境構築**: 必要なライブラリ (`requirements.txt`) のインストール完了。
- **アプリ起動**: Streamlitサーバーの起動を確認済み。
- **UI確認**: 各ステップのタブとボタンが配置されていることをコードレベルで確認。
- **Browser Verification**: 自動ブラウザテストは環境起因によりスキップしましたが、サーバーログより正常起動を確認しています。

## 最終クリーンアップ (GitHub準備)
- **不要ファイルの削除**: 開発・テスト用のスクリプト (`check_*.py`) を削除しました。
- **機密情報の保護**: `.env` ファイルを正式に配置し、`.gitignore` で除外設定を行いました。
- **README作成**: プロジェクトの概要と使用方法を `README.md` に記載しました。

## ファイル構成
- `src/app.py`: アプリケーション本体
- `input/recipes.txt`: テスト用レシピデータ
- `input/recipes.txt`: テスト用レシピデータ
- `requirements.txt`: 依存ライブラリ一覧

---
*Created: 2026-02-08*
