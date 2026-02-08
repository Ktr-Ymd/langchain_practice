# 実装計画書 (Implementation Plan)

## ゴール
ユーザーがRAG (Retrieval-Augmented Generation) の一連のプロセスを視覚的に理解できる、実践的な練習用パッケージを作成する。
Streamlitを用いて各ステップを確認できるUIを提供し、料理のレシピ集を題材としたチャットボットを構築する。

**変更点**:
- プロジェクト名を `langchain_practice` に変更（フォルダ名はシステムの制約上 `rangchain_practice` のままとなる可能性がありますが、コード内では `langchain` とします）。
- ベクトルDB: **ChromaDB** を使用。
- モデル: **GPT-5-nano** を使用。
- 工程追加: **Document Transformer** (データ整形・メタデータ抽出) をロードとチャンクの間に実装。

## 前提条件
- **言語**: Python (PEP 8準拠)
- **FW**: Streamlit, LangChain
- **LLM**: GPT-5-nano (OpenAI API)
- **Vector DB**: ChromaDB
- **構成**: `src/`, `input/`, `output/` フォルダを使用
- **環境**: `venv` 使用, `.env` でAPIキー管理
- **コメント**: 日本語

## ユーザーレビューが必要な事項
- フォルダ名変更はワークスペース制約のため、コード上の対応とします。
- `GPT-5-nano` は現在利用可能なAPIモデル名に合わせて適宜フォールバックする可能性があります（コード上は指定します）。

## 提案する変更


### 3. 改良・汎用化 (Generalization)

#### [MODIFY] src/app.py
ユーザーの要望に基づき、以下の点を変更する。

1.  **Input Method**:
    - `input/recipes.txt` の固定読み込みを廃止。
    - `st.file_uploader` を導入し、`.txt`, `.md` の複数ファイルアップロードに対応。
    - アップロードされたファイルをメモリ上で読み込み、`Document` オブジェクトに変換。
    - メタデータとして `filename` を保持。

2.  **Transformation Logic**:
    - レシピ特有の分割ロジック（`Re: レシピ名` 等）を削除。
    - ファイル単位を基本とし、シンプルなクリーニングのみを行う汎用的な処理に変更。

### 4. 出力保存機能 (Output Logging)
各ステップの実行結果を `output/` フォルダにタイムスタンプ付きで保存する。

-   **共通**: `output/` ディレクトリが存在しない場合は作成。ファイル名は `YYYYMMDD_HHMMSS_StepName.ext`。
-   **Step 2 (Transform)**: `..._transform.txt` (全ドキュメントのテキストとメタデータ)
-   **Step 3 (Chunk)**: `..._chunks.txt` (分割された全チャンクの内容)
-   **Step 4 (Vector DB)**: `..._vectordb_log.txt` (DB作成ログ、追加されたチャンク数、コレクション情報)
-   **Step 5 (Retrieve)**: `..._retrieve.txt` (クエリと検索結果のリスト)
-   **Step 6 (Generate)**: `..._generate.md` (プロンプト、クエリ、AI回答)

---

## Phase 2: Advanced RAG 実装計画

ユーザーの要望に基づき、Basic版（現在の実装）とAdvanced版（発展機能）を選択して実行できる構成に変更し、Advanced版には高度なRAG手法を実装する。

### 1. アプリケーション構造の変更
Streamlitのマルチページ機能を使用するか、サイドバーでのモード切り替えにより、UIを分離する。
今回は状態管理の複雑さを避けるため、サイドバーで「モード選択」を行い、メインの処理フローを切り替える方式を採用する。

-   **Mode Selection**: Basic RAG / Advanced RAG
-   **Basic RAG**: 既存の機能をそのまま維持。
-   **Advanced RAG**: 新規UIタブ構成（基本ステップは維持しつつ、内部ロジックを強化）。

### 2. 追加要件・ライブラリ
Advanced RAG実現のため、以下のライブラリを追加する。
-   `rank_bm25`: キーワード検索 (BM25) 用。日本語対応のためトークナイザー（`janome` or `sudachi`）も検討するが、まずは簡易的に `mecab` または空白区切りで対応するか、標準的な `Kiwi` 等を導入する。
    -   *Proposal*: インストールが容易な `rank_bm25` と、標準的なトークナイザーを使用。

### 3. Advanced RAG 機能詳細

#### A. Hybrid Search (BM25 + Vector)
-   **仕組み**:
    -   **Vector Search (Chroma)**: 意味的類似度による検索。
    -   **Keyword Search (BM25)**: 単語の出現頻度に基づく検索。専門用語や固有名詞に強い。
    -   **Ensemble**: 両者の結果をランク付けして統合 (`EnsembleRetriever`)。
-   **UI**: 検索タブで「Vector」「BM25」「Hybrid」の比較ができるようにする。

#### B. Query Transformation (Multi-Query & HyDE)
-   **Multi-Query Retriever**:
    -   LLMを使ってユーザーのクエリから複数の検索クエリ（視点を変えた質問）を生成。
    -   多様な表現のドキュメントをヒットさせる。
-   **HyDE (Hypothetical Document Embeddings)**:
    -   LLMに「仮の回答」を生成させ、その回答をベクトル化して検索に使用。
    -   質問と回答のベクトル空間のズレを解消する。
-   **UI**: 検索タブで手法を選択可能にし、生成されたクエリや仮回答を表示する。

#### C. Reranking (Optional Proposal)
-   **Cross-Encoder**:
    -   検索された上位ドキュメントに対して、さらに高精度なモデル（ReRanker）でスコアリングし直す。
    -   今回はAPI不要で動作する軽量モデル（もしあれば）か、実装の複雑さを考慮し、まずは **LLMによるReranking** (Contextual Compressionの一環) を提案する。

### 4. Advanced RAG UIフロー (案)
Basic版と同様のタブ構成とするが、パラメータが増える。

1.  **Load/Transform/Chunk**: Basicと共通（または設定変更可能）。
2.  **Vector DB (Build)**:
    -   ChromaDB (Vector) の構築
    -   BM25 Retriever の構築（メモリ内）
3.  **Advanced Retrieve**:
    -   **Search Strategy**: Hybrid / Multi-Query / HyDE から選択。
    -   **Config**: Weight (Vector vs BM25), # of Queries (Multi-Query) 等。
    -   **Visualization**: 中間生成物（拡張クエリ、仮回答）と最終検索結果の表示。
4.  **Generate**:
    -   取得した高精度なコンテキストを用いて回答生成。

## 検証計画
### 手動検証
1.  **モード切替**: Basic/Advancedが正しく切り替わるか。
2.  **Hybrid Search**: "単語一致"でしか取れない文書と"意味"でしか取れない文書を用意し、Hybridで両方取れるか確認。
3.  **Multi-Query/HyDE**: ログ(`output/`)に生成されたクエリや仮回答が保存され、動作しているか確認。

## 検証計画
### 手動検証
1.  アプリを起動し、ファイルをアップロードして各ステップを実行。
2.  `output/` フォルダに各ステップのファイルが生成されていることを確認。
3.  生成されたファイルの内容が正しいことを確認。
