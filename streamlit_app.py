"""
多策略 RAG 文件問答系統 v4 — Streamlit + ChromaDB + PDF/DOCX

安裝依賴：
    pip install -r requirements.txt

執行：
    streamlit run app.py
"""

from __future__ import annotations

import os
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import chromadb
import streamlit as st
from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer


# ══════════════════════════════════════════════════════════
#  RAG 核心邏輯（與原版完全相同，跟 UI 框架無關，無需改動）
# ══════════════════════════════════════════════════════════
class MultiStrategyRAG:

    EMBED_MODEL    = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    LLM_MODEL      = "llama-3.1-8b-instant"
    PARENT_CHUNK   = 800
    PARENT_OVERLAP = 150
    CHILD_CHUNK    = 300
    CHILD_OVERLAP  = 50
    ENCODE_BATCH   = 64
    MAX_WORKERS    = 4

    STRATEGY_MAP = {
        "semantic":     "1  ChromaDB 語意搜尋",
        "tfidf":        "2  TF-IDF 關鍵詞",
        "hybrid":       "3  混合搜尋",
        "rerank":       "4  重新排序",
        "multi_query":  "5  多查詢擴展",
        "compress":     "6  上下文壓縮",
        "parent_child": "7  父子文檔",
        "hyde":         "8  假設性答案 HyDE",
    }

    def __init__(
        self,
        chroma_path: str = "./chroma_db",
        collection_name: str = "audit_rag_chunks",
        child_collection_name: str = "audit_rag_child_chunks",
    ):
        self.client: Groq | None = None
        self.embedding_model = SentenceTransformer(self.EMBED_MODEL)
        self.chroma_client = chromadb.PersistentClient(path=chroma_path)
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self.child_collection = self.chroma_client.get_or_create_collection(
            name=child_collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self.session_id: str | None = None
        self.source_name: str = ""
        self.file_type: str = ""
        self.chunks: list[str] = []
        self.child_chunks: list[str] = []
        self.tfidf_vectorizer: TfidfVectorizer | None = None
        self.tfidf_matrix = None
        self._executor = ThreadPoolExecutor(max_workers=self.MAX_WORKERS)

    def set_api_key(self, api_key: str) -> None:
        key = (api_key or "").strip()
        try:
            self.client = Groq(api_key=key) if key else None
        except Exception:
            self.client = None

    def _cleanup_previous_session(self) -> None:
        if not self.session_id:
            return
        for col in (self.collection, self.child_collection):
            try:
                col.delete(where={"session_id": self.session_id})
            except Exception:
                pass

    def load_document(self, file_path: str) -> str:
        try:
            path = Path(file_path)
            if not path.exists():
                return "✗ 載入失敗：找不到檔案"
            suffix = path.suffix.lower()
            if suffix not in (".pdf", ".docx"):
                return "✗ 目前僅支援 PDF 與 DOCX 檔案"
            self._cleanup_previous_session()
            self.source_name = path.name
            self.file_type   = suffix.lstrip(".")
            self.session_id  = (
                f"{int(time.time())}_{re.sub(r'[^a-zA-Z0-9]+', '_', path.stem)[:40]}"
            )
            if suffix == ".pdf":
                full_text, stats = self._extract_pdf(path)
            else:
                full_text, stats = self._extract_docx(path)
            if not full_text.strip():
                return "✗ 載入失敗：文件沒有可擷取文字"
            self.chunks = self._split(full_text, self.PARENT_CHUNK, self.PARENT_OVERLAP)
            if not self.chunks:
                return "✗ 載入失敗：切段後沒有有效內容"
            self._build_chroma_index()
            self._build_tfidf_index()
            self._build_child_index()
            return (
                f"✓ 成功載入 {self.source_name}\n"
                f"類型：{suffix.upper().lstrip('.')} · {stats}\n"
                f"{len(self.chunks)} 個主片段 · {len(self.child_chunks)} 個子片段\n"
                f"Session：{self.session_id}"
            )
        except Exception as exc:
            return f"✗ 載入失敗：{type(exc).__name__}: {exc}"

    def _extract_pdf(self, path: Path) -> tuple[str, str]:
        reader = PdfReader(str(path))
        parts = []
        for idx, page in enumerate(reader.pages, 1):
            try:
                text = page.extract_text() or ""
            except Exception:
                text = ""
            if text.strip():
                parts.append(f"\n[PDF 第 {idx} 頁]\n{text}")
        return "\n".join(parts), f"{len(reader.pages)} 頁"

    def _extract_docx(self, path: Path) -> tuple[str, str]:
        doc = Document(str(path))
        blocks: list[str] = []
        para_count = table_count = 0
        for child in doc.element.body.iterchildren():
            if isinstance(child, CT_P):
                text = Paragraph(child, doc).text.strip()
                if text:
                    para_count += 1
                    blocks.append(text)
            elif isinstance(child, CT_Tbl):
                table_count += 1
                tbl_text = self._table_to_text(Table(child, doc))
                if tbl_text.strip():
                    blocks.append(f"\n[DOCX 表格 {table_count}]\n{tbl_text}")
        return "\n\n".join(blocks), f"{para_count} 段落 / {table_count} 表格"

    def _table_to_text(self, table: Table) -> str:
        rows = []
        for row in table.rows:
            cells = [re.sub(r"\s+", " ", c.text).strip() for c in row.cells if c.text.strip()]
            if cells:
                rows.append(" | ".join(cells))
        return "\n".join(rows)

    def _split(self, text: str, chunk_size: int, overlap: int) -> list[str]:
        clean = re.sub(r"\s+", " ", text).strip()
        step  = max(1, chunk_size - overlap)
        return [
            c for start in range(0, len(clean), step)
            if (c := clean[start: start + chunk_size].strip())
        ]

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.ENCODE_BATCH):
            batch = texts[i: i + self.ENCODE_BATCH]
            emb = self.embedding_model.encode(
                batch,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).astype("float32")
            vectors.extend(emb.tolist())
        return vectors

    def _build_chroma_index(self) -> None:
        sid   = self.session_id
        ids   = [f"{sid}_chunk_{i:05d}" for i in range(len(self.chunks))]
        metas = [
            {"session_id": sid, "source": self.source_name,
             "file_type": self.file_type, "chunk_index": i}
            for i in range(len(self.chunks))
        ]
        self.collection.add(
            ids=ids, documents=self.chunks,
            metadatas=metas, embeddings=self._encode(self.chunks),
        )

    def _build_tfidf_index(self) -> None:
        self.tfidf_vectorizer = TfidfVectorizer(
            analyzer="char", ngram_range=(2, 4), max_features=3000
        )
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(self.chunks)

    def _build_child_index(self) -> None:
        sid = self.session_id
        child_docs, child_ids, child_metas = [], [], []
        for pidx, parent in enumerate(self.chunks):
            for cidx, child in enumerate(
                self._split(parent, self.CHILD_CHUNK, self.CHILD_OVERLAP)
            ):
                child_docs.append(child)
                child_ids.append(f"{sid}_parent_{pidx:05d}_child_{cidx:03d}")
                child_metas.append({
                    "session_id": sid, "source": self.source_name,
                    "file_type": self.file_type,
                    "parent_index": pidx, "child_index": cidx,
                })
        self.child_chunks = child_docs
        if child_docs:
            self.child_collection.add(
                ids=child_ids, documents=child_docs,
                metadatas=child_metas, embeddings=self._encode(child_docs),
            )

    def _where(self) -> dict[str, str]:
        return {"session_id": self.session_id or ""}

    def _chroma_search(self, query: str, k: int, child: bool = False) -> list[dict[str, Any]]:
        if not self.session_id:
            return []
        col = self.child_collection if child else self.collection
        try:
            results = col.query(
                query_embeddings=self._encode([query]),
                n_results=max(1, k),
                where=self._where(),
                include=["documents", "metadatas", "distances"],
            )
        except Exception:
            return []
        docs  = results.get("documents", [[]])[0] or []
        metas = results.get("metadatas", [[]])[0] or []
        dists = results.get("distances", [[]])[0] or []
        return [
            {"text": d, "metadata": m or {}, "distance": dist}
            for d, m, dist in zip(docs, metas, dists)
        ]

    def _dedupe(self, chunks: list[str], k: int) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for c in chunks:
            key = c[:120]
            if key not in seen:
                seen.add(key)
                out.append(c)
            if len(out) >= k:
                break
        return out

    def _llm(self, prompt: str, max_tokens: int = 300, temperature: float = 0.3) -> str | None:
        if not self.client:
            return None
        try:
            r = self.client.chat.completions.create(
                model=self.LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return r.choices[0].message.content
        except Exception:
            return None

    def s_semantic(self, query: str, k: int = 3) -> list[str]:
        return [r["text"] for r in self._chroma_search(query, k)]

    def s_tfidf(self, query: str, k: int = 3) -> list[str]:
        if self.tfidf_vectorizer is None or self.tfidf_matrix is None:
            return []
        qv     = self.tfidf_vectorizer.transform([query])
        scores = (self.tfidf_matrix * qv.T).toarray().flatten()
        top_idx = scores.argsort()[-k:][::-1]
        return [self.chunks[i] for i in top_idx if scores[i] > 0]

    def s_hybrid(self, query: str, k: int = 3) -> list[str]:
        return self._dedupe(self.s_semantic(query, k * 2) + self.s_tfidf(query, k * 2), k)

    def s_rerank(self, query: str, k: int = 3) -> list[str]:
        candidates = self.s_semantic(query, k * 2)
        if not self.client or not candidates:
            return candidates[:k]
        def score_one(chunk: str) -> tuple[str, float]:
            prompt = (
                f"問題：{query}\n\n文本：{chunk[:500]}\n\n"
                f"請只輸出 0 到 10 的相關度分數（僅數字）："
            )
            resp = self._llm(prompt, max_tokens=10, temperature=0)
            nums = re.findall(r"\d+(?:\.\d+)?", resp or "")
            return chunk, float(nums[0]) if nums else 0.0
        scored = list(self._executor.map(score_one, candidates))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [c for c, _ in scored[:k]]

    def s_multi_query(self, query: str, k: int = 3) -> list[str]:
        queries = [query]
        prompt  = (
            f"將以下問題改寫成 3 個角度不同的繁體中文問題，每行一題，不加編號：\n{query}"
        )
        resp = self._llm(prompt, max_tokens=200, temperature=0.7)
        if resp:
            extras = [
                ln.strip("-• 1234567890.、 ")
                for ln in resp.splitlines() if ln.strip()
            ]
            queries += extras[:3]
        chunks: list[str] = []
        for q in queries:
            chunks.extend(self.s_semantic(q, 2))
        return self._dedupe(chunks, k)

    def s_compress(self, query: str, k: int = 3) -> list[str]:
        chunks = self.s_semantic(query, k)
        if not self.client or not chunks:
            return chunks
        def compress_one(chunk: str) -> str:
            prompt = (
                f"從以下文本中，提取與問題「{query}」最相關的 1-2 句，"
                f"保留繁體中文，不要添加任何解釋：\n\n{chunk}"
            )
            resp = self._llm(prompt, max_tokens=180, temperature=0)
            return (resp or "").strip() or chunk[:350]
        return list(self._executor.map(compress_one, chunks))

    def s_parent_child(self, query: str, k: int = 3) -> list[str]:
        hits = self._chroma_search(query, k * 3, child=True)
        seen_parents: list[int] = []
        for h in hits:
            pidx = h.get("metadata", {}).get("parent_index")
            if isinstance(pidx, int) and pidx not in seen_parents:
                seen_parents.append(pidx)
            if len(seen_parents) >= k:
                break
        return [self.chunks[i] for i in seen_parents if 0 <= i < len(self.chunks)]

    def s_hyde(self, query: str, k: int = 3) -> list[str]:
        prompt = f"請對以下問題給出一段假設性簡短答案（繁體中文）：\n{query}"
        hypo   = self._llm(prompt, max_tokens=250, temperature=0.7) or query
        return self.s_semantic(hypo, k)

    _FN = {
        "semantic":     s_semantic,
        "tfidf":        s_tfidf,
        "hybrid":       s_hybrid,
        "rerank":       s_rerank,
        "multi_query":  s_multi_query,
        "compress":     s_compress,
        "parent_child": s_parent_child,
        "hyde":         s_hyde,
    }

    def generate_answer(self, query: str, strategy_key: str, top_k: int):
        if not self.chunks:
            return "請先上傳並載入 PDF 或 DOCX 文件。", ""
        if not query.strip():
            return "請輸入問題。", ""
        fn = self._FN.get(strategy_key, self.s_semantic)
        try:
            chunks = fn(self, query, int(top_k))
        except Exception as exc:
            return f"檢索失敗：{type(exc).__name__}: {exc}", ""
        if not chunks:
            return (
                "未從文件中檢索到相關片段。請嘗試換個問法、增加 Top-K，或改用其他策略。",
                "",
            )
        context        = "\n\n—\n\n".join(chunks)
        strategy_label = self.STRATEGY_MAP.get(strategy_key, strategy_key)
        source_preview = (
            f"文件：{self.source_name}\n"
            f"策略：{strategy_label} · 片段數：{len(chunks)}\n"
            f"Session：{self.session_id}\n\n"
            f"{'─' * 56}\n\n{context}"
        )
        if not self.client:
            return (
                "⚠ 尚未設定 Groq API Key。\n"
                "請在左欄輸入您的 Groq API Key 並點擊「套用」後再提問。",
                source_preview,
            )
        prompt = f"""請根據以下上下文回答問題。若上下文無相關資訊，請明確說明無法從文件回答，不要自行編造。

上下文：
{context}

問題：{query}

請用繁體中文詳細回答，並以條列方式整理重點："""
        try:
            r = self.client.chat.completions.create(
                model=self.LLM_MODEL,
                messages=[
                    {"role": "system", "content": "你是專業的文件分析與 RAG 問答助手。"},
                    {"role": "user",   "content": prompt},
                ],
                max_tokens=1024,
                temperature=0.3,
            )
            return r.choices[0].message.content, source_preview
        except Exception as exc:
            return f"生成失敗：{type(exc).__name__}: {exc}", source_preview


# ══════════════════════════════════════════════════════════
#  策略資訊（供 UI 顯示用）
# ══════════════════════════════════════════════════════════
STRATEGY_INFO = [
    ("semantic",     "語意搜尋",   "向量相似度，最通用",     "🔍"),
    ("tfidf",        "TF-IDF",     "字元 n-gram 關鍵詞",     "📊"),
    ("hybrid",       "混合搜尋",   "語意 + TF-IDF 合併",     "⚡"),
    ("rerank",       "重新排序",   "LLM 二次評分（並行）",   "🎯"),
    ("multi_query",  "多查詢擴展", "多角度問題聯合搜尋",     "🔄"),
    ("compress",     "上下文壓縮", "LLM 提取關鍵句（並行）", "✂️"),
    ("parent_child", "父子文檔",   "小片段定位→大片段回傳",  "📂"),
    ("hyde",         "HyDE",       "假設答案再語意搜尋",     "💡"),
]

EXAMPLE_QS = [
    "這份文件的主要內容是什麼？",
    "文件中提到哪些重要概念或定義？",
    "有哪些關鍵數據、統計資料或案例？",
    "文件的結論或建議是什麼？",
    "文件提及哪些潛在風險或挑戰？",
]


# ══════════════════════════════════════════════════════════
#  Streamlit 頁面設定
# ══════════════════════════════════════════════════════════
st.set_page_config(
    page_title="多策略 RAG 文件問答 v4",
    page_icon="📚",
    layout="wide",
)

# ── 深色主題 CSS（沿用原版視覺風格） ─────────────────────
st.markdown("""
<style>
    .stApp { background-color: #0f1117; color: #e2e8f0; }
    .hdr-box {
        background: linear-gradient(135deg, #0d1b2a 0%, #1a2744 50%, #0d2137 100%);
        border: 1px solid rgba(99, 179, 237, 0.2);
        border-radius: 20px;
        padding: 28px 36px;
        margin-bottom: 20px;
    }
    .hdr-eyebrow {
        font-size: 11px; letter-spacing: 3px; color: #63b3ed;
        text-transform: uppercase; font-weight: 600; margin-bottom: 8px;
    }
    .hdr-title { font-size: 26px; font-weight: 700; color: #f0f6ff; margin: 0 0 6px; }
    .hdr-sub { font-size: 13px; color: #94a3b8; }
    .pill {
        display: inline-block; margin: 4px 6px 4px 0; padding: 4px 12px;
        border-radius: 20px; font-size: 11px; font-weight: 500;
        background: rgba(99,179,237,0.1); color: #63b3ed;
        border: 1px solid rgba(99,179,237,0.25);
    }
    .sec-label {
        font-size: 11px; letter-spacing: 2px; text-transform: uppercase;
        color: #63b3ed; font-weight: 700; margin: 14px 0 8px;
        border-left: 3px solid #3182ce; padding-left: 8px;
    }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
#  核心資源快取（避免每次互動都重新載入嵌入模型）
# ══════════════════════════════════════════════════════════
@st.cache_resource(show_spinner="正在初始化 RAG 系統與嵌入模型...")
def get_rag_engine() -> MultiStrategyRAG:
    return MultiStrategyRAG(chroma_path="./chroma_db")


rag = get_rag_engine()

# ── session_state 初始化 ──────────────────────────────────
if "strategy" not in st.session_state:
    st.session_state.strategy = "semantic"
if "load_status" not in st.session_state:
    st.session_state.load_status = "尚未載入文件"
if "api_key_status" not in st.session_state:
    env_key = os.getenv("GROQ_API_KEY", "").strip()
    if env_key:
        rag.set_api_key(env_key)
        st.session_state.api_key_status = "✓ 已從環境變數載入"
    else:
        st.session_state.api_key_status = "⚠ 尚未設定 API Key"
if "question_text" not in st.session_state:
    st.session_state.question_text = ""
if "answer_text" not in st.session_state:
    st.session_state.answer_text = ""
if "source_text" not in st.session_state:
    st.session_state.source_text = ""


# ══════════════════════════════════════════════════════════
#  Header
# ══════════════════════════════════════════════════════════
st.markdown("""
<div class="hdr-box">
  <div class="hdr-eyebrow">✦ Intelligent Document Analysis · v4</div>
  <div class="hdr-title">📚 多策略 RAG 文件問答系統</div>
  <div class="hdr-sub">支援 PDF / DOCX 上傳，採用 ChromaDB 持久化向量資料庫與 8 種 RAG 檢索策略</div>
  <div style="margin-top:10px;">
    <span class="pill">▸ Groq API</span>
    <span class="pill">▸ llama-3.1-8b-instant</span>
    <span class="pill">▸ ChromaDB</span>
    <span class="pill">▸ PDF / DOCX</span>
    <span class="pill">▸ 8 種策略</span>
  </div>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
#  左右欄佈局
# ══════════════════════════════════════════════════════════
left_col, right_col = st.columns([1, 2], gap="large")

# ────────────────────────────────────────────────────────
#  左欄：設定區
# ────────────────────────────────────────────────────────
with left_col:

    st.markdown('<div class="sec-label">🔑 Step 0 · Groq API Key</div>', unsafe_allow_html=True)
    api_key_input = st.text_input(
        "API Key", type="password",
        placeholder="gsk_xxxxxxxxxxxxxxxxxxxxxxxx",
        value=os.getenv("GROQ_API_KEY", ""),
        label_visibility="collapsed",
    )
    if st.button("🔑 套用 API Key", use_container_width=True):
        key = (api_key_input or "").strip()
        rag.set_api_key(key)
        if key:
            masked = key[:8] + "••••" + key[-4:] if len(key) > 12 else "••••"
            st.session_state.api_key_status = f"✓ API Key 已套用（{masked}）"
        else:
            st.session_state.api_key_status = "⚠ API Key 已清除"
    st.caption(st.session_state.api_key_status)

    st.divider()

    st.markdown('<div class="sec-label">📄 Step 1 · 上傳文件</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("PDF / DOCX", type=["pdf", "docx"], label_visibility="collapsed")

    if st.button("📄 載入文件", use_container_width=True):
        if uploaded_file is None:
            st.session_state.load_status = "⚠ 請選擇 PDF 或 DOCX 檔案"
        else:
            suffix = Path(uploaded_file.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name
            with st.spinner("正在解析文件、建立向量索引..."):
                st.session_state.load_status = rag.load_document(tmp_path)
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    st.text_area("載入狀態", st.session_state.load_status, height=120, disabled=True)

    st.divider()

    st.markdown('<div class="sec-label">🎯 Step 2 · 選擇 RAG 策略</div>', unsafe_allow_html=True)
    strategy_cols = st.columns(2)
    for i, (key, name, desc, icon) in enumerate(STRATEGY_INFO):
        col = strategy_cols[i % 2]
        is_active = st.session_state.strategy == key
        with col:
            if st.button(
                f"{icon} {name}",
                key=f"strategy_btn_{key}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
                help=desc,
            ):
                st.session_state.strategy = key

    active_name = next(n for k, n, *_ in STRATEGY_INFO if k == st.session_state.strategy)
    active_icon = next(i for k, _, __, i in STRATEGY_INFO if k == st.session_state.strategy)
    st.info(f"{active_icon} 已選擇：**{active_name}**")

    st.divider()

    st.markdown('<div class="sec-label">⚙️ Step 3 · 搜尋參數</div>', unsafe_allow_html=True)
    top_k = st.slider("Top-K 片段數量", min_value=1, max_value=10, value=3, step=1)


# ────────────────────────────────────────────────────────
#  右欄：問答區
# ────────────────────────────────────────────────────────
with right_col:

    st.markdown('<div class="sec-label">✍️ Step 4 · 輸入問題</div>', unsafe_allow_html=True)
    question = st.text_area(
        "問題", value=st.session_state.question_text,
        placeholder="例如：這份文件的核心論點是什麼？",
        height=110, label_visibility="collapsed", key="question_input",
    )

    ask_clicked = st.button("🚀 提問", type="primary", use_container_width=True)

    if ask_clicked:
        with st.spinner(f"正在使用「{active_name}」策略檢索並生成回答..."):
            answer, source = rag.generate_answer(question, st.session_state.strategy, top_k)
        st.session_state.answer_text = answer
        st.session_state.source_text = source

    st.markdown('<div class="sec-label">💬 AI 回答</div>', unsafe_allow_html=True)
    st.text_area(
        "回答", st.session_state.answer_text,
        height=320, disabled=True, label_visibility="collapsed",
        placeholder="回答將顯示於此處...",
    )

    with st.expander("🔎 查看檢索到的文本片段", expanded=False):
        st.text_area(
            "片段", st.session_state.source_text,
            height=260, disabled=True, label_visibility="collapsed",
        )

    st.markdown('<div class="sec-label">📝 範例問題</div>', unsafe_allow_html=True)
    example_cols = st.columns(len(EXAMPLE_QS) // 2 + 1)
    for i, ex in enumerate(EXAMPLE_QS):
        col = example_cols[i % len(example_cols)]
        with col:
            if st.button(ex, key=f"example_{i}", use_container_width=True):
                st.session_state.question_text = ex
                st.rerun()
