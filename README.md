# 📚 MultiRAG Studio

**多策略 RAG 文件問答系統** — 上傳 PDF 或 DOCX，即可用 8 種不同的檢索策略針對文件內容提問，並透過 Groq LLM 生成精準的繁體中文回答。

系統採用 **ChromaDB** 作為持久化向量資料庫，搭配多語言 sentence-transformers 嵌入模型，讓每次上傳的文件都能被獨立索引、快速檢索。無論是想比較不同檢索策略的效果差異，還是單純想快速問答一份長文件，都能在同一介面內完成。

---

## ✨ 核心特色

- 📄 **雙格式支援**：PDF 與 DOCX 文件解析，包含表格內容提取
- 🎯 **8 種 RAG 策略**：一鍵切換比較不同檢索方法的效果
- 🗄️ **持久化向量庫**：基於 ChromaDB，重啟後索引不遺失
- ⚡ **並行處理**：重排序與上下文壓縮策略採用多執行緒加速
- 🌐 **繁體中文優化**：Prompt 設計與多語言嵌入模型均針對中文場景調整
- 🖥️ **深色主題介面**：Streamlit 客製化 CSS，視覺體驗更專業

---

## 🎯 8 種 RAG 檢索策略

| 策略 | 名稱 | 說明 |
|---|---|---|
| 1 | 語意搜尋 | 向量相似度搜尋，最通用的基礎策略 |
| 2 | TF-IDF | 字元 n-gram 關鍵詞匹配，適合精確詞彙查找 |
| 3 | 混合搜尋 | 語意搜尋 + TF-IDF 結果合併去重 |
| 4 | 重新排序 | 先粗篩再用 LLM 二次評分排序（並行處理） |
| 5 | 多查詢擴展 | LLM 改寫問題為多個角度，聯合搜尋後彙整 |
| 6 | 上下文壓縮 | LLM 提取每個片段中最相關的關鍵句（並行處理） |
| 7 | 父子文檔 | 用小片段定位，回傳對應的完整大片段以保留上下文 |
| 8 | HyDE | 先生成假設性答案，再用該答案去做語意搜尋 |

---

## 🚀 快速開始

### 1. 安裝依賴

```bash
pip install -r requirements.txt
```

### 2. 設定 Groq API Key（二選一）

**方式一：環境變數**

```bash
export GROQ_API_KEY="gsk_xxxxxxxxxxxxxxxxxxxxxxxx"
```

**方式二：介面輸入**

啟動後直接在左側欄輸入框貼上 API Key，點擊「套用 API Key」即可。

> 🔑 前往 [Groq Console](https://console.groq.com) 免費申請 API Key。

### 3. 啟動應用

```bash
streamlit run app.py
```

啟動後瀏覽器會自動開啟 `http://localhost:8501`。

---

## 📖 使用說明

1. **設定 API Key** — 於左欄輸入 Groq API Key 並套用
2. **上傳文件** — 支援 `.pdf` 與 `.docx`，點擊「載入文件」建立向量索引
3. **選擇策略** — 於策略卡片區選擇欲使用的檢索方式
4. **調整參數** — 拉動 Top-K 滑桿控制檢索片段數量
5. **提問** — 於右欄輸入問題並點擊「提問」，或直接點選範例問題快速測試
6. **檢視來源** — 展開「查看檢索到的文本片段」確認回答依據的原文內容

---

## 🗂️ 專案結構

```
multirag-studio/
├── app.py              # 主程式：RAG 核心邏輯 + Streamlit UI
├── requirements.txt    # Python 套件依賴
├── chroma_db/          # ChromaDB 向量資料庫持久化目錄（自動產生）
└── README.md
```

---

## 🛠️ 技術架構

| 模組 | 技術選型 |
|---|---|
| 前端介面 | Streamlit |
| 向量資料庫 | ChromaDB（PersistentClient） |
| 嵌入模型 | sentence-transformers（paraphrase-multilingual-MiniLM-L12-v2） |
| LLM 推論 | Groq API（llama-3.1-8b-instant） |
| 關鍵詞檢索 | scikit-learn TfidfVectorizer |
| 文件解析 | pypdf（PDF）、python-docx（DOCX） |
| 並行處理 | concurrent.futures.ThreadPoolExecutor |

---

## 📦 依賴套件

```text
streamlit
groq
pypdf
python-docx
sentence-transformers
numpy
chromadb
scikit-learn
```

---

## ⚠️ 注意事項

- 首次啟動需下載嵌入模型，視網路狀況可能需要數十秒至數分鐘
- 每次上傳新文件會清除前一份文件的向量索引（以 `session_id` 區隔）
- 目前僅支援可直接提取文字的 PDF；掃描版（純圖片）PDF 需另行接入 OCR 模組
- LLM 相關策略（重新排序、多查詢擴展、上下文壓縮、HyDE）皆依賴 Groq API，未設定 Key 時僅能使用純檢索功能

---

## 📄 授權

本專案採用 MIT License，歡迎自由使用與修改。
