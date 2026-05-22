# LeetCode AI 助教系統
## 期末報告 — RAG（Retrieval-Augmented Generation）方案

> **課程：** LLM/SLM 應用實作  
> **硬體資源：** RTX 4500 Ada (undergraduate)  
> **架構方案：** RAG + Local Transformers + ChromaDB  

---

## 目錄

1. [專案動機與目標](#1-專案動機與目標)
2. [資料集](#2-資料集)
3. [系統架構](#3-系統架構)
4. [技術細節](#4-技術細節)
5. [評估方法與指標](#5-評估方法與指標)
6. [實驗結果](#6-實驗結果)
7. [Demo 畫面](#7-demo-畫面)
8. [結論與未來工作](#8-結論與未來工作)
9. [參考文獻](#9-參考文獻)

---

## 1. 專案動機與目標

學習演算法時，學生常面臨以下困境：

- 看到題目不知道用什麼演算法
- 看解答直接得到答案，缺乏理解過程
- 無法 24/7 找到助教解答

本專案目標是建構一個 **LeetCode AI 助教**，能夠：

1. 根據學生問題，**語義搜尋**最相關的 LeetCode 題目
2. 提供**循序漸進的提示**（Hint 1 → Hint 2），而非直接給答案
3. 解釋**演算法思路與時間/空間複雜度**
4. 推薦**相似練習題**

---

## 2. 資料集

### 2.1 資料來源

| 來源 | 方法 | 題目數 |
|------|------|--------|
| LeetCode GraphQL API | 直接爬取題目詳情、提示、相似題與題解欄位 | ~3,500 題（含付費） |
| Kaggle Dataset | `gzipchrist/leetcode-problem-dataset` | 3,000 題（開源） |

本專案以 **Kaggle 開源資料集** 為主，並保留 **LeetCode GraphQL API** 版本的資料收集腳本，以便在需要時補充 `solution`、`similarQuestions` 等欄位。實驗版本最終使用 **3,000 筆** 題目建立向量資料庫。

### 2.2 資料欄位

```json
{
  "question_id": "1",
  "title": "Two Sum",
  "titleSlug": "two-sum",
  "difficulty": "Easy",
  "content": "<p>Given an array of integers...</p>",
  "topicTags": [{"name": "Array"}, {"name": "Hash Table"}],
  "hints": ["A really brute force way would be O(n²)"],
  "similarQuestions": "[{\"title\": \"3Sum\"}]",
  "solution": {"content": "<p>Use a hash map...</p>"},
  "acRate": 51.2,
  "url": "https://leetcode.com/problems/two-sum/"
}
```

### 2.3 資料統計

```
總題目數：3,000
├── Easy:   738  (24.6%)
├── Medium: 1,691 (56.4%)
└── Hard:   571  (19.0%)

Top 10 標籤：
  Array (1,538), String (617), Dynamic Programming (530),
  Math (508), Tree (337), Hash Table (312), Depth-First Search (285),
  Sorting (265), Binary Search (244), Greedy (242)
```

### 2.4 資料預處理

```python
def preprocess_problem(problem: dict) -> dict:
    # 1. 移除 HTML 標籤
    content = strip_html(problem["content"])
    solution_text = extract_solution_text(problem)
    similar_titles = extract_similar_question_titles(problem)
    slug_text = problem["titleSlug"].replace("-", " ")
    
    # 2. 建立更完整的結構化文字（供 Embedding）
    text = f"""
    Problem #{qid}: {title}
    Title Keywords: {slug_text or title}
    Difficulty: {difficulty}
    Tags: {tag_str}
    Similar Questions: {similar_titles or 'N/A'}
    Description: {content}
    Hints: {hints_str}
    Editorial Notes: {solution_text[:1500] if solution_text else 'N/A'}
    """
    
    # 3. 文字分割（chunk_size=1000, overlap=100）
    chunks = text_splitter.split_text(text)
    return chunks
```

---

## 3. 系統架構

```
┌─────────────────────────────────────────────────────────────┐
│                      使用者輸入                              │
│           "Two Sum 的 hash map 怎麼解？"                    │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│          Query Normalization + Expansion                    │
│   hash map → hashmap / dictionary / dict                   │
│   DP → dynamic programming / memoization                   │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│   Candidate Retrieval over ChromaDB Vector Store           │
│  sentence-transformers/all-MiniLM-L6-v2 (384 維向量)       │
│   原查詢 + 擴展查詢，各自取 Top-20 候選                     │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│            Heuristic Reranking + Deduplication             │
│   依 title / slug / tags / content overlap 重排序          │
│             保留 Top-5 作為最終檢索結果                     │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│               RAG Prompt 組裝                               │
│   System Prompt + Retrieved Context + 使用者問題            │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│     Qwen/Qwen2.5-Coder-14B-Instruct（本地生成）            │
│      HuggingFace Transformers + GPU / CPU 推論             │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│          AI 助教回應 + 參考題目連結                         │
│             Gradio Web UI 呈現                              │
└─────────────────────────────────────────────────────────────┘
```

---

## 4. 技術細節

### 4.1 Embedding 模型選擇

| 模型 | 維度 | 速度 | 品質 | 選用 |
|------|------|------|------|------|
| `all-MiniLM-L6-v2` | 384 | ⚡ 快 | ★★★☆ | ✅ 選用 |
| `all-mpnet-base-v2` | 768 | 中等 | ★★★★ | - |
| `text-embedding-3-small` | 1536 | 快（API） | ★★★★★ | 備選 |

選用 `all-MiniLM-L6-v2` 原因：
- 可本地執行，無 API 費用
- RTX 4500 Ada 上推論速度 < 50ms
- 英文演算法文本效果良好

### 4.2 向量資料庫：ChromaDB

```python
# 建立持久化向量資料庫
vectordb = Chroma(
    collection_name="leetcode_problems",
    embedding_function=embeddings,
    persist_directory="data/vectordb",
)

# 查詢候選
results = vectordb.similarity_search(query, k=20)
```

**優勢：**
- 完全本地運行，資料隱私有保障
- 支援持久化（不需重複建立）
- 支援 metadata 過濾（難度、標籤）

### 4.3 檢索增強策略

為了改善「演算法關鍵字查詢」的命中率，本專案在基本向量搜尋之外加入兩個輕量級增強：

1. **Query Expansion**  
   針對常見演算法同義詞擴展查詢，例如：
   - `hash map` → `hashmap`, `dictionary`, `dict`
   - `dynamic programming` → `dp`, `memoization`, `tabulation`
   - `maximum subarray` → `kadane`

2. **Heuristic Reranking**  
   將原查詢與擴展查詢的候選結果合併後，依下列特徵重新排序：
   - 題名 `title` 與 `slug` 的 token overlap
   - 題目標籤 `tags` 的關鍵詞重合
   - 題目內容與 query 的詞彙重疊
   - 向量檢索原始排名

這種做法不需要額外訓練 reranker，也不需要重新改寫整個系統架構，便能明顯提升 `Recall@1` 與 `MRR`。

### 4.4 RAG Prompt 設計

```
[System Prompt]
你是 LeetCode AI 助教，協助學生理解演算法。
規則：提供提示而非直接給答案，解釋時間/空間複雜度...

[Retrieved Context]
=== Retrieved LeetCode Problems ===
[Problem 1] #1 Two Sum
Difficulty: Easy | Tags: Array, Hash Table
Content: Given an array of integers nums and an integer target...
────────────────────────────────────────────────

[User Question]
Two Sum 的 hash map 怎麼解？
```

### 4.5 多輪對話管理與本地生成

```python
# 保留最近 3 輪對話（6 條訊息）
messages = self.conversation_history[-6:]
messages.append({"role": "user", "content": rag_user_message})

answer = hf_chat(messages)
```

與 API 型 LLM 相比，本專案的優勢在於：
- 可完全離線執行
- 不需額外 API 費用
- Web UI、CLI、評估腳本可共用同一套本地模型

---

## 5. 評估方法與指標

### 5.1 檢索品質指標

#### Recall@K
$$\text{Recall@K} = \frac{|R \cap \text{Retrieved}_K|}{|R|}$$

其中 $R$ 為相關題目集合，$\text{Retrieved}_K$ 為 Top-K 檢索結果。

#### MRR（Mean Reciprocal Rank）
$$\text{MRR} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}$$

衡量第一個相關結果出現的排名，越高越好。

#### NDCG@K（Normalized Discounted Cumulative Gain）
$$\text{NDCG@K} = \frac{\text{DCG@K}}{\text{IDCG@K}}, \quad \text{DCG@K} = \sum_{i=1}^{K} \frac{\text{rel}_i}{\log_2(i+1)}$$

### 5.2 回應品質指標（Local LLM-as-Judge）

使用同一套本地 Transformers 模型作為 judge，對 AI 助教的回應進行 1-5 分評分：

| 維度 | 說明 |
|------|------|
| **Relevance（相關性）** | 回應是否切題 |
| **Faithfulness（忠實度）** | 是否基於正確的演算法知識 |
| **Pedagogical Quality（教學性）** | 是否有助於學生學習（非直接給答案） |
| **Clarity（清晰度）** | 解釋是否清晰易懂 |

此評估適合用於 **版本回歸比較**，但因為回答者與評審共用同一模型家族，仍可能存在偏樂觀的評分傾向，因此不應完全取代人工評分。

### 5.3 評估資料集

目前正式評估資料集已擴充為 **150 組 Ground Truth**：

- Easy: 50 題
- Medium: 50 題
- Hard: 50 題

每筆樣本均包含：
- `query`
- `relevant_ids`
- `difficulty`

範例如下：

```python
EVAL_DATASET = (
    build_eval_split(EASY_EVAL_QUERIES, "Easy")
    + build_eval_split(MEDIUM_EVAL_QUERIES, "Medium")
    + build_eval_split(HARD_EVAL_QUERIES, "Hard")
)
```

---

## 6. 實驗結果

### 6.1 小規模 Smoke Test（10 題）

在加入 **query expansion + heuristic reranking** 後，原本的 10 題快速驗證集結果如下：

| 指標 | 分數 |
|------|------|
| Recall@1 | 0.85 |
| Recall@3 | 0.95 |
| **Recall@5** | **0.95** |
| MRR | 1.00 |
| NDCG@5 | 0.9613 |
| 平均延遲 | 38.0ms |
| P95 延遲 | 313.3ms |

此結果顯示系統已能更穩定地將正確題目排到前段，尤其對 `Two Sum using hash map` 與 `maximum subarray Kadane algorithm` 等「演算法名稱型查詢」有明顯改善。

### 6.2 正式 150 題評估

由於本專案已將 `EVAL_DATASET` 擴充至 150 題，正式報告應以最新執行的 `python 5_evaluation.py` 結果填入下表：

| 指標 | 正式結果（150 題） |
|------|-------------------|
| Recall@1 | 待填 |
| Recall@3 | 待填 |
| Recall@5 | 待填 |
| MRR | 待填 |
| NDCG@5 | 待填 |
| 平均延遲 | 待填 |
| P95 延遲 | 待填 |

若需要比較不同難度表現，亦可另外列出：
- Easy（50 題）
- Medium（50 題）
- Hard（50 題）

### 6.3 回應品質（Local LLM-as-Judge，1-5分）

| 維度 | 平均分 |
|------|--------|
| Relevance | 5.0 |
| Faithfulness | 5.0 |
| Pedagogical Quality | 5.0 |
| Clarity | 5.0 |

此結果來自 3 題小樣本自評，較適合用於版本回歸追蹤，而非獨立客觀評分。

### 6.4 回應範例

**問題：** "用 hash map 解 Two Sum，為什麼時間複雜度是 O(n)？"

**AI 助教回應（節錄）：**

> 很好的問題！讓我解釋 hash map 解法為什麼能達到 O(n)：
>
> **核心思路：以空間換時間**
>
> ```python
> def twoSum(self, nums: List[int], target: int) -> List[int]:
>     seen = {}  # {數值: 索引}
>     for i, num in enumerate(nums):
>         complement = target - num
>         if complement in seen:     # O(1) 查詢！
>             return [seen[complement], i]
>         seen[num] = i
> ```
>
> **為什麼是 O(n)？**
> - Hash map 的查詢是 O(1)（平均情況）
> - 我們只遍歷陣列一次 → 共 n 次 O(1) 操作
> - 因此整體：O(n) × O(1) = **O(n)**
>
> **空間複雜度：** O(n)（最壞情況儲存所有元素）

---

## 7. Demo 畫面

系統提供 Gradio Web 介面，包含：

- 💬 **AI 對話頁面** — 多輪對話，自動顯示參考題目
- 🔍 **題目搜尋頁面** — 依標籤/難度過濾題目
- ℹ️ **系統資訊頁面** — 架構說明與評估結果

執行方式：
```bash
python 4_gradio_ui.py
# 預設為 7860；若被占用則會自動切換至其他可用埠
```

---

## 8. 結論與未來工作

### 結論

本專案成功建立了基於 RAG 架構的 LeetCode AI 助教：

1. **檢索增強有效**：加入 query expansion 與 reranking 後，小規模驗證集的 `Recall@1` 與 `MRR` 顯著提升
2. **教學導向生成**：系統能針對 LeetCode 題目提供循序漸進的解法提示與複雜度分析
3. **完全本地部署**：Embedding、檢索、生成與評估皆可於本地環境完成
4. **易於擴充**：目前已支援 Web UI、CLI 與批次評估，可持續迭代檢索策略與資料來源

### 未來工作

| 項目 | 說明 |
|------|------|
| 正式 150 題結果整理 | 以最新 `5_evaluation.py` 輸出填入報告表格 |
| HyDE（Hypothetical Document Embedding） | 先讓 LLM 生成假設解答再做向量搜尋 |
| Cross-Encoder Reranking | 使用更強的 reranker 取代目前 heuristic 排序 |
| Hybrid Search | 結合 BM25 與向量搜尋，提升 keyword-heavy query 命中率 |
| 學習進度追蹤 | 記錄學生解題歷史，個人化推薦 |
| 微調 SLM | 用 QLoRA 微調小模型，強化教學風格與程式批改能力 |

---

## 9. 參考文獻

1. Lewis, P. et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS.
2. Reimers, N. & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. EMNLP.
3. [ChromaDB Documentation](https://docs.trychroma.com/)
4. [LangChain RAG Tutorial](https://python.langchain.com/docs/tutorials/rag/)
5. [Hugging Face Transformers](https://huggingface.co/docs/transformers/index)
6. [Qwen2.5-Coder-14B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-14B-Instruct)
7. [LeetCode GraphQL API](https://leetcode.com/graphql)
8. [Kaggle LeetCode Dataset](https://www.kaggle.com/datasets/gzipchrist/leetcode-problem-dataset)

---

## 附錄：安裝與執行

```bash
# 1. 安裝依賴
pip install torch transformers chromadb langchain langchain-community \
            sentence-transformers gradio pandas requests kaggle

# 2. 收集資料（選擇其一）
python 1_data_collection.py        # 直接爬 LeetCode API
# 或
kaggle datasets download -d gzipchrist/leetcode-problem-dataset

# 3. 建立向量資料庫（約需 10-20 分鐘）
python 2_build_vectordb.py

# 4. 啟動 Web 介面
python 4_gradio_ui.py

# 5. 執行評估
python 5_evaluation.py
```

**專案結構：**
```
ai_ta_project/
├── 1_data_collection.py   # 資料收集
├── 2_build_vectordb.py    # 向量資料庫建立
├── 3_rag_assistant.py     # RAG 核心引擎
├── rag_assistant.py       # 匯入相容包裝層
├── 4_gradio_ui.py         # Web 介面
├── 5_evaluation.py        # 評估腳本
├── REPORT.md              # 本報告
└── data/
    ├── raw/               # 原始 JSON 資料
    └── vectordb/          # ChromaDB 持久化檔案
```
