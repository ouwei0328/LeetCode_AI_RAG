"""
=============================================================
Step 2: 資料預處理 + 向量化（RAG 核心）
=============================================================
將 LeetCode 題目轉換成可被語義搜尋的向量資料庫
使用 ChromaDB 作為本地向量資料庫
=============================================================
"""

import json
import re
from pathlib import Path
from typing import Optional
from html.parser import HTMLParser

# pip install chromadb langchain langchain-community sentence-transformers
import chromadb
from chromadb.config import Settings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


# ─── HTML 清理工具 ────────────────────────────────────────────────────────────

class HTMLStripper(HTMLParser):
    def __init__(self):
        super().__init__()
        self.reset()
        self.fed = []

    def handle_data(self, d):
        self.fed.append(d)

    def get_data(self):
        return " ".join(self.fed)


def strip_html(html: str) -> str:
    """移除 HTML 標籤，保留純文字"""
    if not html:
        return ""
    s = HTMLStripper()
    s.feed(html)
    text = s.get_data()
    # 清理多餘空白
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def slug_to_text(slug: str) -> str:
    return slug.replace("-", " ").strip()


def extract_solution_text(problem: dict) -> str:
    solution = problem.get("solution")
    if isinstance(solution, dict):
        return strip_html(solution.get("content", ""))
    if isinstance(solution, str):
        return strip_html(solution)
    return ""


def extract_similar_question_titles(problem: dict) -> str:
    raw = problem.get("similarQuestions")
    if not raw:
        return ""

    try:
        items = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError:
        return ""

    if not isinstance(items, list):
        return ""

    titles = [item.get("title", "").strip() for item in items if isinstance(item, dict)]
    return ", ".join([title for title in titles if title])


# ─── 資料預處理 ───────────────────────────────────────────────────────────────

def preprocess_problem(problem: dict) -> Optional[dict]:
    """
    將單一 LeetCode 題目轉換成結構化文件
    
    Returns:
        {
          "id": "1",
          "text": "完整文字內容（供 embedding）",
          "metadata": {...}
        }
    """
    title = problem.get("title", "Unknown")
    qid = problem.get("frontendQuestionId", problem.get("questionFrontendId", "0"))
    difficulty = problem.get("difficulty", "Unknown")
    content = strip_html(problem.get("content", ""))
    slug = problem.get("titleSlug", "")
    slug_text = slug_to_text(slug)
    
    # 題目標籤
    tags = problem.get("topicTags", [])
    tag_names = [t["name"] for t in tags if isinstance(t, dict)]
    tag_str = ", ".join(tag_names) if tag_names else "N/A"
    
    # 提示
    hints = problem.get("hints", [])
    hints_str = "\n".join([f"Hint {i+1}: {h}" for i, h in enumerate(hints)]) if hints else ""
    solution_text = extract_solution_text(problem)
    similar_titles = extract_similar_question_titles(problem)
    
    # 接受率
    ac_rate = problem.get("acRate", 0)
    if isinstance(ac_rate, float):
        ac_rate_str = f"{ac_rate:.1f}%"
    else:
        ac_rate_str = str(ac_rate)

    # 建立供 RAG 使用的文字塊
    text = f"""
Problem #{qid}: {title}
Title Keywords: {slug_text or title}
Difficulty: {difficulty}
Tags: {tag_str}
Acceptance Rate: {ac_rate_str}

Similar Questions: {similar_titles or 'N/A'}

Description:
{content}

{hints_str}

Editorial Notes:
{solution_text[:1500] if solution_text else 'N/A'}
""".strip()

    if len(text) < 50:  # 跳過內容過少的題目
        return None

    return {
        "id": f"leetcode_{qid}",
        "text": text,
        "metadata": {
            "question_id": qid,
            "title": title,
            "difficulty": difficulty,
            "tags": tag_str,
            "slug": slug,
            "url": f"https://leetcode.com/problems/{slug}/",
            "ac_rate": ac_rate_str,
        }
    }


def load_and_preprocess(json_path: str = "data/raw/leetcode_problems.json") -> list[dict]:
    """載入原始資料並預處理"""
    with open(json_path, "r", encoding="utf-8") as f:
        raw_problems = json.load(f)

    print(f"[INFO] 載入 {len(raw_problems)} 筆原始資料")

    processed = []
    for p in raw_problems:
        result = preprocess_problem(p)
        if result:
            processed.append(result)

    print(f"[INFO] 預處理完成，有效題目：{len(processed)} 筆")
    return processed


# ─── 建立向量資料庫 ───────────────────────────────────────────────────────────

def build_vector_db(
    processed_problems: list[dict],
    persist_dir: str = "data/vectordb",
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    batch_size: int = 100,
):
    """
    將預處理後的題目建立成 ChromaDB 向量資料庫
    
    Args:
        processed_problems: 預處理後的題目列表
        persist_dir: 向量資料庫儲存路徑
        embedding_model: 使用的 embedding 模型
        batch_size: 每批次處理數量
    """
    Path(persist_dir).mkdir(parents=True, exist_ok=True)

    print(f"[INFO] 載入 Embedding 模型：{embedding_model}")
    embeddings = HuggingFaceEmbeddings(
        model_name=embedding_model,
        model_kwargs={"device": "cpu"},  # 改成 "cuda" 若有 GPU
        encode_kwargs={"normalize_embeddings": True},
    )

    # 文字分割（針對較長的題目描述）
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
        separators=["\n\n", "\n", " ", ""]
    )

    # 準備批次資料
    all_texts = []
    all_metadatas = []
    all_ids = []

    for item in processed_problems:
        chunks = text_splitter.split_text(item["text"])
        for i, chunk in enumerate(chunks):
            chunk_id = f"{item['id']}_chunk{i}"
            all_texts.append(chunk)
            all_metadatas.append(item["metadata"])
            all_ids.append(chunk_id)

    print(f"[INFO] 總共 {len(all_texts)} 個文字塊，開始建立向量資料庫...")

    # 建立 ChromaDB
    vectordb = Chroma(
        collection_name="leetcode_problems",
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )

    # 批次加入（避免記憶體溢出）
    for i in range(0, len(all_texts), batch_size):
        batch_texts = all_texts[i:i+batch_size]
        batch_meta = all_metadatas[i:i+batch_size]
        batch_ids = all_ids[i:i+batch_size]

        vectordb.add_texts(
            texts=batch_texts,
            metadatas=batch_meta,
            ids=batch_ids
        )

        if (i // batch_size + 1) % 5 == 0:
            print(f"[INFO] 已處理 {min(i+batch_size, len(all_texts))}/{len(all_texts)} 塊")

    vectordb.persist()
    print(f"\n[SUCCESS] 向量資料庫建立完成！儲存於 {persist_dir}")
    print(f"[INFO] 總計 {len(all_texts)} 個向量")
    return vectordb


# ─── 測試檢索功能 ─────────────────────────────────────────────────────────────

def test_retrieval(persist_dir: str = "data/vectordb"):
    """測試 RAG 檢索效果"""
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import Chroma

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectordb = Chroma(
        collection_name="leetcode_problems",
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )

    test_queries = [
        "two sum array hash map",
        "binary tree traversal recursion",
        "dynamic programming longest subsequence",
        "sliding window maximum subarray",
    ]

    for query in test_queries:
        print(f"\n🔍 Query: {query}")
        docs = vectordb.similarity_search(query, k=3)
        for doc in docs:
            meta = doc.metadata
            print(f"  → #{meta['question_id']} {meta['title']} ({meta['difficulty']})")


if __name__ == "__main__":
    # 1. 預處理
    problems = load_and_preprocess("data/raw/leetcode_problems.json")

    # 2. 建立向量資料庫
    vectordb = build_vector_db(problems)

    # 3. 測試
    test_retrieval()
