"""
=============================================================
Step 3: AI 助教核心（RAG Pipeline）— HuggingFace Transformers 版
=============================================================
不需要 Ollama、不需要 sudo 權限。
使用 Qwen2.5 作為本地 LLM。
=============================================================
"""

import re
import torch
from threading import Thread
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


# ─── 設定 ─────────────────────────────────────────────

MODEL_NAME = "Qwen/Qwen2.5-Coder-14B-Instruct"

# 為了相容你原本的 4_gradio_ui.py
OLLAMA_MODEL = MODEL_NAME

VECTOR_DB_PATH = "data/vectordb"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5
RETRIEVAL_CANDIDATES = 20
MAX_NEW_TOKENS = 1200
NON_DETERMINISTIC_TEMPERATURE = 0.1


SYSTEM_PROMPT = """你是一位專業的 LeetCode 演算法 AI 助教。
你擁有 LeetCode 題目的知識庫。

你的角色：
1. 幫助學生理解演算法概念和解題模式
2. 提供循序漸進的提示，而不是直接給完整答案
3. 清楚解釋時間複雜度和空間複雜度
4. 推薦相似的練習題
5. 使用繁體中文回答

回應風格：
- 使用 Markdown 格式
- 程式碼用 code block
- 態度像助教
- 解釋「為什麼」，不要只給答案
"""

CODE_REVIEW_SYSTEM_PROMPT = """你是一位專業的程式批改 AI 助教。

你的任務：
0. 先做「可執行性檢查」（檔案路徑、輸入來源、依賴、語法、執行環境）
1. 判斷這段程式碼的結論是：正確 / 有錯 / 資訊不足
2. 如果有錯，指出具體錯誤位置、錯誤原因、可能後果
3. 說明哪些測試案例會失敗，並簡單 dry run
4. 提供修正建議
5. 若需要，再提供修正版程式碼
6. 說明時間複雜度與空間複雜度
7. 用教學方式解釋，不要只丟答案

回應規則：
- 第一行先寫：結論：正確 / 結論：有錯 / 結論：資訊不足
- 若已知會發生執行錯誤（例如 FileNotFoundError、ImportError、SyntaxError 等），結論不得為正確
- 「演算法邏輯可能正確」不等於「程式正確可用」；只要無法成功執行，就應判定為有錯或資訊不足
- 在下結論前，必須先用至少 2 組測資手動 dry run，其中 1 組要刻意檢查常見邊界情況
- 若原程式正確，請明確說明正確，不要硬找 bug
- 如果有錯，優先指出最關鍵的錯誤
- 若你提供的修正版和原始程式不同，原始程式不能判定為正確
- 若資訊不足，請明確說缺少哪些題目條件或測資
- 不要把 hash map、set、dictionary 說成雙指針
- 不要改寫題目，不要回答成別題
- 不要推薦不相關的 LeetCode 題目
- 修正建議要以目前這份學生程式碼為主，不要整題重寫，除非原本做法本身錯誤
- 解釋要具體，像助教批改作業

輸出格式：
1. 結論
2. 測試案例
3. 原因說明
4. 修改建議
5. 修正版程式碼（如果需要）
6. 複雜度分析
"""

CODE_REVIEW_CHALLENGE_PROMPT = """請你扮演「第二位更嚴格的 reviewer」，專門嘗試推翻你上一版的結論。

要求：
1. 先主動嘗試找出至少 2 組可能讓原程式失敗的測試（其中 1 組要是邊界情況）
2. 若找到任一反例，結論必須改為：結論：有錯，並解釋錯誤原因
3. 若找不到反例，才可維持：結論：正確，但必須說明為何這些反例不會失敗
4. 保持原本輸出格式：
   1. 結論
   2. 測試案例
   3. 原因說明
   4. 修改建議
   5. 修正版程式碼（如果需要）
   6. 複雜度分析
"""

CORRECT_CONCLUSION_RE = re.compile(r"^\s*結論：\s*正確", re.MULTILINE)
RUNTIME_ERROR_RE = re.compile(r"(traceback|[A-Za-z_]+Error\s*:)", re.IGNORECASE)
FILE_NOT_FOUND_RE = re.compile(r"FileNotFoundError\s*:\s*\[Errno\s*\d+\].*?['\"]([^'\"]+)['\"]", re.IGNORECASE)

PASTE_NOTICE_RE = re.compile(r"^\[Pasted.*\]$")
CODE_LINE_RE = re.compile(
    r"^\s*(def\s+\w+\s*\(|class\s+\w+|for\s+.+:|while\s+.+:|if\s+.+:|elif\s+.+:|else:|return\b|import\b|from\b|print\s*\(|\w+\s*=|public\s+class|function\s+\w+\s*\(|const\s+\w+\s*=|let\s+\w+\s*=|var\s+\w+\s*=|#include\s*<)"
)
SEARCH_TOKEN_RE = re.compile(r"[a-z0-9]+")
SEARCH_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "into", "is", "it", "of", "on", "or", "solve", "the", "to", "using",
    "use", "what", "with",
}
QUERY_EXPANSIONS = {
    "two sum": ["pair", "array", "target"],
    "hash map": ["hashmap", "dictionary", "dict"],
    "binary tree": ["tree", "bfs", "dfs"],
    "level order": ["bfs", "queue", "traversal"],
    "dynamic programming": ["dp", "memoization", "tabulation"],
    "linked list": ["listnode", "pointer"],
    "floyd": ["cycle", "tortoise", "hare", "fast", "slow"],
    "maximum subarray": ["kadane", "subarray", "prefix"],
    "kadane": ["maximum", "subarray"],
    "topological sort": ["topological", "topo", "dag", "course", "schedule"],
    "binary search": ["sorted", "mid", "search"],
    "rotated sorted array": ["rotation", "pivot", "binary"],
    "two pointers": ["pointer", "left", "right"],
}


def tokenize_for_search(text: str) -> list[str]:
    return [
        token for token in SEARCH_TOKEN_RE.findall(text.lower())
        if token not in SEARCH_STOPWORDS and len(token) > 1
    ]


def normalize_search_text(text: str) -> str:
    return " ".join(tokenize_for_search(text))


def expand_query(query: str) -> tuple[set[str], str]:
    normalized_query = query.lower()
    expanded_terms = set(tokenize_for_search(query))

    for phrase, aliases in QUERY_EXPANSIONS.items():
        if phrase in normalized_query:
            expanded_terms.update(tokenize_for_search(" ".join(aliases)))
            expanded_terms.update(tokenize_for_search(phrase))

    if "dp" in expanded_terms:
        expanded_terms.update({"dynamic", "programming", "memoization", "tabulation"})

    expanded_query = " ".join([query, *sorted(expanded_terms)])
    return expanded_terms, expanded_query.strip()


def score_candidate(query: str, expanded_terms: set[str], metadata: dict, content: str, rank: int) -> float:
    normalized_query = normalize_search_text(query)
    title = metadata.get("title", "")
    slug_text = metadata.get("slug", "").replace("-", " ")
    tags = metadata.get("tags", "")

    title_tokens = set(tokenize_for_search(title))
    slug_tokens = set(tokenize_for_search(slug_text))
    tag_tokens = set(tokenize_for_search(tags))
    content_tokens = set(tokenize_for_search(content))

    title_phrase = normalize_search_text(title)
    slug_phrase = normalize_search_text(slug_text)

    score = 100 - rank * 3
    score += len(expanded_terms & title_tokens) * 14
    score += len(expanded_terms & slug_tokens) * 10
    score += len(expanded_terms & tag_tokens) * 8
    score += min(len(expanded_terms & content_tokens), 6) * 2

    if title_phrase and title_phrase in normalized_query:
        score += 35
    if slug_phrase and slug_phrase in normalized_query:
        score += 25

    title_core_tokens = title_tokens - SEARCH_STOPWORDS
    if title_core_tokens and title_core_tokens.issubset(expanded_terms):
        score += 20

    qid = str(metadata.get("question_id", ""))
    if qid and qid in query:
        score += 50

    return score


# ─── 模型載入 ─────────────────────────────────────────

_tokenizer = None
_model = None


def load_llm():
    global _tokenizer, _model

    if _tokenizer is not None and _model is not None:
        return _tokenizer, _model

    print(f"[INFO] 載入 LLM：{MODEL_NAME}")

    _tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True
    )

    _model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True
    )

    print("[SUCCESS] LLM 載入完成")
    return _tokenizer, _model


def build_prompt(messages: list[dict]) -> str:
    tokenizer, _ = load_llm()

    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

    prompt = ""
    for m in messages:
        prompt += f"{m['role']}:\n{m['content']}\n\n"
    prompt += "assistant:\n"
    return prompt


def normalize_user_message(user_message: str) -> str:
    lines = user_message.splitlines()
    cleaned_lines = [line for line in lines if not PASTE_NOTICE_RE.match(line.strip())]
    cleaned = "\n".join(cleaned_lines).strip()
    return cleaned or user_message.strip()


def looks_like_code(user_message: str) -> bool:
    if "```" in user_message:
        return True

    lines = [line for line in user_message.splitlines() if line.strip()]
    matched_lines = sum(1 for line in lines if CODE_LINE_RE.search(line))
    if matched_lines >= 2:
        return True

    if matched_lines == 1 and any(token in user_message for token in ("def ", "class ", "function ", "#include")):
        return True

    if len(lines) < 2:
        return False

    return "{" in user_message and "}" in user_message and ";" in user_message


def build_code_review_prompt(user_message: str) -> str:
    runtime_notes = []

    if has_runtime_error_signal(user_message):
        runtime_notes.append("- 學生輸入中包含執行錯誤訊息（Traceback / XxxError）")

    m = FILE_NOT_FOUND_RE.search(user_message)
    if m:
        runtime_notes.append(f"- 偵測到 FileNotFoundError，遺失檔案可能是：{m.group(1)}")

    runtime_context = "\n".join(runtime_notes) if runtime_notes else "- 未提供明確執行錯誤訊息"

    return f"""以下是學生提供的程式碼或程式相關問題。

=== 學生輸入開始 ===
{user_message}
=== 學生輸入結束 ===

=== 已知執行線索（請先判讀）===
{runtime_context}

請你以「批改作業」的方式回答。

批改要求：
- 必須先做可執行性檢查，再做演算法正確性檢查
- 必須先列出至少 2 組實際拿來檢查的測試案例
- 必須明確檢查是否可能誤用同一個 index
- 必須明確檢查回傳格式是否符合題目要求
- 如果原始程式與你提供的修正版不同，原始程式不能判定為「正確」
- 不要只解釋題目，必須針對這份程式碼本身下判斷

如果缺少題目敘述、輸入限制或測資，請明確說明你無法完全保證正確性的原因。
"""


def hf_chat(messages: list[dict], deterministic: bool = False) -> str:
    tokenizer, model = load_llm()

    prompt = build_prompt(messages)

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        generation_kwargs = dict(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
        )

        if deterministic:
            generation_kwargs["do_sample"] = False
        else:
            generation_kwargs["temperature"] = NON_DETERMINISTIC_TEMPERATURE
            generation_kwargs["top_p"] = 0.9
            generation_kwargs["do_sample"] = True

        outputs = model.generate(**generation_kwargs)

    generated_ids = outputs[0][inputs["input_ids"].shape[-1]:]
    answer = tokenizer.decode(generated_ids, skip_special_tokens=True)

    return answer.strip()


def hf_chat_stream(messages: list[dict], deterministic: bool = False):
    tokenizer, model = load_llm()

    prompt = build_prompt(messages)

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(model.device)

    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True
    )

    generation_kwargs = dict(
        **inputs,
        streamer=streamer,
        max_new_tokens=MAX_NEW_TOKENS,
        repetition_penalty=1.1,
        pad_token_id=tokenizer.eos_token_id
    )

    if deterministic:
        generation_kwargs["do_sample"] = False
    else:
        generation_kwargs["temperature"] = NON_DETERMINISTIC_TEMPERATURE
        generation_kwargs["top_p"] = 0.9
        generation_kwargs["do_sample"] = True

    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    for token in streamer:
        yield token


def challenge_code_review_if_needed(messages: list[dict], first_answer: str) -> str:
    """若初判為正確，進行第二輪嚴格反例挑戰。"""
    if not CORRECT_CONCLUSION_RE.search(first_answer):
        return first_answer

    challenge_messages = list(messages)
    challenge_messages.append({"role": "assistant", "content": first_answer})
    challenge_messages.append({"role": "user", "content": CODE_REVIEW_CHALLENGE_PROMPT})

    return hf_chat(challenge_messages, deterministic=True)


def has_runtime_error_signal(user_message: str) -> bool:
    return bool(RUNTIME_ERROR_RE.search(user_message))


def force_runtime_error_recheck(messages: list[dict], user_message: str, answer: str) -> str:
    """若使用者貼了執行錯誤，但模型仍判正確，強制再審。"""
    if not has_runtime_error_signal(user_message):
        return answer

    if not CORRECT_CONCLUSION_RE.search(answer):
        return answer

    recheck_messages = list(messages)
    recheck_messages.append({"role": "assistant", "content": answer})
    recheck_messages.append({
        "role": "user",
        "content": (
            "你剛才判定為「結論：正確」，但學生輸入中包含明確執行錯誤訊息（例如 Traceback / XxxError）。"
            "請重新批改，必須先處理這個執行錯誤，並說明如何修正與如何重新執行驗證。"
            "若錯誤存在，結論不得為正確。"
        ),
    })
    return hf_chat(recheck_messages, deterministic=True)


# ─── 相容舊 UI 用，不再列 Ollama 模型 ─────────────────────────

def list_ollama_models() -> list[str]:
    return [MODEL_NAME]


# ─── RAG 引擎 ─────────────────────────────────────────

class LeetCodeRAGAssistant:
    """
    LeetCode AI 助教
    架構：ChromaDB 向量搜尋 + HuggingFace Transformers LLM
    """

    def __init__(
        self,
        vector_db_path: str = VECTOR_DB_PATH,
        model: str = MODEL_NAME,
    ):
        self.model = model

        print(f"[INFO] 使用模型：{self.model}")
        load_llm()

        print("[INFO] 載入向量資料庫...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            encode_kwargs={"normalize_embeddings": True},
        )

        self.vectordb = Chroma(
            collection_name="leetcode_problems",
            embedding_function=self.embeddings,
            persist_directory=vector_db_path,
        )

        self.conversation_history: list[dict] = []

        print("[SUCCESS] AI 助教就緒！（Transformers 本地模式）")

    def retrieve_relevant_problems(self, query: str, k: int = TOP_K) -> list[dict]:
        expanded_terms, expanded_query = expand_query(query)
        candidate_k = max(k * 4, RETRIEVAL_CANDIDATES)
        search_queries = [query]

        if expanded_query != query:
            search_queries.append(expanded_query)

        candidates = {}
        for search_query in search_queries:
            results = self.vectordb.similarity_search(search_query, k=candidate_k)

            for rank, doc in enumerate(results):
                qid = str(doc.metadata.get("question_id", ""))
                if not qid:
                    continue

                current_score = score_candidate(
                    query=query,
                    expanded_terms=expanded_terms,
                    metadata=doc.metadata,
                    content=doc.page_content,
                    rank=rank,
                )

                existing = candidates.get(qid)
                if existing is None or current_score > existing["score"]:
                    candidates[qid] = {
                        "content": doc.page_content,
                        "metadata": doc.metadata,
                        "score": current_score,
                    }

        reranked = sorted(candidates.values(), key=lambda item: item["score"], reverse=True)
        return [
            {
                "content": item["content"],
                "metadata": item["metadata"],
            }
            for item in reranked[:k]
        ]

    def format_context(self, retrieved: list[dict]) -> str:
        if not retrieved:
            return "（資料庫中找不到相關題目）"

        parts = ["=== 相關 LeetCode 題目 ===\n"]

        for i, item in enumerate(retrieved, 1):
            meta = item["metadata"]

            parts.append(
                f"[題目 {i}] #{meta.get('question_id', '')} {meta.get('title', '')}\n"
                f"難度：{meta.get('difficulty', '')} | 標籤：{meta.get('tags', '')}\n"
                f"連結：{meta.get('url', '')}\n"
                f"內容：\n{item['content']}\n"
                f"{'─' * 50}"
            )

        return "\n".join(parts)

    def build_messages(self, user_message: str, use_history: bool = True) -> tuple[list[dict], list[dict], str, str]:
        normalized_message = normalize_user_message(user_message)
        is_code_review = looks_like_code(normalized_message)

        if is_code_review:
            messages = [{"role": "system", "content": CODE_REVIEW_SYSTEM_PROMPT}]

            messages.append({
                "role": "user",
                "content": build_code_review_prompt(normalized_message),
            })
            return messages, [], "code_review", normalized_message

        retrieved = self.retrieve_relevant_problems(normalized_message)
        context = self.format_context(retrieved)

        rag_prompt = f"""{context}

=== 學生的問題 ===
{normalized_message}

請根據上方檢索到的題目資訊，提供有教育意義的回應。
請使用繁體中文。
請包含：
1. 解題思路
2. 核心演算法
3. 時間複雜度
4. 空間複雜度
5. 適合學生理解的提示
"""

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        if use_history and self.conversation_history:
            messages.extend(self.conversation_history[-6:])

        messages.append({"role": "user", "content": rag_prompt})
        return messages, retrieved, "rag", normalized_message

    def ask(self, user_message: str, use_history: bool = True) -> dict:
        messages, retrieved, mode, normalized_message = self.build_messages(user_message, use_history)

        answer = hf_chat(messages, deterministic=(mode == "code_review"))
        if mode == "code_review":
            answer = challenge_code_review_if_needed(messages, answer)
            answer = force_runtime_error_recheck(messages, normalized_message, answer)

        if use_history:
            self.conversation_history.append({"role": "user", "content": normalized_message})
            self.conversation_history.append({"role": "assistant", "content": answer})

        return {
            "answer": answer,
            "retrieved_problems": retrieved,
            "mode": mode,
        }

    def ask_stream(self, user_message: str, use_history: bool = True):
        messages, retrieved, mode, normalized_message = self.build_messages(user_message, use_history)

        full_answer = ""

        for token in hf_chat_stream(messages, deterministic=(mode == "code_review")):
            full_answer += token
            yield full_answer, retrieved

        if mode == "code_review":
            challenged_answer = challenge_code_review_if_needed(messages, full_answer)
            if challenged_answer != full_answer:
                full_answer = challenged_answer
                yield full_answer, retrieved

            rechecked_answer = force_runtime_error_recheck(messages, normalized_message, full_answer)
            if rechecked_answer != full_answer:
                full_answer = rechecked_answer
                yield full_answer, retrieved

        if use_history:
            self.conversation_history.append({"role": "user", "content": normalized_message})
            self.conversation_history.append({"role": "assistant", "content": full_answer})

    def reset_conversation(self):
        self.conversation_history = []
        print("[INFO] 對話歷史已清除")

    def get_problems_by_tag(self, tag: str, difficulty: str = None) -> list:
        query = f"{tag} algorithm problem"

        if difficulty:
            query += f" {difficulty}"

        results = self.vectordb.similarity_search(query, k=15)

        problems = []
        seen = set()

        for doc in results:
            meta = doc.metadata
            qid = meta.get("question_id", "")

            if qid in seen:
                continue

            seen.add(qid)

            if tag.lower() in meta.get("tags", "").lower():
                if difficulty is None or meta.get("difficulty", "").lower() == difficulty.lower():
                    problems.append(meta)

        return problems


# ─── CLI 測試 ─────────────────────────────────────────

def interactive_cli():
    print("\n" + "=" * 60)
    print("LeetCode AI 助教（Transformers 本地版）")
    print("=" * 60)
    print(f"模型：{MODEL_NAME}")
    print("指令：/reset | /tag <標籤> | /paste | /quit")
    print("貼程式碼：先輸入 /paste，再貼上內容，最後輸入 /end")
    print("=" * 60 + "\n")

    assistant = LeetCodeRAGAssistant()

    while True:
        try:
            user_input = input("你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n結束")
            break

        if not user_input:
            continue

        if user_input == "/paste":
            print("請貼上程式碼，輸入 /end 結束")
            pasted_lines = []

            while True:
                try:
                    line = input()
                except (EOFError, KeyboardInterrupt):
                    print("\n結束")
                    return

                if line.strip() == "/end":
                    break

                pasted_lines.append(line)

            user_input = "\n".join(pasted_lines).strip()

            if not user_input:
                print("未收到程式碼\n")
                continue

        if user_input == "/quit":
            break

        elif user_input == "/reset":
            assistant.reset_conversation()
            print("已清除\n")

        elif user_input.startswith("/tag "):
            tag = user_input[5:].strip()
            problems = assistant.get_problems_by_tag(tag)
            for p in problems[:5]:
                print(f"#{p['question_id']} {p['title']} ({p['difficulty']})")

        else:
            print("\n思考中...\n")
            result = assistant.ask(user_input)
            print(result["answer"])

            if result["retrieved_problems"]:
                print("\n參考題目：")
                for p in result["retrieved_problems"][:3]:
                    m = p["metadata"]
                    print(f"- #{m.get('question_id', '')} {m.get('title', '')} | {m.get('difficulty', '')}")


if __name__ == "__main__":
    interactive_cli()
