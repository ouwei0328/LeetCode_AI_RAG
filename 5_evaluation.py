"""
=============================================================
Step 5: RAG 系統評估
=============================================================
評估指標：
  1. Retrieval Quality  - Recall@K, MRR, NDCG
  2. Answer Quality     - Relevance, Faithfulness, Completeness
  3. System Performance - Latency, Throughput
=============================================================
"""

import json
import re
import time
import math
import statistics
from collections import defaultdict
from pathlib import Path
from dataclasses import dataclass
import rag_assistant
from rag_assistant import LeetCodeRAGAssistant


# ─── 評估資料集（Ground Truth） ───────────────────────────────────────────────

EASY_EVAL_QUERIES = [
    ("1", "two sum array hash map"),
    ("9", "palindrome number reverse integer"),
    ("13", "roman to integer conversion"),
    ("14", "longest common prefix strings"),
    ("20", "valid parentheses stack"),
    ("21", "merge two sorted lists linked list"),
    ("26", "remove duplicates from sorted array"),
    ("27", "remove element in place array"),
    ("28", "implement strstr find index of first occurrence in string"),
    ("35", "search insert position binary search"),
    ("58", "length of last word string"),
    ("66", "plus one array carry"),
    ("67", "add binary string"),
    ("69", "sqrt x binary search"),
    ("70", "climbing stairs dynamic programming"),
    ("83", "remove duplicates from sorted list linked list"),
    ("88", "merge sorted array two pointers"),
    ("94", "binary tree inorder traversal dfs"),
    ("100", "same tree recursion"),
    ("101", "symmetric tree binary tree bfs dfs"),
    ("104", "maximum depth of binary tree"),
    ("108", "convert sorted array to binary search tree"),
    ("110", "balanced binary tree"),
    ("111", "minimum depth of binary tree bfs"),
    ("112", "path sum tree recursion"),
    ("118", "pascals triangle dynamic programming"),
    ("121", "best time to buy and sell stock"),
    ("125", "valid palindrome two pointers"),
    ("136", "single number bit manipulation"),
    ("141", "linked list cycle fast slow pointers"),
    ("144", "binary tree preorder traversal"),
    ("145", "binary tree postorder traversal"),
    ("160", "intersection of two linked lists"),
    ("168", "excel sheet column title"),
    ("169", "majority element boyer moore"),
    ("190", "reverse bits bit manipulation"),
    ("191", "number of 1 bits"),
    ("202", "happy number cycle detection"),
    ("203", "remove linked list elements"),
    ("205", "isomorphic strings hashmap"),
    ("206", "reverse linked list iterative"),
    ("217", "contains duplicate hashmap"),
    ("219", "contains duplicate ii sliding window hashmap"),
    ("226", "invert binary tree"),
    ("231", "power of two bit manipulation"),
    ("234", "palindrome linked list fast slow"),
    ("242", "valid anagram hashmap sorting"),
    ("257", "binary tree paths dfs"),
    ("268", "missing number xor"),
    ("283", "move zeroes two pointers"),
]

MEDIUM_EVAL_QUERIES = [
    ("2", "add two numbers linked list carry"),
    ("3", "longest substring without repeating characters sliding window"),
    ("5", "longest palindromic substring expand around center"),
    ("6", "zigzag conversion string simulation"),
    ("8", "string to integer atoi parsing"),
    ("11", "container with most water two pointers"),
    ("15", "3sum sorting two pointers"),
    ("17", "letter combinations of a phone number backtracking"),
    ("19", "remove nth node from end of list two pointers"),
    ("22", "generate parentheses backtracking"),
    ("24", "swap nodes in pairs linked list"),
    ("33", "search in rotated sorted array binary search"),
    ("34", "find first and last position of element in sorted array"),
    ("36", "valid sudoku board validation"),
    ("39", "combination sum backtracking"),
    ("45", "jump game ii greedy"),
    ("46", "permutations backtracking"),
    ("49", "group anagrams hashmap"),
    ("54", "spiral matrix simulation"),
    ("55", "jump game greedy"),
    ("56", "merge intervals sorting"),
    ("57", "insert interval merging"),
    ("62", "unique paths dynamic programming"),
    ("64", "minimum path sum grid dp"),
    ("71", "simplify path stack"),
    ("73", "set matrix zeroes matrix in place"),
    ("74", "search a 2d matrix binary search"),
    ("75", "sort colors dutch national flag"),
    ("77", "combinations backtracking"),
    ("78", "subsets backtracking"),
    ("79", "word search dfs backtracking"),
    ("90", "subsets ii duplicates backtracking"),
    ("91", "decode ways dynamic programming"),
    ("98", "validate binary search tree inorder"),
    ("102", "binary tree level order traversal bfs"),
    ("103", "binary tree zigzag level order traversal bfs"),
    ("105", "construct binary tree from preorder and inorder traversal"),
    ("114", "flatten binary tree to linked list"),
    ("128", "longest consecutive sequence hashmap"),
    ("130", "surrounded regions dfs"),
    ("133", "clone graph bfs dfs"),
    ("134", "gas station greedy"),
    ("138", "copy list with random pointer hashmap"),
    ("139", "word break dynamic programming memoization"),
    ("142", "linked list cycle ii floyd"),
    ("146", "lru cache design"),
    ("150", "evaluate reverse polish notation stack"),
    ("152", "maximum product subarray dynamic programming"),
    ("153", "find minimum in rotated sorted array binary search"),
    ("162", "find peak element binary search"),
]

HARD_EVAL_QUERIES = [
    ("4", "median of two sorted arrays binary search"),
    ("10", "regular expression matching dynamic programming"),
    ("23", "merge k sorted lists heap divide conquer"),
    ("25", "reverse nodes in k group linked list"),
    ("30", "substring with concatenation of all words sliding window"),
    ("32", "longest valid parentheses stack dynamic programming"),
    ("37", "sudoku solver backtracking"),
    ("41", "first missing positive array in place"),
    ("42", "trapping rain water two pointers"),
    ("44", "wildcard matching dynamic programming"),
    ("51", "n queens backtracking"),
    ("52", "n queens ii counting backtracking"),
    ("65", "valid number parser finite state"),
    ("68", "text justification simulation"),
    ("72", "edit distance dynamic programming"),
    ("76", "minimum window substring sliding window"),
    ("84", "largest rectangle in histogram monotonic stack"),
    ("85", "maximal rectangle matrix stack"),
    ("87", "scramble string recursion dynamic programming"),
    ("115", "distinct subsequences dynamic programming"),
    ("123", "best time to buy and sell stock iii dynamic programming"),
    ("124", "binary tree maximum path sum dfs"),
    ("126", "word ladder ii bfs shortest paths"),
    ("127", "word ladder bfs"),
    ("132", "palindrome partitioning ii dynamic programming"),
    ("135", "candy greedy"),
    ("140", "word break ii backtracking memoization"),
    ("149", "max points on a line geometry"),
    ("154", "find minimum in rotated sorted array ii binary search duplicates"),
    ("164", "maximum gap bucket sort"),
    ("188", "best time to buy and sell stock iv dp"),
    ("212", "word search ii trie backtracking"),
    ("214", "shortest palindrome kmp"),
    ("218", "the skyline problem sweep line"),
    ("224", "basic calculator stack"),
    ("239", "sliding window maximum deque"),
    ("273", "integer to english words recursion"),
    ("282", "expression add operators backtracking"),
    ("295", "find median from data stream two heaps"),
    ("297", "serialize and deserialize binary tree design"),
    ("301", "remove invalid parentheses bfs backtracking"),
    ("312", "burst balloons interval dp"),
    ("315", "count of smaller numbers after self fenwick tree"),
    ("321", "create maximum number greedy stack"),
    ("329", "longest increasing path in a matrix dfs memoization"),
    ("336", "palindrome pairs trie hashmap"),
    ("352", "data stream as disjoint intervals design"),
    ("354", "russian doll envelopes lis sorting"),
    ("403", "frog jump dynamic programming"),
    ("407", "trapping rain water ii heap bfs"),
]


def build_eval_split(entries: list[tuple[str, str]], difficulty: str) -> list[dict]:
    return [
        {
            "query": query,
            "relevant_ids": [qid],
            "difficulty": difficulty,
        }
        for qid, query in entries
    ]


EVAL_DATASET = (
    build_eval_split(EASY_EVAL_QUERIES, "Easy")
    + build_eval_split(MEDIUM_EVAL_QUERIES, "Medium")
    + build_eval_split(HARD_EVAL_QUERIES, "Hard")
)


if len(EASY_EVAL_QUERIES) < 50 or len(MEDIUM_EVAL_QUERIES) < 50 or len(HARD_EVAL_QUERIES) < 50:
    raise ValueError("Each difficulty split in EVAL_DATASET must contain at least 50 samples")


# ─── 評估指標計算 ─────────────────────────────────────────────────────────────

@dataclass
class RetrievalMetrics:
    recall_at_1: float = 0.0
    recall_at_3: float = 0.0
    recall_at_5: float = 0.0
    mrr: float = 0.0          # Mean Reciprocal Rank
    ndcg_at_5: float = 0.0    # Normalized Discounted Cumulative Gain


def normalize_ids(ids: list) -> list[str]:
    """統一題號型別，避免 int / str 混用影響評估。"""
    return [str(i) for i in ids if i is not None]


def compute_p95(values: list[float]) -> float:
    """用最小樣本可用的方式計算 p95。"""
    if not values:
        return 0.0

    sorted_values = sorted(values)
    index = max(0, math.ceil(len(sorted_values) * 0.95) - 1)
    return sorted_values[index]


def build_retrieval_summary(
    recalls_1: list[float],
    recalls_3: list[float],
    recalls_5: list[float],
    mrrs: list[float],
    ndcgs: list[float],
    latencies: list[float],
) -> dict:
    """彙整 retrieval 指標。"""
    if not latencies:
        return {
            "n_queries": 0,
            "Recall@1": 0.0,
            "Recall@3": 0.0,
            "Recall@5": 0.0,
            "MRR": 0.0,
            "NDCG@5": 0.0,
            "avg_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
        }

    return {
        "n_queries": len(latencies),
        "Recall@1": round(statistics.mean(recalls_1), 4),
        "Recall@3": round(statistics.mean(recalls_3), 4),
        "Recall@5": round(statistics.mean(recalls_5), 4),
        "MRR": round(statistics.mean(mrrs), 4),
        "NDCG@5": round(statistics.mean(ndcgs), 4),
        "avg_latency_ms": round(statistics.mean(latencies) * 1000, 1),
        "p95_latency_ms": round(compute_p95(latencies) * 1000, 1),
    }


def extract_json_object(text: str) -> dict | None:
    """從模型輸出中提取第一個 JSON 物件。"""
    json_match = re.search(r'\{.*\}', text, re.DOTALL)
    if not json_match:
        return None

    try:
        return json.loads(json_match.group())
    except json.JSONDecodeError:
        return None


def coerce_score(value) -> int | None:
    """將評分轉成 1-5 的整數。"""
    try:
        score = int(value)
    except (TypeError, ValueError):
        return None

    if 1 <= score <= 5:
        return score
    return None


def parse_verdict(answer: str) -> str:
    """從批改回覆第一行解析結論。"""
    m = re.search(r"^\s*結論：\s*(正確|有錯|資訊不足)", answer, re.MULTILINE)
    if not m:
        return "unknown"
    return m.group(1)


def run_local_llm_judge(question: str, answer: str) -> dict | None:
    """使用本地 Transformers 模型進行離線評分。"""
    judge_prompt = """You are an evaluator for a LeetCode teaching assistant.

Score the answer from 1 to 5 on these dimensions:
- relevance
- faithfulness
- pedagogical
- clarity

Scoring rules:
- 1 = very poor
- 3 = acceptable
- 5 = excellent

Return ONLY valid JSON with this schema:
{"relevance": 1-5, "faithfulness": 1-5, "pedagogical": 1-5, "clarity": 1-5, "comments": "brief comment"}
"""

    judge_input = f"Question:\n{question}\n\nAnswer:\n{answer}"
    messages = [
        {"role": "system", "content": judge_prompt},
        {"role": "user", "content": judge_input},
    ]
    raw_output = rag_assistant._MODULE.hf_chat(messages, deterministic=True)
    return extract_json_object(raw_output)


def compute_recall_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    """計算 Recall@K"""
    retrieved_top_k = set(retrieved_ids[:k])
    relevant_set = set(relevant_ids)
    if not relevant_set:
        return 0.0
    return len(retrieved_top_k & relevant_set) / len(relevant_set)


def compute_mrr(retrieved_ids: list[str], relevant_ids: list[str]) -> float:
    """計算 MRR（Mean Reciprocal Rank）"""
    relevant_set = set(relevant_ids)
    for rank, rid in enumerate(retrieved_ids, 1):
        if rid in relevant_set:
            return 1.0 / rank
    return 0.0


def compute_ndcg(retrieved_ids: list[str], relevant_ids: list[str], k: int = 5) -> float:
    """計算 NDCG@K"""
    relevant_set = set(relevant_ids)
    
    def dcg(ids):
        score = 0.0
        for i, rid in enumerate(ids[:k], 1):
            rel = 1 if rid in relevant_set else 0
            score += rel / math.log2(i + 1)
        return score
    
    actual_dcg = dcg(retrieved_ids)
    ideal_dcg = dcg(list(relevant_ids)[:k])  # 理想排序
    
    if ideal_dcg == 0:
        return 0.0
    return actual_dcg / ideal_dcg


# ─── 主要評估流程 ─────────────────────────────────────────────────────────────

def evaluate_retrieval(assistant: LeetCodeRAGAssistant, eval_data: list = EVAL_DATASET) -> dict:
    """
    評估 RAG 系統的檢索效果
    
    Returns:
        包含各項指標的評估報告
    """
    print("=" * 60)
    print("📊 開始評估 RAG 系統...")
    print("=" * 60)

    recalls_1, recalls_3, recalls_5 = [], [], []
    mrrs, ndcgs = [], []
    latencies = []
    by_difficulty_metrics = defaultdict(lambda: {
        "recalls_1": [],
        "recalls_3": [],
        "recalls_5": [],
        "mrrs": [],
        "ndcgs": [],
        "latencies": [],
    })

    per_query_results = []

    for i, sample in enumerate(eval_data):
        query = sample["query"]
        relevant_ids = normalize_ids(sample["relevant_ids"])
        difficulty = sample.get("difficulty", "Unknown")

        start = time.perf_counter()
        retrieved = assistant.retrieve_relevant_problems(query, k=5)
        latency = time.perf_counter() - start

        retrieved_ids = normalize_ids(
            [r["metadata"].get("question_id") for r in retrieved]
        )

        r1 = compute_recall_at_k(retrieved_ids, relevant_ids, 1)
        r3 = compute_recall_at_k(retrieved_ids, relevant_ids, 3)
        r5 = compute_recall_at_k(retrieved_ids, relevant_ids, 5)
        mrr = compute_mrr(retrieved_ids, relevant_ids)
        ndcg = compute_ndcg(retrieved_ids, relevant_ids, 5)

        recalls_1.append(r1)
        recalls_3.append(r3)
        recalls_5.append(r5)
        mrrs.append(mrr)
        ndcgs.append(ndcg)
        latencies.append(latency)

        bucket = by_difficulty_metrics[difficulty]
        bucket["recalls_1"].append(r1)
        bucket["recalls_3"].append(r3)
        bucket["recalls_5"].append(r5)
        bucket["mrrs"].append(mrr)
        bucket["ndcgs"].append(ndcg)
        bucket["latencies"].append(latency)

        per_query_results.append({
            "query": query,
            "difficulty": difficulty,
            "relevant_ids": relevant_ids,
            "retrieved_ids": retrieved_ids[:5],
            "recall@1": round(r1, 3),
            "recall@3": round(r3, 3),
            "recall@5": round(r5, 3),
            "mrr": round(mrr, 3),
            "ndcg@5": round(ndcg, 3),
            "latency_ms": round(latency * 1000, 1),
            "retrieved_titles": [r["metadata"]["title"] for r in retrieved[:3]],
        })

        hit = "✅" if r5 > 0 else "❌"
        print(f"[{i+1:2d}] {hit} R@1={r1:.2f} R@5={r5:.2f} MRR={mrr:.2f} | {query[:50]}")

    # 彙總結果
    summary = build_retrieval_summary(recalls_1, recalls_3, recalls_5, mrrs, ndcgs, latencies)
    by_difficulty = {
        difficulty: build_retrieval_summary(
            metrics["recalls_1"],
            metrics["recalls_3"],
            metrics["recalls_5"],
            metrics["mrrs"],
            metrics["ndcgs"],
            metrics["latencies"],
        )
        for difficulty, metrics in sorted(by_difficulty_metrics.items())
    }

    print("\n" + "=" * 60)
    print("📈 評估結果摘要")
    print("=" * 60)
    for k, v in summary.items():
        print(f"  {k:20s}: {v}")

    print("\n📚 依難度分組")
    print("=" * 60)
    for difficulty, metrics in by_difficulty.items():
        print(
            f"  {difficulty:6s} | n={metrics['n_queries']:2d} | "
            f"R@5={metrics['Recall@5']:.4f} | MRR={metrics['MRR']:.4f} | "
            f"NDCG@5={metrics['NDCG@5']:.4f}"
        )

    return {
        "summary": summary,
        "by_difficulty": by_difficulty,
        "per_query": per_query_results,
    }


def evaluate_answer_quality(assistant: LeetCodeRAGAssistant, n_samples: int = 5) -> dict:
    """
    使用本地 Transformers 模型自評回應品質（離線 LLM-as-Judge）
    評估維度：相關性、忠實度、完整性、教學性
    """
    test_questions = [
        "用 Python 解 Two Sum，要求 O(n) 時間複雜度",
        "動態規劃解 Longest Increasing Subsequence 的思路",
        "Quick Sort 的 partition 怎麼寫？",
        "請解釋 Binary Search 為什麼不會無限迴圈",
        "Valid Parentheses 怎麼用 stack，時間空間複雜度？",
        "為什麼 Merge Sort 是穩定排序？",
        "Linked List Cycle 用快慢指針怎麼證明會相遇？",
        "Top K Frequent Elements 可以怎麼做？",
        "Word Break 的 DP 狀態定義是什麼？",
        "LRU Cache 為什麼需要 hash map + doubly linked list？",
        "3Sum 怎麼避免重複答案？",
        "Minimum Window Substring 的滑動視窗不變量是什麼？",
        "Binary Tree Level Order Traversal 用 BFS 怎麼寫？",
        "Longest Palindromic Substring 為什麼中心擴展可行？",
        "Trapping Rain Water 雙指針法直覺怎麼理解？",
        "Coin Change 怎麼判斷無解？",
        "KMP 的 lps 陣列是什麼？",
        "Dijkstra 不能處理負權邊的原因是什麼？",
        "Union-Find 的 path compression 為什麼快？",
        "N-Queens 回溯如何剪枝？",
    ][:n_samples]

    scores = {"relevance": [], "faithfulness": [], "pedagogical": [], "clarity": []}
    
    print("\n" + "=" * 60)
    print("🧑‍⚖️ 評估回應品質（LLM-as-Judge）...")
    print("=" * 60)

    for q in test_questions:
        result = assistant.ask(q, use_history=False)
        answer = result["answer"]

        try:
            eval_result = run_local_llm_judge(q, answer)
        except Exception as e:
            print(f"  ⚠️ 呼叫評分模型失敗：{e}")
            continue

        if not eval_result:
            print("  ⚠️ 解析評分失敗：模型未回傳有效 JSON")
            continue

        normalized_scores = {}
        for dim in scores:
            score = coerce_score(eval_result.get(dim))
            if score is None:
                print(f"  ⚠️ 評分欄位無效：{dim}={eval_result.get(dim)!r}")
                normalized_scores = {}
                break
            normalized_scores[dim] = score

        if not normalized_scores:
            continue

        for dim, score in normalized_scores.items():
            scores[dim].append(score)

        print(f"  Q: {q[:50]}")
        print(
            f"     → R:{normalized_scores['relevance']}/5 F:{normalized_scores['faithfulness']}/5 "
            f"P:{normalized_scores['pedagogical']}/5 C:{normalized_scores['clarity']}/5"
        )
        print(f"     💬 {eval_result.get('comments', '')}\n")

    if not any(scores.values()):
        return {
            "skipped": True,
            "reason": "no valid local-judge scores collected",
        }

    avg_scores = {
        dim: round(statistics.mean(vals), 2) if vals else 0
        for dim, vals in scores.items()
    }
    avg_scores["judge_backend"] = "local_transformers"
    avg_scores["n_evaluated"] = len(scores["relevance"])
    
    print("平均分數：", avg_scores)
    return avg_scores


def evaluate_ranking_diagnostics(per_query: list[dict]) -> dict:
    """補充排名診斷：Top1/Top5 命中率、平均正確排名。"""
    if not per_query:
        return {
            "top1_hit_rate": 0.0,
            "top5_hit_rate": 0.0,
            "avg_first_relevant_rank": None,
        }

    top1_hits = 0
    top5_hits = 0
    first_ranks = []

    for item in per_query:
        relevant = set(normalize_ids(item.get("relevant_ids", [])))
        retrieved = normalize_ids(item.get("retrieved_ids", []))

        first_rank = None
        for idx, rid in enumerate(retrieved, 1):
            if rid in relevant:
                first_rank = idx
                break

        if first_rank == 1:
            top1_hits += 1
        if first_rank is not None and first_rank <= 5:
            top5_hits += 1
            first_ranks.append(first_rank)

    n = len(per_query)
    return {
        "top1_hit_rate": round(top1_hits / n, 4),
        "top5_hit_rate": round(top5_hits / n, 4),
        "avg_first_relevant_rank": round(statistics.mean(first_ranks), 3) if first_ranks else None,
    }


def evaluate_code_review_quality(assistant: LeetCodeRAGAssistant) -> dict:
    """評估 code review 模式：結論格式遵循率與判斷正確率。"""
    samples = [
        {
            "name": "python_name_error",
            "expected": "有錯",
            "code": """def add(a, b):\n    return a + c\n\nprint(add(1, 2))""",
        },
        {
            "name": "python_file_not_found",
            "expected": "有錯",
            "code": """import pandas as pd\ndf = pd.read_csv('missing_data.csv')\nprint(df.shape)""",
        },
        {
            "name": "python_correct_two_sum",
            "expected": "正確",
            "code": """def twoSum(nums, target):\n    seen = {}\n    for i, x in enumerate(nums):\n        need = target - x\n        if need in seen:\n            return [seen[need], i]\n        seen[x] = i\n\nprint(twoSum([2,7,11,15], 9))""",
        },
    ]

    results = []
    verdict_matches = 0
    format_ok = 0

    print("\n" + "=" * 60)
    print("🧪 評估程式批改品質（Code Review）...")
    print("=" * 60)

    for s in samples:
        result = assistant.ask(s["code"], use_history=False)
        answer = result["answer"]
        verdict = parse_verdict(answer)
        is_match = verdict == s["expected"]
        has_format = verdict in {"正確", "有錯", "資訊不足"}

        verdict_matches += 1 if is_match else 0
        format_ok += 1 if has_format else 0

        print(f"  - {s['name']}: expected={s['expected']} predicted={verdict} {'✅' if is_match else '❌'}")

        results.append({
            "name": s["name"],
            "expected": s["expected"],
            "predicted": verdict,
            "mode": result.get("mode"),
            "is_match": is_match,
        })

    n = len(samples)
    summary = {
        "n_samples": n,
        "verdict_accuracy": round(verdict_matches / n, 4),
        "verdict_format_compliance": round(format_ok / n, 4),
        "details": results,
    }
    print("Code review 指標：", {k: v for k, v in summary.items() if k != "details"})
    return summary


# ─── 生成評估報告 ─────────────────────────────────────────────────────────────

def generate_report(retrieval_results: dict, answer_scores: dict, output_path: str = "data/eval_report.json"):
    """儲存完整評估報告"""
    report = {
        "retrieval_metrics": retrieval_results["summary"],
        "retrieval_metrics_by_difficulty": retrieval_results.get("by_difficulty", {}),
        "answer_quality_scores": answer_scores,
        "per_query_details": retrieval_results["per_query"],
    }
    
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    print(f"\n✅ 評估報告已儲存至 {output_path}")
    return report


if __name__ == "__main__":
    assistant = LeetCodeRAGAssistant()
    
    # 1. 評估檢索品質
    retrieval_results = evaluate_retrieval(assistant)
    ranking_diagnostics = evaluate_ranking_diagnostics(retrieval_results["per_query"])
    
    # 2. 評估回應品質
    answer_scores = evaluate_answer_quality(assistant, n_samples=10)
    code_review_scores = evaluate_code_review_quality(assistant)

    print("\n🔎 排名診斷：", ranking_diagnostics)
    
    # 3. 生成報告
    report = generate_report(retrieval_results, answer_scores)
    report["ranking_diagnostics"] = ranking_diagnostics
    report["code_review_scores"] = code_review_scores

    with Path("data/eval_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
