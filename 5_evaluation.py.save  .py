"""
=============================================================
Step 6: 規則式評估（Rule-based Rubric）
=============================================================
不使用 LLM-as-Judge，改用可重現的 checklist 打分。
執行：python 6_rule_based_evaluation.py
=============================================================
"""

import json
import re
import statistics
from pathlib import Path

from rag_assistant import LeetCodeRAGAssistant


EVAL_QUESTIONS = [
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
]


PATTERNS = {
    "has_idea": [
        r"思路", r"做法", r"核心", r"關鍵", r"策略", r"步驟",
    ],
    "has_code": [
        r"```", r"def\s+\w+\s*\(", r"class\s+\w+", r"for\s+.+:",
    ],
    "has_time_complexity": [
        r"時間複雜度", r"time complexity", r"O\([^)]+\)",
    ],
    "has_space_complexity": [
        r"空間複雜度", r"space complexity", r"額外空間", r"auxiliary space",
    ],
    "has_edge_case": [
        r"邊界", r"特殊情況", r"corner case", r"edge case", r"例如", r"測試",
    ],
    "has_why_explanation": [
        r"為什麼", r"原因", r"因此", r"所以", r"why",
    ],
    "has_algorithm_name": [
        r"binary search", r"bfs", r"dfs", r"dynamic programming", r"dp",
        r"greedy", r"backtracking", r"two pointers", r"sliding window", r"hash",
        r"二分", r"回溯", r"貪心", r"動態規劃",
    ],
    "has_data_structure": [
        r"hash map", r"dictionary", r"set", r"stack", r"queue", r"heap",
        r"linked list", r"tree", r"graph", r"陣列", r"字典", r"雜湊", r"指標",
    ],
    "has_dry_run": [
        r"dry run", r"逐步", r"走一次", r"trace", r"模擬",
    ],
    "has_common_pitfall": [
        r"常見錯誤", r"陷阱", r"注意", r"易錯", r"pitfall", r"bug",
    ],
}


def hit_any(answer: str, pats: list[str]) -> bool:
    for p in pats:
        if re.search(p, answer, re.IGNORECASE):
            return True
    return False


def score_answer(answer: str) -> dict:
    checks = {key: hit_any(answer, pats) for key, pats in PATTERNS.items()}
    score_n = sum(1 for v in checks.values() if v)
    score_100 = round(score_n / len(PATTERNS) * 100, 1)

    missing_items = [k for k, v in checks.items() if not v]

    return {
        "score_n": score_n,
        "checklist_total": len(PATTERNS),
        "score_100": score_100,
        "checks": checks,
        "missing_items": missing_items,
    }


def summarize(results: list[dict]) -> dict:
    if not results:
        return {
            "n_evaluated": 0,
            "avg_score_100": 0.0,
            "p50_score_100": 0.0,
            "p90_score_100": 0.0,
            "pass_rate_70": 0.0,
        }

    scores = [r["rule_score"]["score_100"] for r in results]
    sorted_scores = sorted(scores)

    def percentile(values: list[float], q: float) -> float:
        idx = max(0, min(len(values) - 1, int(round((len(values) - 1) * q))))
        return values[idx]

    return {
        "n_evaluated": len(results),
        "avg_score_100": round(statistics.mean(scores), 2),
        "p50_score_100": percentile(sorted_scores, 0.5),
        "p90_score_100": percentile(sorted_scores, 0.9),
        "pass_rate_70": round(sum(1 for s in scores if s >= 70) / len(scores), 4),
    }


def evaluate_rule_based(assistant: LeetCodeRAGAssistant, n_samples: int = 10) -> dict:
    questions = EVAL_QUESTIONS[:n_samples]
    results = []

    print("=" * 60)
    print("📏 規則式回應評估（Rule-based Rubric）")
    print("=" * 60)

    for i, q in enumerate(questions, 1):
        result = assistant.ask(q, use_history=False)
        answer = result["answer"]
        rule_score = score_answer(answer)

        print(
            f"[{i:2d}] score={rule_score['score_100']:5.1f}/100 "
            f"(checklist {rule_score['score_n']}/{rule_score['checklist_total']}) | {q[:46]}"
        )

        results.append({
            "question": q,
            "mode": result.get("mode"),
            "rule_score": rule_score,
            "answer": answer,
        })

    summary = summarize(results)
    print("\n📈 規則式摘要")
    for k, v in summary.items():
        print(f"  {k:16s}: {v}")


    return {
        "summary": summary,
        "details": results,
    }


def save_report(report: dict, output_path: str = "data/eval_report_rule_based.json"):
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n✅ 規則式評估報告已儲存至 {output_path}")


if __name__ == "__main__":
    assistant = LeetCodeRAGAssistant()
    report = evaluate_rule_based(assistant, n_samples=10)
    save_report(report)
