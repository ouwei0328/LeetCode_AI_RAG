"""
=============================================================
Step 1: LeetCode 資料收集
=============================================================
方法 A: 使用 Kaggle 開源 LeetCode 資料集（推薦，無需登入）
方法 B: 使用 LeetCode GraphQL API 爬取（需要帳號）
=============================================================
"""

import json
import time
import requests
import pandas as pd
from pathlib import Path

# ─── 方法 A: Kaggle Dataset（推薦） ─────────────────────────────────────────
# 1. 先安裝 kaggle CLI: pip install kaggle
# 2. 設定 API key: ~/.kaggle/kaggle.json
# 3. 執行下方指令下載資料集

KAGGLE_DOWNLOAD_CMD = """
# 終端機執行：
kaggle datasets download -d gzipchrist/leetcode-problem-dataset
unzip leetcode-problem-dataset.zip -d data/raw/
"""

# ─── 方法 B: LeetCode GraphQL API ────────────────────────────────────────────

LEETCODE_GRAPHQL_URL = "https://leetcode.com/graphql"

PROBLEM_LIST_QUERY = """
query problemsetQuestionList($categorySlug: String, $limit: Int, $skip: Int, $filters: QuestionListFilterInput) {
  problemsetQuestionList: questionList(
    categorySlug: $categorySlug
    limit: $limit
    skip: $skip
    filters: $filters
  ) {
    total: totalNum
    questions: data {
      acRate
      difficulty
      freqBar
      frontendQuestionId: questionFrontendId
      isFavor
      paidOnly: isPaidOnly
      status
      title
      titleSlug
      topicTags {
        name
        id
        slug
      }
      hasSolution
      hasVideoSolution
    }
  }
}
"""

PROBLEM_DETAIL_QUERY = """
query questionData($titleSlug: String!) {
  question(titleSlug: $titleSlug) {
    questionId
    questionFrontendId
    title
    titleSlug
    content
    difficulty
    topicTags {
      name
      slug
    }
    hints
    solution {
      content
    }
    similarQuestions
    stats
    exampleTestcases
  }
}
"""


def fetch_problem_list(limit: int = 50, skip: int = 0) -> dict:
    """抓取題目列表"""
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0",
        "Referer": "https://leetcode.com/problemset/",
    }
    payload = {
        "query": PROBLEM_LIST_QUERY,
        "variables": {
            "categorySlug": "",
            "limit": limit,
            "skip": skip,
            "filters": {}
        }
    }
    resp = requests.post(LEETCODE_GRAPHQL_URL, json=payload, headers=headers, timeout=10)
    resp.raise_for_status()
    return resp.json()


def fetch_problem_detail(title_slug: str) -> dict:
    """抓取單一題目詳情"""
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0",
        "Referer": f"https://leetcode.com/problems/{title_slug}/",
    }
    payload = {
        "query": PROBLEM_DETAIL_QUERY,
        "variables": {"titleSlug": title_slug}
    }
    resp = requests.post(LEETCODE_GRAPHQL_URL, json=payload, headers=headers, timeout=10)
    resp.raise_for_status()
    return resp.json()


def collect_problems(target_count: int = 3000, output_path: str = "data/raw/leetcode_problems.json"):
    """
    主要爬取函數：收集 target_count 筆 LeetCode 題目
    
    Args:
        target_count: 目標題目數量（預設 3000）
        output_path:  輸出 JSON 路徑
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    all_problems = []
    batch_size = 50
    skip = 0

    print(f"[INFO] 開始收集 LeetCode 題目，目標：{target_count} 筆")

    # Phase 1: 抓題目列表
    while len(all_problems) < target_count:
        try:
            data = fetch_problem_list(limit=batch_size, skip=skip)
            questions = data["data"]["problemsetQuestionList"]["questions"]
            total_available = data["data"]["problemsetQuestionList"]["total"]

            if not questions:
                print("[INFO] 沒有更多題目了")
                break

            all_problems.extend(questions)
            skip += batch_size
            print(f"[INFO] 已收集 {len(all_problems)}/{min(target_count, total_available)} 筆基本資料")
            time.sleep(1)  # 避免 rate limit

        except requests.RequestException as e:
            print(f"[ERROR] 請求失敗：{e}，等待 5 秒後重試...")
            time.sleep(5)

    all_problems = all_problems[:target_count]

    # Phase 2: 抓每題詳細內容
    print(f"\n[INFO] 開始抓取詳細內容（共 {len(all_problems)} 題）...")
    detailed_problems = []

    for i, problem in enumerate(all_problems):
        slug = problem.get("titleSlug", "")
        if not slug:
            continue

        try:
            detail_data = fetch_problem_detail(slug)
            question_detail = detail_data.get("data", {}).get("question", {})
            if question_detail:
                # 合併基本資訊 + 詳細資訊
                merged = {**problem, **question_detail}
                detailed_problems.append(merged)

            if (i + 1) % 50 == 0:
                print(f"[INFO] 詳細資料進度：{i+1}/{len(all_problems)}")
                # 每 50 筆儲存一次（防止中斷遺失）
                with open(output_path, "w", encoding="utf-8") as f:
                    json.dump(detailed_problems, f, ensure_ascii=False, indent=2)

            time.sleep(0.5)  # 禮貌性延遲

        except requests.RequestException as e:
            print(f"[WARN] 題目 {slug} 抓取失敗：{e}")
            detailed_problems.append(problem)  # 保留基本資料

    # 最終儲存
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(detailed_problems, f, ensure_ascii=False, indent=2)

    print(f"\n[SUCCESS] 完成！共儲存 {len(detailed_problems)} 筆題目至 {output_path}")
    return detailed_problems


# ─── 從 Kaggle CSV 載入（替代方案）─────────────────────────────────────────

def load_from_kaggle_csv(csv_path: str = "data/raw/LeetCode_Questions_With_Tags_and_Stats.csv") -> list:
    """
    從 Kaggle 下載的 CSV 讀取資料
    Dataset: https://www.kaggle.com/datasets/gzipchrist/leetcode-problem-dataset
    """
    df = pd.read_csv(csv_path)
    df = df.head(3000)  # 取前 3000 筆

    problems = []
    for _, row in df.iterrows():
        problem = {
            "frontendQuestionId": str(row.get("question_id", "")),
            "title": row.get("title", ""),
            "titleSlug": row.get("title_slug", ""),
            "difficulty": row.get("difficulty", ""),
            "content": row.get("description", ""),
            "topicTags": [{"name": tag.strip()} for tag in str(row.get("tags", "")).split(",") if tag.strip()],
            "acRate": row.get("acceptance_rate", 0),
            "hints": [],
        }
        problems.append(problem)

    print(f"[SUCCESS] 從 CSV 載入 {len(problems)} 筆資料")
    return problems


if __name__ == "__main__":
    # 使用 API 爬取（方法 B）
    problems = collect_problems(target_count=3000, output_path="data/raw/leetcode_problems.json")

    # 或使用 Kaggle CSV（方法 A，較快）
    # problems = load_from_kaggle_csv("data/raw/LeetCode_Questions_With_Tags_and_Stats.csv")
