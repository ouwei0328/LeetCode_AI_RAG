"""
=============================================================
Step 4: Gradio Web 介面（Transformers 串流版）
=============================================================
執行：python 4_gradio_ui.py
開啟：http://localhost:7860（若被占用則自動改用其他可用埠）
=============================================================
"""
import os
import gradio as gr
from rag_assistant import LeetCodeRAGAssistant, OLLAMA_MODEL, list_ollama_models
# 初始化助教
assistant = LeetCodeRAGAssistant()
# ─── 串流問答（Gradio 6 message 格式）────────────────────────────
def chat_stream(message: str, history: list[dict]):
    """
    Gradio streaming chatbot 回調
    """
    if not message.strip():
        yield history, ""
        return
    retrieved_ref = []
    accumulated = ""
    for text, retrieved in assistant.ask_stream(message):
        accumulated = text
        retrieved_ref = retrieved
        yield history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": accumulated},
        ], ""
    if retrieved_ref:
        refs = "\n\n---\n**參考題目：**\n"
        for p in retrieved_ref[:3]:
            meta = p["metadata"]
            refs += (
                f"- [#{meta['question_id']} {meta['title']}]({meta['url']}) "
                f"· {meta['difficulty']} · `{meta['tags'][:50]}`\n"
            )
        accumulated += refs
    yield history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": accumulated},
    ], ""
def reset_chat():
    assistant.reset_conversation()
    return []
def search_by_tag(tag: str, difficulty: str):
    diff = difficulty if difficulty != "All" else None
    problems = assistant.get_problems_by_tag(tag, diff)
    if not problems:
        return "找不到相關題目，請嘗試其他標籤"
    lines = [f"## 找到 {len(problems)} 道題目\n"]
    for p in problems[:10]:
        badge = {"Easy": "🟢", "Medium": "🟡", "Hard": "🔴"}.get(
            p.get("difficulty", ""),
            "⚪"
        )
        lines.append(
            f"{badge} **#{p['question_id']} [{p['title']}]({p['url']})** "
            f"· {p.get('difficulty', 'N/A')} · _{p.get('tags', '')[:80]}_"
        )
    return "\n".join(lines)
# ─── Gradio UI ───────────────────────────────────────────────
available_models = list_ollama_models()
model_info = f"**模型：** `{OLLAMA_MODEL}`"
with gr.Blocks(title="LeetCode AI 助教") as demo:
    gr.Markdown(f"""
# LeetCode AI 助教
> **RAG 架構** · 本地 LLM · LeetCode 題庫向量資料庫
{model_info}
""")
    with gr.Tabs():
        with gr.Tab("AI 對話"):
            chatbot = gr.Chatbot(
                label="LeetCode 助教",
                height=520,
                buttons=["copy"],
                render_markdown=True,
                layout="bubble",
                
            )
            with gr.Row():
                msg_input = gr.Textbox(
                    placeholder="輸入問題，例如：Two Sum 的 hash map 怎麼解？或直接貼學生程式碼",
                    label="",
                    scale=5,
                    lines=2,
                )
                with gr.Column(scale=1):
                    submit_btn = gr.Button("送出", variant="primary")
                    clear_btn = gr.Button("清除", variant="secondary")
            gr.Examples(
                examples=[
                    ["請解釋 Two Sum 的 hash map 解法，時間複雜度是多少？"],
                    ["Binary Tree Level Order Traversal 怎麼用 BFS 解？"],
                    ["動態規劃解 Coin Change，能給我提示嗎？不要直接給答案"],
                    ["請幫我批改這段程式碼：\ndef twoSum(nums, target):\n    seen = {}\n    for i, num in enumerate(nums):\n        need = target - num\n        if need in seen:\n            return [seen[need], i]\n        seen[num] = i"],
                ],
                inputs=msg_input,
                label="範例問題",
            )
            submit_btn.click(
                chat_stream,
                inputs=[msg_input, chatbot],
                outputs=[chatbot, msg_input],
            )
            msg_input.submit(
                chat_stream,
                inputs=[msg_input, chatbot],
                outputs=[chatbot, msg_input],
            )
            clear_btn.click(reset_chat, outputs=[chatbot])
        with gr.Tab("題目搜尋"):
            gr.Markdown("### 依標籤搜尋 LeetCode 題目")
            with gr.Row():
                tag_input = gr.Textbox(
                    label="演算法標籤",
                    placeholder="dynamic programming / binary search / graph ...",
                    scale=3,
                )
                diff_dropdown = gr.Dropdown(
                    choices=["All", "Easy", "Medium", "Hard"],
                    value="All",
                    label="難度",
                    scale=1,
                )
                search_btn = gr.Button("搜尋", variant="primary", scale=1)
            search_results = gr.Markdown()
            gr.Examples(
                examples=[
                    ["dynamic programming", "Medium"],
                    ["binary search", "Easy"],
                    ["graph", "Hard"],
                    ["sliding window", "All"],
                    ["backtracking", "Hard"],
                ],
                inputs=[tag_input, diff_dropdown],
                label="常用標籤",
            )
            search_btn.click(
                search_by_tag,
                inputs=[tag_input, diff_dropdown],
                outputs=search_results,
            )
        with gr.Tab("系統資訊"):
            models_str = "\n".join([f"- `{m}`" for m in available_models]) or "（尚未下載任何模型）"
            gr.Markdown(f"""
## 系統架構
```text
使用者問題
    ↓
[Query Embedding]  ← sentence-transformers/all-MiniLM-L6-v2
    ↓
[ChromaDB 向量搜尋]
    ↓
[Top-K 相關題目]
    ↓
[RAG Prompt 組裝]
    ↓
[本地 LLM]  ← {OLLAMA_MODEL}
    ↓
AI 助教串流回應
已載入模型
{models_str}
""")
if __name__ == "__main__":
    launch_kwargs = {
        "server_name": "0.0.0.0",
        "share": True,
        "show_error": True,
        "theme": gr.themes.Soft(),
    }
    env_port = os.getenv("GRADIO_SERVER_PORT")
    if env_port:
        launch_kwargs["server_port"] = int(env_port)

    demo.launch(
        **launch_kwargs,
    )
