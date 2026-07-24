"""
丝线Agent MVP - 主程序
Gradio暗色军绿风界面
"""

import os
import json
import logging
from logging.handlers import RotatingFileHandler
import gradio as gr
from datetime import datetime

from api_manager import ApiConfigManager
from launch_utils import ensure_localhost_proxy_bypass
from core import (
    load_config, load_index, save_index, init_silk_directories,
    chat_with_tools, take_note_one, classify_xy, silk_retrieve, estimate_tokens,
    list_memory_entries, get_memory_entry, update_memory_entry, delete_memory_entry,
    SessionLogger, Y_AXIS, X_AXIS, __version__,
)

# ============================================================
# 版本号
# ============================================================

__version__ = "1.0-paper"

# ============================================================
# 日志：轮转写入，避免无限增长和敏感信息外泄
# ============================================================

os.makedirs("logs", exist_ok=True)
_logger = logging.getLogger("silk_agent")
_logger.setLevel(logging.INFO)
_log_handler = RotatingFileHandler(
    "logs/error.log", maxBytes=512 * 1024, backupCount=2, encoding="utf-8"
)
_log_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
_logger.addHandler(_log_handler)


def log_exception(exc: Exception, context: str = ""):
    """记录异常到轮转日志，不写完整API配置等敏感信息"""
    import traceback as _tb
    msg = f"[{context}] {type(exc).__name__}: {exc}\n{_tb.format_exc()}"
    _logger.error(msg)


# ============================================================
# 全局状态（单用户模式：全局变量在多线程/多请求下存在竞态，
# 本项目定位为单用户本地MVP，如需多用户需重构为实例化状态）
# ============================================================

CONFIG = load_config()
API_MGR = ApiConfigManager()
INDEX = load_index(CONFIG.get("paths", {}).get("index_file", "silk_threads/_index.json"))
SESSION_LOGGER = SessionLogger(CONFIG.get("paths", {}).get("sessions", "sessions/"))

# 启动时初始化目录
init_silk_directories(CONFIG.get("paths", {}).get("silk_root", "silk_threads/"))


def get_current_api_config(selected_name: str):
    """根据下拉菜单选择的名称获取API配置"""
    configs = API_MGR.get_all()
    for cfg in configs:
        if cfg.get("name") == selected_name:
            return cfg
    return None


# ============================================================
# 军绿暗色主题
# ============================================================

OLIVE_THEME = gr.themes.Soft(
    primary_hue=gr.themes.colors.Color(
        name="olive",
        c50="#f0f4e8", c100="#dce6c4", c200="#b8cc88", c300="#94b25c",
        c400="#7a9a3e", c500="#5a7a3a", c600="#4a6a2e", c700="#3a5a22",
        c800="#2a4a18", c900="#1a3a0e", c950="#0e2a06",
    ),
    neutral_hue=gr.themes.colors.Color(
        name="warm_gray",
        c50="#f5f5f0", c100="#e0e0d8", c200="#c0c0b4", c300="#a0a090",
        c400="#808070", c500="#606050", c600="#505040", c700="#404030",
        c800="#303020", c900="#202010", c950="#101008",
    ),
    secondary_hue="green",
)

CUSTOM_CSS = """
:root {
    --bg-primary: #1a1f16;
    --bg-secondary: #222a1c;
    --bg-card: #2a3020;
    --bg-input: #1e2418;
    --accent: #5a7a3a;
    --accent-hover: #6a8a4a;
    --text-primary: #d4d4c8;
    --text-secondary: #a0a090;
    --border: #3a4a2a;
}
.gradio-container {
    background-color: var(--bg-primary) !important;
    color: var(--text-primary) !important;
}
.contain {
    background-color: var(--bg-primary) !important;
}
.chatbot {
    background-color: var(--bg-secondary) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
}
.chatbot .message {
    background-color: var(--bg-card) !important;
    color: var(--text-primary) !important;
    border-radius: 6px !important;
}
.chatbot .message.user {
    background-color: #2a3520 !important;
}
.chatbot .message.bot {
    background-color: #1e2a18 !important;
}
input, textarea, select {
    background-color: var(--bg-input) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border) !important;
    border-radius: 4px !important;
}
button.primary {
    background-color: var(--accent) !important;
    color: white !important;
    border: none !important;
    border-radius: 4px !important;
}
button.primary:hover {
    background-color: var(--accent-hover) !important;
}
.accordion {
    border: 1px solid var(--border) !important;
    border-radius: 6px !important;
    background-color: var(--bg-secondary) !important;
}
.status-bar {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 4px !important;
    padding: 8px 12px !important;
    font-family: monospace !important;
    font-size: 12px !important;
    color: var(--text-secondary) !important;
}
.api-list-item {
    padding: 6px 10px !important;
    border: 1px solid var(--border) !important;
    border-radius: 4px !important;
    margin: 2px 0 !important;
    background-color: var(--bg-input) !important;
    color: var(--text-primary) !important;
}
"""


# ============================================================
# 对话逻辑
# ============================================================

def _history_to_messages(chat_history):
    """将Gradio ChatMessage列表转为API消息列表，确保content为纯文本"""
    from core import _extract_text
    messages = []
    for msg in chat_history:
        if isinstance(msg, dict):
            role = msg.get("role", "user")
            content = _extract_text(msg.get("content", ""))
        elif hasattr(msg, "role") and hasattr(msg, "content"):
            role = msg.role
            content = _extract_text(msg.content)
        else:
            continue
        api_role = "user" if role == "user" else "assistant"
        messages.append({"role": api_role, "content": content})
    return messages


def _append_to_history(chat_history, role, content):
    """向chat_history追加一条消息，兼容dict格式"""
    chat_history.append({"role": role, "content": content})
    return chat_history


def respond(user_message, chat_history, selected_api, auto_note, last_noted_index):
    """处理用户消息，返回回复和更新后的历史"""
    global INDEX
    if not user_message.strip():
        return "", chat_history, "", last_noted_index

    try:
        if not selected_api:
            _append_to_history(chat_history, "user", user_message)
            _append_to_history(chat_history, "assistant", "请先配置并选择一个API")
            return "", chat_history, "未选择API", last_noted_index

        api_config = get_current_api_config(selected_api)
        if not api_config:
            _append_to_history(chat_history, "user", user_message)
            _append_to_history(chat_history, "assistant", f"未找到API配置: {selected_api}")
            return "", chat_history, "API配置未找到", last_noted_index

        # 构建消息列表（从chat_history转换）
        messages = _history_to_messages(chat_history)

        # 调用核心对话流程
        result = chat_with_tools(
            user_message, messages, api_config, CONFIG, INDEX, SESSION_LOGGER
        )

        _append_to_history(chat_history, "user", user_message)

        if result["error"]:
            _append_to_history(chat_history, "assistant", f"[错误] {result['error']}")
            status = f"错误: {result['error']}"
        else:
            _append_to_history(chat_history, "assistant", result["reply"])
            # 构建状态信息
            classify_info = ""
            if result["classify"]:
                c = result["classify"]
                xy_str = ", ".join(f"{x}/{y}" for x, y in
                                   zip(c.get("x_tags", []), c.get("y_tags", [])))
                classify_info = f"坐标: {xy_str} | 话题: {c.get('topic', '')} | 关键词: {', '.join(c.get('keywords', []))}"
            else:
                classify_info = (
                    "坐标标定失败，对话继续但未执行记忆检索"
                    f"（{result.get('classify_error') or '未知原因'}）"
                )

            silk_info = ""
            matches = result.get("silk_matches", [])
            if matches:
                ids = "、".join(item.get("id", "") for item in matches)
                silk_info = f" | 丝线命中: 是 | 注入记忆ID: {ids}"
            else:
                silk_info = " | 丝线命中: 否"

            token_info = (
                f" | 工具调用:{len(result.get('tool_calls_log', []))}"
                f" | 输入≈{result.get('input_tokens', 0)}"
                f" 输出≈{result.get('output_tokens', 0)} token"
            )

            status = f"{classify_info}{silk_info}{token_info}"

        # 论文版：每轮问答独立记一条，使用同一个主API。
        note_status = ""
        if auto_note and result.get("reply"):
            note_result = take_note_one(
                user_message, result["reply"], api_config, CONFIG
            )
            INDEX = load_index(
                CONFIG.get("paths", {}).get("index_file", "silk_threads/_index.json")
            )
            if note_result["success"]:
                last_noted_index = len(chat_history)
                entry = note_result["entry"]
                xy = " | ".join("/".join(pair) for pair in entry["xy"])
                note_status = (
                    f" | [已写入长期记忆 {entry['id']}；XY {xy}]"
                )
            else:
                note_status = f" | [记笔记失败: {note_result['message']}]"

        return "", chat_history, status + note_status, last_noted_index

    except Exception as e:
        err_msg = f"{type(e).__name__}: {e}"
        log_exception(e, "respond")
        _append_to_history(chat_history, "user", user_message)
        _append_to_history(chat_history, "assistant", f"[异常] {err_msg}")
        return "", chat_history, f"异常: {err_msg}", last_noted_index


def do_take_note(chat_history, selected_api, last_noted_index):
    """记笔记（手动触发）"""
    try:
        if not chat_history:
            return "没有对话内容可记录", last_noted_index

        if not selected_api:
            return "请先选择一个API", last_noted_index

        api_config = get_current_api_config(selected_api)
        if not api_config:
            return "API配置未找到", last_noted_index

        messages = _history_to_messages(chat_history)
        pending = messages[last_noted_index:]
        success, failed = 0, 0
        for offset in range(0, len(pending) - 1, 2):
            user = pending[offset]
            assistant = pending[offset + 1]
            if user.get("role") != "user" or assistant.get("role") != "assistant":
                continue
            result = take_note_one(
                user["content"], assistant["content"], api_config, CONFIG
            )
            if result["success"]:
                success += 1
                last_noted_index += 2
            else:
                failed += 1
                break

        # 刷新索引
        global INDEX
        INDEX = load_index(CONFIG.get("paths", {}).get("index_file", "silk_threads/_index.json"))

        return f"补记完成：成功 {success}，失败 {failed}", last_noted_index
    except Exception as e:
        err_msg = f"{type(e).__name__}: {e}"
        log_exception(e, "do_take_note")
        return f"[异常] {err_msg}", last_noted_index


def do_search_memory(query, selected_api):
    """搜记忆"""
    if not query.strip():
        return "请输入搜索内容"

    if not selected_api:
        return "请先选择一个API"

    api_config = get_current_api_config(selected_api)
    if not api_config:
        return "API配置未找到"

    classify_result = classify_xy(query, api_config, CONFIG)
    if not classify_result:
        return "坐标标定失败"

    xy_str = ", ".join(f"{x}/{y}" for x, y in
                       zip(classify_result.get("x_tags", []), classify_result.get("y_tags", [])))
    info = f"坐标: {xy_str}\n话题: {classify_result.get('topic', '')}\n关键词: {', '.join(classify_result.get('keywords', []))}\n\n"

    silk_text = silk_retrieve(classify_result, INDEX, CONFIG)
    if silk_text:
        return info + silk_text
    else:
        return info + "未检索到相关记忆"


def do_new_session(chat_history, last_noted_index):
    """有未记录问答时拒绝直接清空，避免记忆丢失。"""
    if len(chat_history or []) > int(last_noted_index or 0):
        return (
            chat_history, "仍有未记录问答，请先点击“记笔记”或关闭自动记忆后处理",
            last_noted_index,
        )
    global SESSION_LOGGER
    SESSION_LOGGER.new_session()
    return [], "新会话已开始", 0


def memory_choices(y_tag):
    """显式按钮读取后端索引；不使用前端联动缓存。"""
    index_path = CONFIG.get("paths", {}).get("index_file", "silk_threads/_index.json")
    entries = list_memory_entries(index_path, y_tag or "")
    choices = [
        (f"{item.get('topic', '')} · {item.get('id', '')[:8]}", item.get("id", ""))
        for item in entries
    ]
    return gr.update(choices=choices, value=None), f"读取到 {len(entries)} 条"


def memory_load(entry_id):
    index_path = CONFIG.get("paths", {}).get("index_file", "silk_threads/_index.json")
    entry = get_memory_entry(index_path, entry_id or "")
    if not entry:
        return "", "", "", "", "", "未找到记忆"
    return (
        entry.get("id", ""), entry.get("topic", ""), entry.get("summary", ""),
        ", ".join(entry.get("keywords", [])),
        json.dumps(entry.get("xy", []), ensure_ascii=False), "已加载",
    )


def memory_save(entry_id, topic, summary, keywords, xy_json):
    try:
        xy = json.loads(xy_json)
    except json.JSONDecodeError:
        return "XY必须是JSON数组"
    result = update_memory_entry(
        CONFIG.get("paths", {}).get("index_file", "silk_threads/_index.json"),
        CONFIG.get("paths", {}).get("silk_root", "silk_threads/"),
        entry_id or "", topic, summary, xy,
        [item.strip() for item in keywords.split(",")],
    )
    return result["message"]


def memory_delete(entry_id, confirmed):
    if not confirmed:
        return "请先勾选确认删除"
    result = delete_memory_entry(
        CONFIG.get("paths", {}).get("index_file", "silk_threads/_index.json"),
        CONFIG.get("paths", {}).get("silk_root", "silk_threads/"),
        entry_id or "",
    )
    return result["message"]


# ============================================================
# API配置面板逻辑
# ============================================================

def refresh_api_dropdown():
    """刷新API下拉菜单选项"""
    names = API_MGR.get_names()
    return gr.Dropdown(choices=names, value=names[0] if names else None)


def api_add(name, base_url, api_key, model):
    """添加API配置"""
    if not all([name.strip(), base_url.strip(), api_key.strip(), model.strip()]):
        return "所有字段均为必填", refresh_api_dropdown()
    config = {"name": name.strip(), "base_url": base_url.strip(),
              "api_key": api_key.strip(), "model": model.strip()}
    valid, msg = ApiConfigManager.validate(config)
    if not valid:
        return msg, refresh_api_dropdown()
    API_MGR.add(config)
    return f"已添加: {name}", refresh_api_dropdown()


def api_delete(selected_name):
    """删除选中的API配置"""
    if not selected_name:
        return "请先选择要删除的API", refresh_api_dropdown()
    configs = API_MGR.get_all()
    for i, cfg in enumerate(configs):
        if cfg.get("name") == selected_name:
            API_MGR.delete(i)
            return f"已删除: {selected_name}", refresh_api_dropdown()
    return "未找到该API配置", refresh_api_dropdown()


def api_test(selected_name):
    """测试选中的API连接"""
    if not selected_name:
        return "请先选择要测试的API"
    api_config = get_current_api_config(selected_name)
    if not api_config:
        return "未找到该API配置"
    success, message = ApiConfigManager.test_connection(api_config)
    if success:
        return f"连接成功: {message}"
    else:
        return f"连接失败: {message}"


def api_load_selected(selected_name):
    """加载选中API的配置到编辑表单"""
    if not selected_name:
        return "", "", "", ""
    api_config = get_current_api_config(selected_name)
    if not api_config:
        return "", "", "", ""
    return api_config.get("name", ""), api_config.get("base_url", ""), \
           api_config.get("api_key", ""), api_config.get("model", "")


def api_update(selected_name, name, base_url, api_key, model):
    """更新选中的API配置"""
    if not selected_name:
        return "请先选择要更新的API", refresh_api_dropdown()
    configs = API_MGR.get_all()
    for i, cfg in enumerate(configs):
        if cfg.get("name") == selected_name:
            new_config = {"name": name.strip(), "base_url": base_url.strip(),
                          "api_key": api_key.strip(), "model": model.strip()}
            valid, msg = ApiConfigManager.validate(new_config)
            if not valid:
                return msg, refresh_api_dropdown()
            API_MGR.update(i, new_config)
            return f"已更新: {name}", refresh_api_dropdown()
    return "未找到该API配置", refresh_api_dropdown()


def api_list_text():
    """生成API列表文本"""
    configs = API_MGR.get_all()
    if not configs:
        return "暂无API配置"
    lines = []
    for i, cfg in enumerate(configs):
        lines.append(f"{i+1}. {cfg['name']}  ({cfg['model']} @ {cfg['base_url']})")
    return "\n".join(lines)


# ============================================================
# 构建界面
# ============================================================

def build_ui():
    api_names = API_MGR.get_names()
    default_api = api_names[0] if api_names else None

    with gr.Blocks(title="丝线Agent") as app:
        gr.Markdown("# 丝线Agent", elem_id="title")

        # 隐藏状态
        last_noted_index = gr.State(value=0)

        # ---- 顶部：API选择 + 操作按钮 ----
        with gr.Row():
            api_dropdown = gr.Dropdown(
                choices=api_names, value=default_api,
                label="当前模型", scale=3, interactive=True,
            )
            auto_note_check = gr.Checkbox(
                value=True, label="自动记笔记", scale=1,
            )
            btn_new_session = gr.Button("新会话", scale=1)
            btn_take_note = gr.Button("记笔记", scale=1)
            btn_search = gr.Button("搜记忆", scale=1)

        # ---- 状态栏 ----
        status_box = gr.Textbox(
            value="就绪", label="状态", interactive=False,
            elem_classes=["status-bar"], lines=1,
        )

        # ---- 主区域 ----
        with gr.Row():
            # 左侧：聊天区
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(
                    label="对话", height=500,
                )
                with gr.Row():
                    user_input = gr.Textbox(
                        placeholder="输入消息，按回车发送...",
                        scale=5, show_label=False, lines=2,
                    )
                    btn_send = gr.Button("发送", scale=1, variant="primary")

                # 搜记忆输入区
                with gr.Row(visible=False) as search_row:
                    search_input = gr.Textbox(
                        placeholder="输入搜索内容...",
                        scale=5, show_label=False,
                    )
                    btn_do_search = gr.Button("搜索", scale=1, variant="primary")
                    btn_cancel_search = gr.Button("取消", scale=1)
                search_result = gr.Textbox(
                    label="搜索结果", visible=False, lines=8,
                )

            # 右侧：面板区
            with gr.Column(scale=2):
                # API配置面板
                with gr.Accordion("API配置", open=False):
                    api_list_display = gr.Textbox(
                        value=api_list_text(), label="已配置API",
                        interactive=False, lines=6,
                    )
                    with gr.Row():
                        btn_api_load = gr.Button("加载选中", scale=1)
                        btn_api_test = gr.Button("测试连接", scale=1)
                        btn_api_delete = gr.Button("删除", scale=1)

                    gr.Markdown("---")
                    api_name_input = gr.Textbox(label="名称", placeholder="如：DeepSeek-V4")
                    api_url_input = gr.Textbox(label="Base URL", placeholder="https://api.xxx.com/v1")
                    api_key_input = gr.Textbox(label="API Key", placeholder="sk-...", type="password")
                    api_model_input = gr.Textbox(label="模型名", placeholder="如：deepseek-chat")

                    with gr.Row():
                        btn_api_add = gr.Button("添加", variant="primary")
                        btn_api_update = gr.Button("更新选中")

                    api_status = gr.Textbox(label="操作结果", interactive=False)

                # 丝线信息面板
                with gr.Accordion("丝线信息", open=False):
                    index_count = gr.Textbox(
                        value=f"索引条目: {len(INDEX.get('entries', []))}",
                        label="记忆统计", interactive=False,
                    )
                    btn_refresh_index = gr.Button("刷新索引")
                    # Y轴目录浏览
                    y_info = "Y轴目录:\n"
                    silk_root = CONFIG.get("paths", {}).get("silk_root", "silk_threads/")
                    for i in range(1, 19):
                        y_dir = os.path.join(silk_root, f"Y{i:02d}")
                        file_count = 0
                        if os.path.exists(y_dir):
                            file_count = len([f for f in os.listdir(y_dir) if f.endswith(".md")])
                        if file_count > 0:
                            y_info += f"  Y{i:02d} ({Y_AXIS.get(f'Y{i:02d}', '')}): {file_count}条\n"
                    y_display = gr.Textbox(value=y_info, label="目录概览", interactive=False, lines=10)

                with gr.Accordion("记忆管理", open=False):
                    memory_y = gr.Dropdown(
                        [f"Y{i:02d}" for i in range(1, 19)],
                        label="选择Y层", value="Y12",
                    )
                    memory_read = gr.Button("读取该层")
                    memory_selector = gr.Dropdown(
                        choices=[], label="该层记忆（选择后点击加载）"
                    )
                    memory_load_button = gr.Button("加载")
                    memory_id = gr.Textbox(label="记忆ID", interactive=False)
                    memory_topic = gr.Textbox(label="话题")
                    memory_summary = gr.Textbox(label="摘要", lines=4)
                    memory_keywords = gr.Textbox(label="关键词（逗号分隔）")
                    memory_xy = gr.Textbox(
                        label='XY JSON，例如 [["X04","Y12"]]'
                    )
                    memory_manage_status = gr.Textbox(
                        label="管理状态", interactive=False
                    )
                    with gr.Row():
                        memory_save_button = gr.Button("保存修改")
                        memory_confirm = gr.Checkbox(False, label="确认删除")
                        memory_delete_button = gr.Button("删除")

                # 配置信息
                with gr.Accordion("当前配置", open=False):
                    config_display = gr.Textbox(
                        value=json.dumps(CONFIG, ensure_ascii=False, indent=2),
                        label="config.yaml", interactive=False, lines=12,
                    )

        # ---- 事件绑定 ----

        # 发送消息
        btn_send.click(
            fn=respond,
            inputs=[user_input, chatbot, api_dropdown, auto_note_check, last_noted_index],
            outputs=[user_input, chatbot, status_box, last_noted_index],
        )
        user_input.submit(
            fn=respond,
            inputs=[user_input, chatbot, api_dropdown, auto_note_check, last_noted_index],
            outputs=[user_input, chatbot, status_box, last_noted_index],
        )

        # 新会话
        btn_new_session.click(
            fn=do_new_session,
            inputs=[chatbot, last_noted_index],
            outputs=[chatbot, status_box, last_noted_index],
        )

        # 记笔记
        btn_take_note.click(
            fn=do_take_note,
            inputs=[chatbot, api_dropdown, last_noted_index],
            outputs=[status_box, last_noted_index],
        )

        # 搜记忆 - 显示/隐藏搜索区
        def show_search():
            return gr.Row(visible=True), gr.Textbox(visible=True)

        def hide_search():
            return gr.Row(visible=False), gr.Textbox(visible=False)

        btn_search.click(fn=show_search, outputs=[search_row, search_result])
        btn_cancel_search.click(fn=hide_search, outputs=[search_row, search_result])

        btn_do_search.click(
            fn=do_search_memory,
            inputs=[search_input, api_dropdown],
            outputs=[search_result],
        )

        # API配置操作
        btn_api_add.click(
            fn=api_add,
            inputs=[api_name_input, api_url_input, api_key_input, api_model_input],
            outputs=[api_status, api_dropdown],
        ).then(fn=api_list_text, outputs=[api_list_display])

        btn_api_update.click(
            fn=api_update,
            inputs=[api_dropdown, api_name_input, api_url_input, api_key_input, api_model_input],
            outputs=[api_status, api_dropdown],
        ).then(fn=api_list_text, outputs=[api_list_display])

        btn_api_delete.click(
            fn=api_delete,
            inputs=[api_dropdown],
            outputs=[api_status, api_dropdown],
        ).then(fn=api_list_text, outputs=[api_list_display])

        btn_api_test.click(
            fn=api_test,
            inputs=[api_dropdown],
            outputs=[api_status],
        )

        btn_api_load.click(
            fn=api_load_selected,
            inputs=[api_dropdown],
            outputs=[api_name_input, api_url_input, api_key_input, api_model_input],
        )

        # 刷新索引
        def refresh_index():
            global INDEX
            INDEX = load_index(CONFIG.get("paths", {}).get("index_file", "silk_threads/_index.json"))
            count = len(INDEX.get("entries", []))
            # 同时刷新目录概览
            y_info = "Y轴目录:\n"
            silk_root = CONFIG.get("paths", {}).get("silk_root", "silk_threads/")
            for i in range(1, 19):
                y_dir = os.path.join(silk_root, f"Y{i:02d}")
                file_count = 0
                if os.path.exists(y_dir):
                    file_count = len([f for f in os.listdir(y_dir) if f.endswith(".md")])
                if file_count > 0:
                    y_info += f"  Y{i:02d} ({Y_AXIS.get(f'Y{i:02d}', '')}): {file_count}条\n"
            return f"索引条目: {count}", y_info

        btn_refresh_index.click(fn=refresh_index, outputs=[index_count, y_display])

        memory_read.click(
            memory_choices, memory_y,
            [memory_selector, memory_manage_status],
        )
        memory_load_button.click(
            memory_load, memory_selector,
            [memory_id, memory_topic, memory_summary, memory_keywords,
             memory_xy, memory_manage_status],
        )
        memory_save_button.click(
            memory_save,
            [memory_id, memory_topic, memory_summary,
             memory_keywords, memory_xy],
            memory_manage_status,
        )
        memory_delete_button.click(
            memory_delete, [memory_id, memory_confirm],
            memory_manage_status,
        )

    return app


# ============================================================
# 启动
# ============================================================

if __name__ == "__main__":
    ensure_localhost_proxy_bypass()
    app = build_ui()
    app.launch(
        server_name=CONFIG.get("server", {}).get("host", "127.0.0.1"),
        server_port=CONFIG.get("server", {}).get("port", 7860),
        share=False,
        inbrowser=True,
        theme=OLIVE_THEME,
        css=CUSTOM_CSS,
    )
