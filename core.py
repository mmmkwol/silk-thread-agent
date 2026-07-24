"""
丝线Agent核心逻辑
- 模型调用（含重试和超时、429指数退避）
- Token估算
- XY坐标分类（信息提取 + 坐标标定）
- 丝线记忆检索（坐标路 + 关键词路）
- 记笔记（摘要 + XY标定 + 写入daily_logs + 复制到silk_threads + 更新索引）
- 会话日志（原始对话存储）
- 滑动窗口
"""

import json
import os
import re
import time
import urllib.request
import urllib.error
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import yaml
from persistence import atomic_write_json, atomic_write_text, file_lock

# ============================================================
# 版本号
# ============================================================

__version__ = "1.0-paper"


# ============================================================
# 配置加载
# ============================================================

def load_config(config_path="config.yaml"):
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config["_config_file"] = os.path.abspath(config_path)
    return config


def load_text(filepath):
    if not os.path.exists(filepath):
        return ""
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read().strip()


# ============================================================
# Token估算
# ============================================================

def _extract_text(content) -> str:
    """从content中提取纯文本，兼容Gradio 6.x的dict格式"""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        # Gradio 6.x 多模态格式: {"path": ..., "meta": ...} 或 {"text": ...}
        return content.get("text", content.get("path", ""))
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(item.get("text", item.get("path", "")))
        return " ".join(parts)
    return str(content) if content is not None else ""


def estimate_tokens(text) -> int:
    """粗估token数：中文字符*1.5 + 其他字符/4，取整"""
    text = _extract_text(text)
    if not text:
        return 0
    chinese_chars = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
    other_chars = len(text) - chinese_chars
    return int(chinese_chars * 1.5 + other_chars / 4)


# ============================================================
# 模型调用（含重试和超时）
# ============================================================

def call_model(api_config: dict, messages: list, temperature: float = 0.7,
               max_tokens: int = 2048, timeout: int = 60,
               max_retries: int = 2, retry_delay: float = 2.0,
               tools: list = None):
    """
    调用OpenAI兼容API，支持重试和超时。
    - 429 Rate Limit：指数退避重试（2s, 4s, 8s...）
    - 其他错误：固定间隔重试
    返回模型回复文本，失败返回 None。
    """
    url = f"{api_config['base_url'].rstrip('/')}/chat/completions"
    payload_data = {
        "model": api_config["model"],
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        payload_data["tools"] = tools
    payload = json.dumps(payload_data).encode("utf-8")

    last_error = None
    for attempt in range(max_retries + 1):
        try:
            req = urllib.request.Request(url, data=payload, headers={
                "Authorization": f"Bearer {api_config['api_key']}",
                "Content-Type": "application/json",
            })
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                message = body["choices"][0]["message"]
                if not tools:
                    return message.get("content") or message.get("reasoning_content") or ""
                parsed_calls = []
                for item in message.get("tool_calls", []):
                    function = item.get("function", {})
                    parsed_calls.append({
                        "id": item.get("id", ""),
                        "name": function.get("name", ""),
                        "arguments": function.get("arguments", "{}"),
                    })
                return {
                    "content": message.get("content") or message.get("reasoning_content") or "",
                    "tool_calls": parsed_calls,
                }
        except urllib.error.HTTPError as e:
            last_error = e
            if e.code == 429 and attempt < max_retries:
                # 指数退避：2s, 4s, 8s...
                time.sleep(retry_delay * (2 ** attempt))
            elif attempt < max_retries:
                time.sleep(retry_delay)
            # 401/403 等认证错误不重试
            elif e.code in (401, 403):
                return None
        except Exception as e:
            last_error = e
            if attempt < max_retries:
                time.sleep(retry_delay)

    return None


# ============================================================
# XY坐标分类
# ============================================================

# Y轴定义
Y_AXIS = {
    "Y01": "基本粒子与量子场",
    "Y02": "原子与元素",
    "Y03": "分子与化合物",
    "Y04": "生物大分子与遗传系统",
    "Y05": "细胞",
    "Y06": "组织与器官",
    "Y07": "生物个体",
    "Y08": "意识与心理",
    "Y09": "种群与社会行为",
    "Y10": "生态系统与生物圈",
    "Y11": "人类组织",
    "Y12": "技术与人工制品",
    "Y13": "市场、经济与交换系统",
    "Y14": "制度、文化与意识形态",
    "Y15": "人类文明",
    "Y16": "行星与恒星系统",
    "Y17": "星系与宇宙大尺度结构",
    "Y18": "宇宙整体与形而上/终极关怀",
}

# X轴定义
X_AXIS = {
    "X01": "记忆（个人经历、会话记录）",
    "X02": "知识（外部来源、他人判断）",
    "X03": "感受（感官/情感即时反应）",
    "X04": "认识（我的判断、我的结论）",
    "X05": "资源（我拥有的、可利用的）",
    "X06": "思考（推理过程、尚未形成结论）",
}


def build_classify_prompt(user_message: str) -> str:
    """构建信息提取+坐标标定的prompt"""
    y_list = "\n".join(f"  {k}: {v}" for k, v in Y_AXIS.items())
    x_list = "\n".join(f"  {k}: {v}" for k, v in X_AXIS.items())

    json_example = (
        '{\n'
        '  "topic": "话题领域",\n'
        '  "x_tags": ["X02"],\n'
        '  "y_tags": ["Y07", "Y10"],\n'
        '  "keywords": ["关键词1", "关键词2", "关键词3"]\n'
        '}'
    )

    parts = [
        "请分析以下用户消息，提取核心信息并判断坐标。\n",
        f"用户消息：{user_message}\n",
        "Y轴（涌现层级）：",
        y_list,
        "\nX轴（意识维度）：",
        x_list,
        "\n\n请返回严格JSON格式（不要markdown代码块，不要多余文字）：",
        json_example,
        "\n\n注意：",
        "\n- x_tags和y_tags请根据消息内容仔细判断，不要照搬示例",
        "\n- y_tags至少标1个，跨领域时标2-3个",
        "\n- x_tags和y_tags可以各标多个",
        "\n- keywords提取3-5个最核心的词",
        "\n- 只返回JSON，不要其他内容",
    ]
    return "".join(parts)


def classify_xy(user_message: str, api_config: dict, config: dict,
                return_error: bool = False):
    """
    对用户消息进行信息提取和XY坐标标定。
    返回 {"topic": str, "x_tags": list, "y_tags": list, "keywords": list}
    失败返回 None。
    """
    prompt = build_classify_prompt(user_message)
    messages = [{"role": "user", "content": prompt}]

    timeout = config.get("api_call", {}).get("timeout", 60)
    max_retries = config.get("api_call", {}).get("max_retries", 2)
    retry_delay = config.get("api_call", {}).get("retry_delay", 2)

    # 第一次尝试
    result = call_model(api_config, messages, temperature=0, max_tokens=500,
                        timeout=timeout, max_retries=max_retries, retry_delay=retry_delay)

    if result is None:
        error = "分类API调用失败或返回为空"
        return (None, error) if return_error else None

    # 解析JSON
    parsed = _parse_classify_result(result)
    if parsed is None:
        # 重试一次
        first_preview = str(result)[:200].replace("\n", " ")
        result = call_model(api_config, messages, temperature=0, max_tokens=500,
                            timeout=timeout, max_retries=1, retry_delay=retry_delay)
        if result is None:
            error = f"分类JSON解析失败，重试调用为空；首次输出：{first_preview}"
            return (None, error) if return_error else None
        parsed = _parse_classify_result(result)
        if parsed is None:
            preview = str(result)[:200].replace("\n", " ")
            error = f"分类JSON解析失败；模型输出：{preview}"
            return (None, error) if return_error else None

    return (parsed, "") if return_error else parsed


def _parse_classify_result(text: str) -> dict:
    """解析模型返回的JSON，容错处理（支持嵌套对象和markdown代码块）"""
    text = text.strip()
    # 去掉可能的markdown代码块
    if text.startswith("```"):
        text = re.sub(r'^```\w*\n?', '', text)
        text = re.sub(r'\n?```$', '', text)
        text = text.strip()

    # 尝试直接解析
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # 尝试提取最外层花括号包围的JSON（支持嵌套）
        start = text.find('{')
        if start == -1:
            return None
        # 手动匹配括号深度，支持嵌套
        depth = 0
        end = -1
        for i, c in enumerate(text[start:], start):
            if c == '{':
                depth += 1
            elif c == '}':
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        if end == -1:
            return None
        try:
            data = json.loads(text[start:end])
        except json.JSONDecodeError:
            return None

    # 验证字段
    if not isinstance(data, dict):
        return None

    result = {
        "topic": data.get("topic", ""),
        "x_tags": [],
        "y_tags": [],
        "keywords": [],
    }

    # 验证x_tags
    for tag in data.get("x_tags", []):
        if isinstance(tag, str) and re.match(r'^X0[1-6]$', tag):
            result["x_tags"].append(tag)

    # 验证y_tags
    for tag in data.get("y_tags", []):
        if isinstance(tag, str) and re.match(r'^Y(0[1-9]|1[0-8])$', tag):
            result["y_tags"].append(tag)

    # 验证keywords
    for kw in data.get("keywords", []):
        if isinstance(kw, str) and kw.strip():
            result["keywords"].append(kw.strip())

    # 至少要有一个y_tag
    if not result["y_tags"]:
        return None

    return result


# ============================================================
# 丝线记忆检索
# ============================================================

def load_index(index_path: str) -> dict:
    """加载索引文件"""
    if not os.path.exists(index_path):
        return {"entries": []}
    with open(index_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_index(index: dict, index_path: str):
    """保存索引文件"""
    with file_lock(index_path):
        atomic_write_json(index_path, index)


def manhattan_distance(xy1_x: str, xy1_y: str, xy2_x: str, xy2_y: str) -> int:
    """计算两个XY坐标之间的曼哈顿距离，标签非法时返回大值（视为最远）"""
    try:
        x1 = int(xy1_x[1:])
        y1 = int(xy1_y[1:])
        x2 = int(xy2_x[1:])
        y2 = int(xy2_y[1:])
        # 范围校验：X01-X06, Y01-Y18
        if not (1 <= x1 <= 6 and 1 <= x2 <= 6 and 1 <= y1 <= 18 and 1 <= y2 <= 18):
            return 999
        return abs(x1 - x2) + abs(y1 - y2)
    except (ValueError, IndexError):
        return 999


def silk_retrieve(classify_result: dict, index: dict, config: dict,
                  return_matches: bool = False):
    """
    丝线记忆检索：坐标路 + 关键词路，融合排序。
    返回检索结果文本，未命中返回空字符串。
    """
    if not classify_result or not classify_result.get("y_tags"):
        return ("", []) if return_matches else ""

    threshold = config.get("retrieval", {}).get("manhattan_threshold", 3)
    coord_weight = config.get("retrieval", {}).get("coordinate_weight", 0.7)
    kw_weight = config.get("retrieval", {}).get("keyword_weight", 0.3)
    max_silk_tokens = config.get("context", {}).get("max_silk_tokens", 1500)

    current_x_tags = classify_result.get("x_tags", [])
    current_y_tags = classify_result.get("y_tags", [])
    current_keywords = set(kw.lower() for kw in classify_result.get("keywords", []))

    if not current_x_tags:
        current_x_tags = ["X04"]  # 默认

    # 对每条索引条目计算得分
    scored = []
    for entry in index.get("entries", []):
        coord_score = 0.0  # 0=最远, 1=最近
        kw_score = 0.0     # 0=无交集, 1=完全匹配

        # 坐标路：计算最小曼哈顿距离
        min_dist = float('inf')
        for ex, ey in entry.get("xy", []):
            for cx in current_x_tags:
                for cy in current_y_tags:
                    dist = manhattan_distance(cx, cy, ex, ey)
                    min_dist = min(min_dist, dist)

        if min_dist <= threshold:
            coord_score = 1.0 - (min_dist / (threshold + 1))
        else:
            coord_score = 0.0

        # 关键词路：计算交集比例
        entry_keywords = set(kw.lower() for kw in entry.get("keywords", []))
        if current_keywords and entry_keywords:
            intersection = current_keywords & entry_keywords
            kw_score = len(intersection) / max(len(current_keywords), len(entry_keywords))
        else:
            kw_score = 0.0

        # 融合得分：任一路命中即可，但两路都命中排更高
        if coord_score > 0 or kw_score > 0:
            final_score = coord_weight * coord_score + kw_weight * kw_score
            scored.append((final_score, entry))

    if not scored:
        return ("", []) if return_matches else ""

    # 按得分降序排序
    scored.sort(key=lambda x: x[0], reverse=True)

    # 拼接结果，控制token预算
    result_lines = []
    matches = []
    total_tokens = 0

    for score, entry in scored:
        xy_str = " | ".join(f"{x}/{y}" for x, y in entry.get("xy", []))
        summary = entry.get("summary", "")
        line = f"< {entry.get('created', '')} | {xy_str} | {entry.get('topic', '')}: {summary[:200]}"
        line_tokens = estimate_tokens(line)
        if total_tokens + line_tokens > max_silk_tokens:
            break
        result_lines.append(line)
        matches.append({
            "id": entry.get("id", ""),
            "topic": entry.get("topic", ""),
            "score": round(score, 6),
        })
        total_tokens += line_tokens

    if not result_lines:
        return ("", []) if return_matches else ""

    text = "[丝线记忆 - 相关历史]\n" + "\n".join(result_lines)
    return (text, matches) if return_matches else text


# ============================================================
# 滑动窗口
# ============================================================

def trim_history(messages: list, max_tokens: int) -> list:
    """从最新消息倒着保留，总token不超过max_tokens，确保content为纯文本"""
    kept = []
    total = 0

    for msg in reversed(messages):
        raw_content = msg.get("content", "")
        token_count = estimate_tokens(raw_content)
        if total + token_count > max_tokens:
            break
        # 确保content是纯字符串
        clean_msg = {"role": msg.get("role", "user"), "content": _extract_text(raw_content)}
        kept.insert(0, clean_msg)
        total += token_count

    return kept


# ============================================================
# 记笔记
# ============================================================

def build_note_prompt(user_msg: str, assistant_msg: str) -> str:
    """论文版：一轮问答生成一个结构化记忆对象。"""
    return f"""请把下面一轮对话整理成一条长期记忆。
只返回严格JSON对象，不要代码块或解释：
{{
  "topic": "简短话题",
  "x_tags": ["X04"],
  "y_tags": ["Y12"],
  "keywords": ["关键词1", "关键词2", "关键词3"],
  "summary": "用户认为……或Agent指出……"
}}

摘要必须准确区分信息来源，并以“用户认为、用户发现、用户提到、用户回忆、Agent认为、Agent指出、双方认为”之一开头。
X标签只能为X01-X06，Y标签只能为Y01-Y18；可多选。

用户：{user_msg}
Agent：{assistant_msg}"""


def _parse_note_result_detailed(text: str):
    parsed = _parse_classify_result(text)
    if not parsed:
        return None, "摘要JSON、字段或XY格式无效"
    try:
        raw = json.loads(re.sub(r'^```\w*\n?|\n?```$', '', text.strip()))
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return None, "摘要不是有效JSON对象"
        try:
            raw = json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            return None, "摘要JSON解析失败"
    summary = str(raw.get("summary", "")).strip()
    prefixes = ("用户认为", "用户发现", "用户提到", "用户回忆",
                "Agent认为", "Agent指出", "双方认为")
    if not summary or not summary.startswith(prefixes):
        preview = summary[:80].replace("\n", " ")
        return None, f"摘要来源前缀不符合论文格式：{preview}"
    parsed["summary"] = summary
    return parsed, ""


def take_note_one(user_msg: str, assistant_msg: str,
                  api_config: dict, config: dict) -> dict:
    if not user_msg.strip() or not assistant_msg.strip():
        return {"success": False, "message": "对话内容为空", "entry": None}
    timeout = config.get("api_call", {}).get("timeout", 60)
    result = call_model(
        api_config,
        [{"role": "user", "content": build_note_prompt(user_msg, assistant_msg)}],
        temperature=0.2, max_tokens=800, timeout=timeout,
        max_retries=config.get("api_call", {}).get("max_retries", 2),
        retry_delay=config.get("api_call", {}).get("retry_delay", 2),
    )
    if not result:
        return {"success": False, "message": "摘要模型调用失败", "entry": None}
    note, parse_error = _parse_note_result_detailed(result)
    if not note:
        return {"success": False, "message": parse_error, "entry": None}

    now = datetime.now()
    date_str, time_str = now.strftime("%Y-%m-%d"), now.strftime("%H:%M")
    entry_id = uuid4().hex
    x_tags = note["x_tags"] or ["X04"]
    xy_pairs = []
    for index, y_tag in enumerate(note["y_tags"]):
        xy_pairs.append([x_tags[min(index, len(x_tags) - 1)], y_tag])
    xy_text = " | ".join(f"{x}/{y}" for x, y in xy_pairs)
    keywords_text = ", ".join(note["keywords"])

    daily_dir = config.get("paths", {}).get("daily_logs", "daily_logs/")
    os.makedirs(daily_dir, exist_ok=True)
    daily_path = os.path.join(daily_dir, f"{date_str}.md")
    with file_lock(daily_path):
        with open(daily_path, "a", encoding="utf-8") as file:
            file.write(
                f"\n---\n[{date_str} {time_str}] ID: {entry_id} | XY: {xy_text}\n"
                f"{note['summary']}\n关键词: {keywords_text}\n---\n"
            )

    silk_root = config.get("paths", {}).get("silk_root", "silk_threads/")
    filename = f"{now.strftime('%Y%m%d_%H%M%S')}_{entry_id[:8]}.md"
    content = (
        f"# {note['topic']}\n\n> ID: {entry_id}\n> XY: {xy_text}\n"
        f"> 日期: {date_str}\n> 关键词: {keywords_text}\n\n"
        f"## 摘要\n\n{note['summary']}\n"
    )
    paths = []
    for y_tag in dict.fromkeys(note["y_tags"]):
        folder = os.path.join(silk_root, y_tag)
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, filename)
        atomic_write_text(path, content)
        paths.append(f"{y_tag}/{filename}")

    entry = {
        "id": entry_id, "topic": note["topic"], "xy": xy_pairs,
        "paths": paths, "summary": note["summary"],
        "keywords": note["keywords"],
        "source": f"daily_logs/{date_str}.md", "created": date_str,
    }
    index_path = config.get("paths", {}).get("index_file", "silk_threads/_index.json")
    with file_lock(index_path):
        index = load_index(index_path)
        index.setdefault("entries", []).append(entry)
        atomic_write_json(index_path, index)
    return {
        "success": True, "message": f"已记录 {entry_id} | XY: {xy_text}",
        "entry": entry,
    }


def list_memory_entries(index_path: str, y_tag: str = "") -> list:
    entries = load_index(index_path).get("entries", [])
    if y_tag:
        entries = [
            entry for entry in entries
            if any(pair[1] == y_tag for pair in entry.get("xy", [])
                   if isinstance(pair, list) and len(pair) == 2)
        ]
    return sorted(entries, key=lambda item: item.get("created", ""), reverse=True)


def get_memory_entry(index_path: str, entry_id: str):
    return next(
        (item for item in load_index(index_path).get("entries", [])
         if item.get("id") == entry_id), None
    )


def _memory_content(entry: dict) -> str:
    xy = " | ".join("/".join(pair) for pair in entry.get("xy", []))
    keywords = ", ".join(entry.get("keywords", []))
    return (
        f"# {entry.get('topic', '')}\n\n> ID: {entry.get('id', '')}\n"
        f"> XY: {xy}\n> 日期: {entry.get('created', '')}\n"
        f"> 关键词: {keywords}\n\n## 摘要\n\n{entry.get('summary', '')}\n"
    )


def update_memory_entry(index_path: str, silk_root: str, entry_id: str,
                        topic: str, summary: str, xy: list,
                        keywords: list) -> dict:
    valid = [
        pair for pair in xy
        if isinstance(pair, list) and len(pair) == 2
        and re.fullmatch(r"X0[1-6]", str(pair[0]))
        and re.fullmatch(r"Y(0[1-9]|1[0-8])", str(pair[1]))
    ]
    if not topic.strip() or not summary.strip() or not valid:
        return {"success": False, "message": "话题、摘要和有效XY不能为空"}
    with file_lock(index_path):
        index = load_index(index_path)
        entry = next((item for item in index.get("entries", [])
                      if item.get("id") == entry_id), None)
        if not entry:
            return {"success": False, "message": "记忆不存在"}
        old_paths = list(entry.get("paths", []))
        filename = os.path.basename(old_paths[0]) if old_paths else f"{entry_id}.md"
        entry.update({
            "topic": topic.strip(), "summary": summary.strip(), "xy": valid,
            "keywords": [item.strip() for item in keywords if item.strip()],
        })
        new_paths = []
        for y_tag in dict.fromkeys(pair[1] for pair in valid):
            relative = f"{y_tag}/{filename}"
            atomic_write_text(os.path.join(silk_root, relative), _memory_content(entry))
            new_paths.append(relative)
        for relative in old_paths:
            if relative not in new_paths:
                target = os.path.abspath(os.path.join(silk_root, relative))
                if _is_path_allowed(target, [silk_root]) and os.path.isfile(target):
                    os.remove(target)
        entry["paths"] = new_paths
        atomic_write_json(index_path, index)
    return {"success": True, "message": "记忆已更新"}


def delete_memory_entry(index_path: str, silk_root: str, entry_id: str) -> dict:
    with file_lock(index_path):
        index = load_index(index_path)
        entry = next((item for item in index.get("entries", [])
                      if item.get("id") == entry_id), None)
        if not entry:
            return {"success": False, "message": "记忆不存在"}
        for relative in entry.get("paths", []):
            target = os.path.abspath(os.path.join(silk_root, relative))
            if _is_path_allowed(target, [silk_root]) and os.path.isfile(target):
                os.remove(target)
        index["entries"] = [
            item for item in index.get("entries", [])
            if item.get("id") != entry_id
        ]
        atomic_write_json(index_path, index)
    return {"success": True, "message": "记忆已删除"}


# ============================================================
# 会话日志（原始对话存储）
# ============================================================

def get_next_session_num(sessions_dir: str, date_str: str) -> int:
    """获取当天下一个会话编号"""
    if not os.path.exists(sessions_dir):
        os.makedirs(sessions_dir, exist_ok=True)
        return 1

    existing = []
    for f in os.listdir(sessions_dir):
        if f.startswith(date_str) and f.endswith(".md"):
            match = re.search(r'_(\d+)\.md$', f)
            if match:
                existing.append(int(match.group(1)))

    return max(existing, default=0) + 1


class SessionLogger:
    """会话日志记录器，将原始对话追加写入日期编号文件"""

    def __init__(self, sessions_dir: str):
        self.sessions_dir = sessions_dir
        os.makedirs(sessions_dir, exist_ok=True)
        self.current_file = None
        self.current_date = None
        self._ensure_file()

    def _ensure_file(self):
        """确保当前会话文件存在"""
        date_str = datetime.now().strftime("%Y-%m-%d")
        if self.current_date != date_str:
            num = get_next_session_num(self.sessions_dir, date_str)
            filename = f"{date_str}_{num:03d}.md"
            self.current_file = os.path.join(self.sessions_dir, filename)
            self.current_date = date_str
            # 写入文件头
            with open(self.current_file, "w", encoding="utf-8") as f:
                f.write(f"# 会话记录 {date_str} #{num:03d}\n\n")

    def log_message(self, role: str, content: str):
        """记录一条消息"""
        self._ensure_file()
        time_str = datetime.now().strftime("%H:%M:%S")
        role_label = "用户" if role == "user" else "Agent"
        with open(self.current_file, "a", encoding="utf-8") as f:
            f.write(f"**[{time_str}] {role_label}:**\n{content}\n\n")

    def new_session(self):
        """开始新会话（新文件）"""
        date_str = datetime.now().strftime("%Y-%m-%d")
        num = get_next_session_num(self.sessions_dir, date_str)
        filename = f"{date_str}_{num:03d}.md"
        self.current_file = os.path.join(self.sessions_dir, filename)
        self.current_date = date_str
        with open(self.current_file, "w", encoding="utf-8") as f:
            f.write(f"# 会话记录 {date_str} #{num:03d}\n\n")


# ============================================================
# 完整对话流程
# ============================================================

def chat(user_message: str, history: list, api_config: dict, config: dict,
         index: dict, session_logger: SessionLogger = None) -> dict:
    """
    完整对话流程：
    1. 记录用户消息到会话日志
    2. classify_xy - 信息提取+坐标标定
    3. silk_retrieve - 丝线记忆检索
    4. 拼接上下文
    5. 调模型生成回复
    6. 记录回复到会话日志
    7. 返回回复和状态信息

    返回 {"reply": str, "classify": dict, "silk": str, "error": str}
    """
    result = {"reply": "", "classify": None, "silk": "", "error": "", "input_tokens": 0, "output_tokens": 0}

    # 记录用户消息
    if session_logger:
        session_logger.log_message("user", user_message)

    # Step 1: 信息提取+坐标标定
    classify_result = classify_xy(user_message, api_config, config)
    result["classify"] = classify_result

    # Step 2: 丝线记忆检索
    silk_text = ""
    if classify_result:
        silk_text = silk_retrieve(classify_result, index, config)
    result["silk"] = silk_text

    # Step 3: 拼接上下文
    system_prompt = load_text(config.get("paths", {}).get("system_prompt", ""))
    safety_rules = load_text(config.get("paths", {}).get("safety_rules", ""))

    # 构建system消息
    system_parts = []
    if system_prompt:
        system_parts.append(system_prompt)
    if safety_rules:
        system_parts.append(f"[安全约束]\n{safety_rules}")
    if silk_text:
        system_parts.append(silk_text)

    system_content = "\n\n".join(system_parts)

    # 滑动窗口
    max_history = config.get("context", {}).get("max_history_tokens", 4000)
    trimmed = trim_history(history, max_history)

    # 构建消息列表
    messages = []
    if system_content:
        messages.append({"role": "system", "content": system_content})
    messages.extend(trimmed)
    messages.append({"role": "user", "content": user_message})

    # 估算输入token数
    input_tokens = sum(estimate_tokens(m.get("content", "")) for m in messages)
    result["input_tokens"] = input_tokens

    # Step 4: 调模型生成回复
    timeout = config.get("api_call", {}).get("timeout", 60)
    max_retries = config.get("api_call", {}).get("max_retries", 2)
    retry_delay = config.get("api_call", {}).get("retry_delay", 2)

    max_output_tokens = config.get("context", {}).get("max_output_tokens", 8192)

    reply = call_model(api_config, messages, temperature=0.7, max_tokens=max_output_tokens,
                       timeout=timeout, max_retries=max_retries, retry_delay=retry_delay)

    if reply is None:
        result["error"] = "模型调用失败，请检查API配置和网络连接"
        return result

    result["reply"] = reply
    result["output_tokens"] = estimate_tokens(reply)

    # 记录回复
    if session_logger:
        session_logger.log_message("assistant", reply)

    return result


# ============================================================
# 三个最小工具（安全结构取自完整版，去除插件依赖）
# ============================================================

TOOL_DEFINITIONS = [
    {"type": "function", "function": {
        "name": "read_file", "description": "读取允许目录内的文本文件。",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file", "description": "在workspace内写入文本文件。",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "search", "description": "在允许目录内搜索文本。",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"}, "path": {"type": "string"}},
            "required": ["query"]}}},
]


def _resolve_path(path: str, config: dict) -> str:
    if os.path.isabs(path):
        return os.path.normpath(path)
    root = os.path.dirname(os.path.abspath(config.get("_config_file", "config.yaml")))
    return os.path.normpath(os.path.join(root, path))


def _is_path_allowed(path: str, allowed_dirs: list) -> bool:
    target = os.path.normcase(os.path.abspath(path))
    for allowed in allowed_dirs:
        root = os.path.normcase(os.path.abspath(allowed))
        try:
            if os.path.commonpath([target, root]) == root:
                return True
        except ValueError:
            continue
    return False


def execute_tool(name: str, arguments: dict, config: dict) -> str:
    cfg = config.get("tools", {})
    workspace = _resolve_path(cfg.get("workspace", "./workspace"), config)
    allowed = [_resolve_path(item, config)
               for item in cfg.get("readable_paths", ["./workspace"])]
    protected = set(cfg.get("protected_files", []))
    os.makedirs(workspace, exist_ok=True)

    if name == "read_file":
        requested = str(arguments.get("path", ""))
        target = _resolve_path(requested, config)
        if not _is_path_allowed(target, allowed):
            return f"[错误] 无权读取该路径: {requested}"
        if not os.path.isfile(target):
            return f"[错误] 文件不存在: {requested}"
        with open(target, "r", encoding="utf-8", errors="replace") as file:
            limit = int(cfg.get("max_read_size", 10000))
            content = file.read(limit + 1)
        return content[:limit] + ("\n...[已截断]" if len(content) > limit else "")

    if name == "write_file":
        requested = str(arguments.get("path", ""))
        if os.path.isabs(requested):
            return "[错误] 写入路径必须是workspace内的相对路径"
        target = os.path.normpath(os.path.join(workspace, requested))
        if not _is_path_allowed(target, [workspace]):
            return "[错误] 只能在workspace目录下写入文件"
        if os.path.basename(target) in protected:
            return f"[错误] 不能覆盖受保护文件: {os.path.basename(target)}"
        atomic_write_text(target, str(arguments.get("content", "")))
        return f"已写入: {requested}"

    if name == "search":
        query = str(arguments.get("query", "")).lower()
        requested = str(arguments.get("path", "./workspace"))
        root = _resolve_path(requested, config)
        if not query:
            return "[错误] 搜索词不能为空"
        if not _is_path_allowed(root, allowed) or not os.path.isdir(root):
            return f"[错误] 无权搜索或目录不存在: {requested}"
        results, limit = [], int(cfg.get("max_search_lines", 50))
        for folder, dirs, files in os.walk(root):
            dirs[:] = [item for item in dirs
                        if not item.startswith(".") and item != "__pycache__"]
            for filename in files:
                if not filename.endswith((".md", ".txt", ".py", ".yaml", ".json")):
                    continue
                path = os.path.join(folder, filename)
                try:
                    with open(path, "r", encoding="utf-8", errors="replace") as file:
                        for line_number, line in enumerate(file, 1):
                            if query in line.lower():
                                relative = os.path.relpath(path, root).replace("\\", "/")
                                results.append(
                                    f"{relative}:{line_number}: "
                                    f"{line.rstrip()[:200]}"
                                )
                                if len(results) >= limit:
                                    return "\n".join(results)
                except OSError:
                    continue
        return "\n".join(results) if results else f"未找到包含“{query}”的内容"
    return f"[错误] 未知工具: {name}"


def chat_with_tools(user_message: str, history: list, api_config: dict,
                    config: dict, index: dict,
                    session_logger: SessionLogger = None) -> dict:
    """论文版对话循环：当前消息分类、丝线检索、最多8轮三个工具。"""
    result = {
        "reply": "", "classify": None, "silk": "", "error": "",
        "classify_error": "", "silk_matches": [],
        "input_tokens": 0, "output_tokens": 0, "tool_calls_log": [],
    }
    if session_logger:
        session_logger.log_message("user", user_message)
    classified, classify_error = classify_xy(
        user_message, api_config, config, return_error=True
    )
    result["classify"] = classified
    result["classify_error"] = classify_error
    if classified:
        silk, matches = silk_retrieve(
            classified, index, config, return_matches=True
        )
        result["silk_matches"] = matches
    else:
        silk = ""
    result["silk"] = silk

    parts = [
        load_text(config.get("paths", {}).get("system_prompt", "")),
        load_text(config.get("paths", {}).get("safety_rules", "")),
        silk,
    ]
    system = "\n\n".join(item for item in parts if item)
    messages = ([{"role": "system", "content": system}] if system else [])
    messages += trim_history(
        history, config.get("context", {}).get("max_history_tokens", 4000)
    )
    messages.append({"role": "user", "content": user_message})
    result["input_tokens"] = sum(
        estimate_tokens(item.get("content", "")) for item in messages
    )
    api_cfg = config.get("api_call", {})
    max_rounds = config.get("tools", {}).get("max_rounds", 8)
    for round_number in range(max_rounds + 1):
        response = call_model(
            api_config, messages, temperature=0.7,
            max_tokens=config.get("context", {}).get("max_output_tokens", 8192),
            timeout=api_cfg.get("timeout", 60),
            max_retries=api_cfg.get("max_retries", 2),
            retry_delay=api_cfg.get("retry_delay", 2),
            tools=TOOL_DEFINITIONS,
        )
        if not response:
            result["error"] = "模型调用失败，请检查API配置和网络连接"
            return result
        calls = response.get("tool_calls", [])
        if not calls:
            result["reply"] = response.get("content", "")
            result["output_tokens"] = estimate_tokens(result["reply"])
            break
        assistant = {"role": "assistant", "content": response.get("content", ""),
                     "tool_calls": []}
        for call in calls:
            assistant["tool_calls"].append({
                "id": call["id"], "type": "function",
                "function": {"name": call["name"],
                             "arguments": call["arguments"]},
            })
        messages.append(assistant)
        for call in calls:
            try:
                arguments = json.loads(call["arguments"])
            except json.JSONDecodeError:
                arguments = {}
            output = execute_tool(call["name"], arguments, config)
            result["tool_calls_log"].append({
                "round": round_number + 1, "tool": call["name"],
                "args": arguments, "result_preview": output[:200],
            })
            messages.append({
                "role": "tool", "tool_call_id": call["id"], "content": output,
            })
    else:
        result["error"] = f"工具调用超过{max_rounds}轮限制"
    if session_logger and result["reply"]:
        session_logger.log_message("assistant", result["reply"])
    return result


# ============================================================
# 初始化：创建Y轴目录
# ============================================================

def init_silk_directories(silk_root: str):
    """启动时创建Y01-Y18目录"""
    os.makedirs(silk_root, exist_ok=True)
    for i in range(1, 19):
        y_dir = os.path.join(silk_root, f"Y{i:02d}")
        os.makedirs(y_dir, exist_ok=True)
