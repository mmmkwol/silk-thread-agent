# 丝线 Agent：论文参考实现

一个本地运行、单用户、轻量的 Agent MVP，用显式 XY 坐标与关键词检索长期记忆，而不是把全部历史笔记持续塞入上下文。

本仓库对应论文：

> 田源（Yuan Tian），《扔掉集装箱——丝线记忆系统与 Agent 精简方案》  
> *Discard the Container: Silk Thread Memory and the Case for Agent Minimalism*

这里提供的是论文算法与架构的可运行参考实现，不是完整版产品。实现以最初 MVP 为骨架，只从完整版中裁剪了论文明确描述的工具安全、原子写入和人工记忆管理能力。

## 主要功能

- 6个意识维度（X01–X06）×18个涌现层级（Y01–Y18）的坐标体系；
- 原始论文检索公式：坐标曼哈顿距离权重0.7，关键词交集权重0.3；
- 当前用户消息独立分类，不使用查询改写、向量数据库或embedding模型；
- 4000 token短期对话滑动窗口；
- 最多2500 token的长期记忆按需注入；
- 每轮问答使用同一个主模型生成一条结构化长期记忆；
- `sessions/`、`daily_logs/`、`silk_threads/`三层本地存储；
- 按Y层浏览、加载、编辑和删除记忆；
- `read_file`、`write_file`、`search`三个最小工具；
- 路径白名单、workspace写入隔离、受保护文件和工具轮次上限；
- API配置的添加、修改、删除和连接测试；
- 启动时自动让localhost绕过系统全局代理。

本版本不包含插件系统、联网搜索、BM25/hybrid检索、查询改写、独立记笔记模型、多Agent或向量数据库。

## 工作流程

### 对话与召回

```text
当前用户消息
  → LLM生成 topic / x_tags / y_tags / keywords
  → 程序计算曼哈顿距离和关键词交集
  → 按融合分数排序
  → 在token预算内注入命中的长期记忆
  → 主模型回答（必要时调用读、写、搜工具）
```

XY分类是一次独立API调用，使用`temperature=0`。它只读取当前用户消息，不携带历史对话，也不由LLM直接决定召回结果。LLM负责输出路由标签，程序负责计算距离、排序和token预算。

### 每轮记忆写入

自动记忆开启时，每轮回答完成后，系统使用同一个主API生成一个JSON对象：

```json
{
  "topic": "世界模型与确定性",
  "x_tags": ["X04"],
  "y_tags": ["Y12"],
  "keywords": ["世界模型", "确定性", "因果律"],
  "summary": "用户认为世界模型主要解决确定性和因果律问题。"
}
```

摘要必须保留信息主体，并以“用户认为”“用户发现”“用户提到”“用户回忆”“Agent认为”“Agent指出”或“双方认为”开头。JSON、XY或来源前缀不合格时，本轮写入失败，原始会话仍保存在`sessions/`。

### 三层本地存储

| 目录 | 内容 | 规则 |
|---|---|---|
| `sessions/` | 用户和Agent的完整原始对话 | 每个新会话一个Markdown文件 |
| `daily_logs/` | 成功生成的长期记忆日志 | 按日期追加，作为写入历史 |
| `silk_threads/` | 按Y层组织的记忆副本和JSON索引 | 用于检索和人工策展 |

多Y记忆会在多个`silk_threads/YXX/`目录下保存物理副本，但在`_index.json`中仍是一条记忆、一个ID。人工编辑坐标时，程序会重组对应Y目录文件；删除时会删除索引项及其全部物理副本，但不会篡改已经追加的`daily_logs/`历史。

## XY坐标与检索公式

### X轴：信息的认知性质

| 标签 | 含义 |
|---|---|
| X01 | 记忆：有具体时空和亲历者的个人经历 |
| X02 | 知识：教材、论文、他人陈述等外部来源 |
| X03 | 感受：感官或情感上的即时反应 |
| X04 | 认识：用户形成的判断和结论 |
| X05 | 资源：用户拥有或可使用的工具与信息 |
| X06 | 思考：仍在推演、尚未形成结论的过程 |

### Y轴：从微观到宏观的涌现层级

| 范围 | 含义 |
|---|---|
| Y01–Y04 | 粒子、原子、分子、生物大分子 |
| Y05–Y07 | 细胞、组织器官、生物个体 |
| Y08–Y10 | 意识心理、种群社会、生态系统 |
| Y11–Y14 | 人类组织、技术、市场经济、制度文化 |
| Y15–Y18 | 人类文明、行星恒星、星系、宇宙与形而上 |

### 双路融合

对查询坐标与每条记忆的全部坐标组合计算最小曼哈顿距离：

```text
d = |X查询 - X记忆| + |Y查询 - Y记忆|
```

默认阈值为3：

```text
坐标分 = 1 - d / (阈值 + 1)       当 d ≤ 阈值
坐标分 = 0                        当 d > 阈值

关键词分 = |查询关键词 ∩ 记忆关键词|
           / max(|查询关键词|, |记忆关键词|)

融合分 = 0.7 × 坐标分 + 0.3 × 关键词分
```

任一路得分大于0即可进入排序。时间不参与评分。最终只注入token预算内的记忆摘要。

> XY编号在论文公式中被视为数轴。它是本论文参考实现的一部分，不代表X轴类别之间天然具有连续距离语义。

## 快速开始

### 环境

- Python 3.10或更高版本；
- Gradio 6；
- 一个兼容OpenAI `POST /chat/completions`格式的API；
- 若要使用三个工具，模型/API还需要支持OpenAI格式的`tool_calls`。

### 安装

```bash
python -m pip install -r requirements.txt
```

### 启动

```bash
python run.py
```

默认地址：

```text
http://127.0.0.1:7860
```

程序会尝试自动打开浏览器。开启全局代理时，启动逻辑会将`127.0.0.1`、`localhost`和`::1`加入`NO_PROXY/no_proxy`，避免Gradio本地自检被代理拦截。

也可以直接运行：

```bash
python app.py
```

### 配置API

首次启动后，在右侧“API配置”面板中填写：

- 名称；
- Base URL，例如`https://example.com/v1`；
- API Key；
- 模型名。

点击“添加”，再点击“测试连接”。配置保存在本地`api_configs.json`中。

也可以复制示例文件：

```bash
copy api_configs.json.example api_configs.json
```

Linux/macOS：

```bash
cp api_configs.json.example api_configs.json
```

`api_configs.json`包含明文API Key，已被`.gitignore`排除。不要把它提交到仓库、截图或发送给他人。

## 界面使用

### 对话

- 选择主模型；
- 勾选“自动记笔记”时，每轮回答后写入一条长期记忆；
- 状态栏显示XY分类、丝线是否命中、实际注入的记忆ID、工具调用次数和估算token；
- “记笔记”按钮用于补记自动写入失败或未开启自动记忆的问答；
- 有未记录问答时，“新会话”不会直接清空当前会话。

“丝线命中：是”表示相应记忆摘要已经进入本轮主模型上下文，不代表模型一定会在正文中逐条引用它。状态栏列出的ID是本轮实际注入的长期记忆ID。

### 搜记忆

“搜记忆”使用与对话相同的XY分类与论文检索公式，但不生成普通对话回答。它适合检查某个查询被标到什么坐标、是否能召回已有记忆。

### 人工记忆管理

为避免前端联动缓存造成Y层串层，管理操作采用显式按钮：

1. 选择Y层；
2. 点击“读取该层”；
3. 在下拉列表中选择记忆；
4. 点击“加载”；
5. 修改话题、摘要、关键词或XY JSON；
6. 点击“保存修改”。

删除前必须勾选“确认删除”。多Y记忆会在每个相关Y层的查询结果中出现，这是同一ID的多层路由，不是重复记忆。

XY编辑格式：

```json
[["X04", "Y12"], ["X06", "Y08"]]
```

## 三个最小工具与安全边界

| 工具 | 功能 | 程序约束 |
|---|---|---|
| `read_file` | 读取文本文件 | 只能读取`readable_paths`内的文件 |
| `write_file` | 写入文本文件 | 只接受workspace内的相对路径 |
| `search` | 搜索目录中的文本 | 只能搜索`readable_paths`，限制返回行数 |

默认可读目录：

```text
workspace/
daily_logs/
silk_threads/
sessions/
```

项目根目录默认不在读取白名单中。因此，要求Agent读取项目根目录的`requirements.txt`时会被拒绝；这表示代码层安全约束生效，不表示模型没有`read_file`工具。

默认写入目录只有`workspace/`。程序还保护`core.py`、`app.py`、`config.yaml`、`api_configs.json`、`requirements.txt`和`_index.json`等文件名。工具最多递归调用8轮。

这是一套MVP级本地安全边界，不是面向不受信任多用户或公网部署的完整沙箱。不要把`server.host`改成`0.0.0.0`后直接暴露到公网。

## 配置

主要参数位于`config.yaml`：

```yaml
context:
  max_history_tokens: 4000
  max_silk_tokens: 2500
  max_output_tokens: 8192

retrieval:
  manhattan_threshold: 3
  coordinate_weight: 0.7
  keyword_weight: 0.3

tools:
  max_rounds: 8
  workspace: "./workspace"
```

`max_history_tokens`只限制短期历史消息。状态栏显示的总输入还包含system prompt、安全规则、当前用户消息和命中的丝线记忆，因此总数可能略高于4000。

## 项目结构

```text
thread-mvp-paper/
├── app.py                    # Gradio界面与交互流程
├── core.py                   # XY分类、检索、记忆、工具与会话核心
├── persistence.py            # 原子写入与进程内文件锁
├── api_manager.py            # 本地API配置管理
├── launch_utils.py           # localhost代理绕过
├── run.py                    # 推荐启动入口
├── config.yaml
├── requirements.txt
├── api_configs.json.example
├── config/
│   ├── system_prompt.md
│   └── safety.md
├── tests/
│   └── test_core.py
├── sessions/                 # 运行时生成，Git忽略
├── daily_logs/               # 运行时生成，Git忽略
├── silk_threads/             # 运行时生成，Git忽略
├── workspace/                # 工具写入目录，Git忽略
└── logs/                     # 错误日志，Git忽略
```

## 测试

核心测试不调用真实API：

```bash
python -m unittest discover -s tests -v
```

覆盖：

- 曼哈顿距离和双路召回；
- 实际注入记忆ID；
- 单轮结构化记忆的三层写入；
- 来源前缀失败诊断；
- workspace路径逃逸拦截；
- 读、写、搜工具；
- 编辑坐标后的Y目录重组；
- 删除索引及物理副本。

论文中的token与召回实验数据属于论文实验结果，不等同于上述单元测试，也不会在安装后自动复现。

## 状态栏诊断

### 坐标标定失败

分类失败发生在曼哈顿检索之前。状态栏会区分：

- 分类API调用失败或返回为空；
- 分类JSON解析失败；
- 模型返回的字段或XY不合法。

分类失败时，对话仍会继续，但本轮不会执行长期记忆检索。

### 记笔记失败

常见原因：

- 摘要API调用失败；
- 返回内容不是有效JSON；
- topic、XY、keywords或summary字段不合格；
- summary没有保留论文要求的信息来源前缀。

结构化输出质量取决于所选模型。推理型模型可能在较小输出预算下只返回思考内容而没有最终JSON；当前分类预算为500 token，摘要预算为800 token。

## 已知限制

- 当前是单用户、本地MVP，使用全局`CONFIG/INDEX/SESSION_LOGGER`，不支持多用户并发。
- `_index.json`为线性扫描的JSON索引，适合数百条量级；大规模记忆需要其他索引后端。
- XY分类和摘要仍依赖LLM遵循结构化输出，无法做到完全确定。
- 原始论文曼哈顿公式会把X01–X06当作连续数轴，这是论文算法的已知简化。
- 关键词路线只计算精确词项交集，不处理同义词。
- 正确注入记忆不保证模型一定在回答中引用或采纳它。
- 自动记忆当前是一轮一条，可能保存低价值通用问答；更完整的准入、冲突和版本策略留给完整版。
- 工具安全是路径级最小防护，不是操作系统级容器或强隔离沙箱。
- API兼容性因供应商而异，尤其是`tool_calls`、推理内容字段和JSON输出行为。

## 设计边界

这个仓库有意保持小：

- LLM负责理解自然语言、生成XY/关键词和摘要；
- 程序负责距离计算、排序、token预算、路径权限和持久化；
- 用户通过记忆管理界面进行最终策展。

更复杂的检索、记忆准入、引用约束、插件和多模型调度属于完整版研究方向，不在本论文参考实现中继续扩张。

## 许可证

[MIT License](LICENSE)

## Citation

**Paper (Zenodo):** [https://doi.org/10.5281/zenodo.21442211](https://doi.org/10.5281/zenodo.21442211)

```bibtex
@misc{tian2026discard,
  author       = {Tian, Yuan},
  title        = {Discard the Container: Silk Thread Memory and the Case for Agent Minimalism},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.21442211},
  url          = {https://doi.org/10.5281/zenodo.21442211}
}
```

This paper is a follow-up to:

```bibtex
@misc{tian2026drag,
  author       = {Tian, Yuan},
  title        = {Drag the Container: Agent System Overhead, Silk Thread Memory, and the IOR Efficiency Metric},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.21441729},
  url          = {https://doi.org/10.5281/zenodo.21441729}
}
```

## 作者

田源（Yuan Tian）  
独立研究者，北京
