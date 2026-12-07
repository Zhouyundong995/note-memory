"""100-case local benchmark dataset for notes-memory.

SEEDS are inserted in order; later duplicates of the same subject+predicate
supersede earlier ones (used by the temporal/update cases).
QUERIES carry expected seed indices; empty expected = abstention case.
"""

SEEDS = [
    ("用户", "交流语言", "中文", "semantic"),
    ("用户", "回答风格", "直接给一个明确推荐,不喜欢罗列选项", "preference"),
    ("用户", "时区", "CST UTC+8", "semantic"),
    ("用户", "宿主机", "aarch64 Android 15 内核", "semantic"),
    ("用户", "终端", "无 tmux,无 jq", "semantic"),
    ("Hermes", "版本", "v0.23.6 git 安装", "semantic"),
    ("Hermes", "路径", "/root/.hermes/hermes-agent", "semantic"),
    ("notes-memory", "数据存储", "本地 SQLite WAL", "semantic"),
    ("notes-memory", "推理端点", "OpenAI 兼容 chat 与 embeddings API", "semantic"),
    ("notes-memory", "embedding 模型", "bge-m3,1024 维", "semantic"),
    ("notes-memory", "检索", "多臂加权 RRF", "semantic"),
    ("notes-memory", "遗忘", "tombstone 可逆遗忘", "semantic"),
    ("notes-memory", "审计", "全量 audit 日志", "semantic"),
    ("notes-memory", "schema 版本", "v2", "semantic"),
    ("notes-memory", "工具数", "23", "semantic"),
    ("WorkBuddy", "代理端口", "127.0.0.1:7864", "semantic"),
    ("WorkBuddy", "chat 模型", "cn:hy4flash-free", "semantic"),
    ("WorkBuddy", "embeddings", "bge-m3", "semantic"),
    ("OpenClaw", "状态", "已彻底卸载", "semantic"),
    ("OpenClaw", "残留", "仅 agent-importers 与日志", "semantic"),
    ("gateway", "托管", "systemd,active + enabled", "semantic"),
    ("gateway", "接管脚本", "/usr/local/sbin/hermes-systemd-takeover.sh", "semantic"),
    ("仓库", "note-memory 地址", "github.com/Zhouyundong995/note-memory", "semantic"),
    ("仓库", "可见性", "PUBLIC", "semantic"),
    ("仓库", "最新提交", "2a9cecd v2.0.0 架构升级", "semantic"),
    ("MemPalace", "LongMemEval", "96.6% R@5 原始", "semantic"),
    ("Mem0", "LoCoMo", "92.5", "semantic"),
    ("Hindsight", "LongMemEval", "自称 SOTA 且有第三方复现", "semantic"),
    ("omh 插件", "结论", "放弃安装", "episodic"),
    ("omh 插件", "理由", "host subprocess 绕过审批", "semantic"),
    ("用户", "审批立场", "审批提示不是限制产出的原因", "preference"),
    ("用户", "依赖偏好", "零依赖可验证", "preference"),
    ("用户", "omh 立场", "不装 omh", "preference"),
    ("用户", "token", "不缺", "semantic"),
    ("notes-memory", "队列", "queue.jsonl 持久异步", "semantic"),
    ("notes-memory", "HTTP API", "127.0.0.1:8765", "semantic"),
    ("notes-memory", "生命周期", "active/superseded/warm/cold/deleted", "semantic"),
    ("notes-memory", "检索臂", "keyword/semantic/vector/graph/temporal", "semantic"),
    ("notes-memory", "实体消歧", "union-find + 共现", "semantic"),
    ("notes-memory", "观察", "带证据引用和趋势", "semantic"),
    ("用户", "中文偏好", "中文回复", "preference"),
    ("Hermes", "记忆注入", "会话开始快照", "semantic"),
    ("session_search", "作用", "全量历史 FTS5", "semantic"),
    ("用户", "备份偏好", "无", "preference"),
    ("用户", "工作目录", "/root", "semantic"),
    ("用户", "笔记目录", "/root/notes", "semantic"),
    ("用户", "笔记文件", "memory.md", "semantic"),
    ("用户", "记忆上限", "MEMORY.md 3000 字符", "semantic"),
    ("用户", "用户画像", "USER.md 1800 字符", "semantic"),
    ("用户", "nudge", "6 轮", "semantic"),
    ("用户", "外部 provider", "无", "semantic"),
    # 更新/矛盾对（旧在前，新在后）
    ("项目X", "状态", "计划中", "semantic"),
    ("项目X", "状态", "已上线", "semantic"),
    ("团队", "人数", "5", "semantic"),
    ("团队", "人数", "8", "semantic"),
    ("工具A", "版本", "1.0", "semantic"),
    ("工具A", "版本", "2.0", "semantic"),
    ("端点", "端口", "7864", "semantic"),
    ("端点", "端口", "7865", "semantic"),
]

QUERIES = []
def q(text, expected, cat):
    QUERIES.append({"q": text, "expected": expected, "cat": cat})

# --- direct: 40 ---
for text, exp in [
    ("用户用什么语言交流", [0]), ("用户喜欢什么样的回答风格", [1]),
    ("用户在哪个时区", [2]), ("用户的宿主机是什么架构", [3]),
    ("终端里有没有 tmux 和 jq", [4]), ("Hermes 是什么版本", [5]),
    ("Hermes 安装在哪里", [6]), ("notes-memory 的数据存在哪里", [7]),
    ("notes-memory 的推理端点是什么", [8]), ("notes-memory 用什么 embedding 模型", [9]),
    ("notes-memory 的检索怎么融合", [10]), ("notes-memory 怎么遗忘", [11]),
    ("notes-memory 有没有审计日志", [12]), ("notes-memory schema 版本号", [13]),
    ("notes-memory 有多少工具", [14]), ("WorkBuddy 代理监听哪个端口", [15]),
    ("WorkBuddy 的 chat 模型叫什么", [16]), ("WorkBuddy 的 embeddings 模型", [17]),
    ("OpenClaw 现在什么状态", [18]), ("OpenClaw 还残留什么", [19]),
    ("gateway 由谁托管", [20]), ("gateway 接管脚本路径", [21]),
    ("note-memory 仓库地址", [22]), ("note-memory 仓库是公开还是私有", [23]),
    ("v2.0.0 架构升级的提交号", [24]), ("MemPalace 的 LongMemEval 分数", [25]),
    ("Mem0 的 LoCoMo 分数", [26]), ("Hindsight 的基准表现", [27]),
    ("omh 插件装了吗", [28]), ("为什么不装 omh", [29]),
    ("用户怎么看审批提示", [30]), ("用户偏好什么依赖", [31]),
    ("用户对 omh 的立场", [32]), ("用户缺 token 吗", [33]),
    ("notes-memory 的写入队列", [34]), ("notes-memory 的 HTTP API 端口", [35]),
    ("notes-memory 有哪些生命周期状态", [36]), ("notes-memory 有哪几个检索臂", [37]),
    ("notes-memory 怎么做实体消歧", [38]), ("notes-memory 的观察带什么", [39]),
]:
    q(text, exp, "direct")

# --- paraphrase: 30 ---
for text, exp in [
    ("平时聊天你说中文还是英文", [0]), ("给他的答案要不要列一堆选项", [1]),
    ("现在几点是按哪个时区算的", [2]), ("这台机器是 x86 还是 arm", [3]),
    ("能不能在终端里用 tmux 分屏", [4]), ("当前 Hermes 是哪个发行版", [5]),
    ("hermes 可执行文件在哪个目录", [6]), ("记忆库文件放在哪个路径", [7]),
    ("模型调用走哪个服务", [8]), ("语义向量是多少维的", [9]),
    ("召回是怎么合并多路结果的", [10]), ("删掉的记忆还能找回来吗", [11]),
    ("能查到谁在什么时候改了记忆吗", [12]), ("数据库结构现在第几版", [13]),
    ("插件对外暴露多少能力", [14]), ("本地代理跑在什么地址", [15]),
    ("聊天用哪个模型", [16]), ("向量化用哪个模型", [9, 17]),
    ("旧 agent 清理干净了吗", [18]), ("还有没有 openclaw 的东西", [19]),
    ("网关是怎么常驻的", [20]), ("systemd 接管脚本在哪", [21]),
    ("代码托管在哪个平台", [22]), ("别人能看到这个仓库吗", [23]),
    ("最新架构升级是哪次提交", [24]), ("mem0 在 LoCoMo 上多少分", [26]),
    ("hindsight 说自己多强", [27]), ("那个插件最后装了吗", [28]),
    ("放弃那个插件的原因", [29]), ("他觉得审批弹窗影响效率吗", [30]),
]:
    q(text, exp, "paraphrase")

# --- multi-hop: 10 ---
q("用户在 Android 上跑 Hermes,用的什么聊天模型和 embedding 模型", [3, 16, 17], "multihop")
q("notes-memory 的数据和向量分别存在哪、用什么模型", [7, 9], "multihop")
q("omh 被拒和用户对依赖的偏好有什么关系", [29, 31, 32], "multihop")
q("仓库公开,最新提交是哪个版本", [23, 24], "multihop")
q("MemPalace、Mem0、Hindsight 的基准分数", [25, 26, 27], "multihop")
q("Hermes 版本和安装路径", [5, 6], "multihop")
q("终端环境缺什么工具", [4], "multihop")
q("记忆上限和画像上限是多少", [47, 48], "multihop")
q("nudge 间隔和外部 provider 状态", [49, 50], "multihop")
q("笔记目录和笔记文件名", [45, 46], "multihop")

# --- temporal / update: 10 ---
q("项目X 现在什么状态", [52], "temporal")
q("团队现在几个人", [54], "temporal")
q("工具A 现在什么版本", [56], "temporal")
q("端点现在用哪个端口", [58], "temporal")
q("项目X 之前是什么状态", [51], "temporal")
q("团队之前几个人", [53], "temporal")
q("工具A 上一版是多少", [55], "temporal")
q("端点之前是哪个端口", [57], "temporal")
q("项目X 变更过吗", [51, 52], "temporal")
q("团队规模有变化吗", [53, 54], "temporal")

# --- abstention: 10 ---
for text in ["用户养了什么宠物", "用户的生日是哪天", "公司地址在哪里",
             "周末通常去哪家餐厅", "用户有几个孩子", "上次旅行的目的地",
             "用户的血型", "最喜欢的电影", "车是什么牌子", "银行账号后四位"]:
    q(text, [], "abstain")

assert len(QUERIES) == 100, len(QUERIES)
assert all(i < len(SEEDS) for x in QUERIES for i in x["expected"])