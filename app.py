# =============================================================================
# PDF 摘要提取工具 - 基于 Gradio + DeepSeek API
# =============================================================================
#
# 【摘要方式对比】
#
#   本地算法（sumy）：抽取式摘要，从原文挑句子，无需网络，速度快
#   DeepSeek API   ：生成式摘要，理解语义后重新表述，质量更高，需要 API Key
#
# 【DeepSeek API 说明】
#   - 兼容 OpenAI SDK，只需修改 base_url 和 api_key
#   - base_url : https://api.deepseek.com
#   - 模型列表 : deepseek-chat / deepseek-reasoner
#   - 申请 Key : https://platform.deepseek.com/api_keys
#
# =============================================================================

import sys
import os
import subprocess

# -----------------------------------------------------------------------------
# 虚拟环境自举：若当前不在 .venv 中，则自动切换后重启
# -----------------------------------------------------------------------------
def _ensure_venv():
    venv_python = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        ".venv", "Scripts", "python.exe"
    )
    if os.path.exists(venv_python) and \
       os.path.abspath(sys.executable) != os.path.abspath(venv_python):
        print(f"[INFO] 切换到虚拟环境: {venv_python}")
        result = subprocess.run([venv_python] + sys.argv)
        sys.exit(result.returncode)

_ensure_venv()

# -----------------------------------------------------------------------------
# 导入依赖
# -----------------------------------------------------------------------------
import gradio as gr
import fitz                                              # PyMuPDF：解析 PDF
from openai import OpenAI                               # DeepSeek API（兼容 OpenAI SDK）
from sumy.parsers.plaintext import PlaintextParser      # 本地摘要：文本解析
from sumy.nlp.tokenizers import Tokenizer               # 本地摘要：分词器
from sumy.summarizers.lsa import LsaSummarizer          # 本地算法：LSA
from sumy.summarizers.lex_rank import LexRankSummarizer # 本地算法：LexRank
from sumy.summarizers.luhn import LuhnSummarizer        # 本地算法：Luhn
import nltk
from dotenv import load_dotenv

# 下载 NLTK 分句模型（本地算法依赖，首次运行自动下载）
for resource in ["tokenizers/punkt", "tokenizers/punkt_tab"]:
    try:
        nltk.data.find(resource)
    except LookupError:
        nltk.download(resource.split("/")[-1])


# =============================================================================
# DeepSeek API 客户端
# =============================================================================
# OpenAI SDK 通过修改 base_url 即可对接 DeepSeek。
# api_key 优先从环境变量 DEEPSEEK_API_KEY 读取；
# 若未设置，界面上的输入框会提供运行时输入的入口。
# =============================================================================

def get_deepseek_client(api_key: str) -> OpenAI:
    """
    创建 DeepSeek API 客户端。

    DeepSeek 完全兼容 OpenAI SDK，只需两处修改：
      1. base_url → https://api.deepseek.com
      2. api_key  → 你的 DeepSeek API Key

    Args:
        api_key: DeepSeek API Key 字符串

    Returns:
        配置好的 OpenAI 客户端实例
    """
    return OpenAI(
        api_key=api_key,
        base_url="https://api.deepseek.com",  # DeepSeek 的 API 入口
    )


# =============================================================================
# PDF 文本提取
# =============================================================================

def extract_text_from_pdf(pdf_path: str) -> tuple[str, int]:
    """
    使用 PyMuPDF 从 PDF 提取全部文本。

    Returns:
        (full_text, page_count)
    """
    doc = fitz.open(pdf_path)
    full_text = []
    page_count = len(doc)

    for page_num in range(page_count):
        page = doc[page_num]
        text = page.get_text("text")
        if text.strip():
            full_text.append(f"--- 第 {page_num + 1} 页 ---\n{text}")

    doc.close()
    return "\n\n".join(full_text), page_count


# =============================================================================
# 摘要生成：本地算法（sumy）
# =============================================================================

def summarize_local(text: str, method: str, sentence_count: int) -> str:
    """
    使用本地统计算法生成抽取式摘要（无需网络，无需 API Key）。

    抽取式摘要：直接从原文中挑选最重要的句子，不改写内容。

    Args:
        text          : 原始文本
        method        : 算法名称（与 Radio 选项对应）
        sentence_count: 摘要句数

    Returns:
        摘要字符串
    """
    if not text.strip():
        return "未能提取到有效文本内容。"

    cleaned = " ".join(text.split())  # 压缩多余空白

    if len(cleaned) < 200:
        return "文本内容过短，无需摘要：\n\n" + cleaned

    try:
        parser = PlaintextParser.from_string(cleaned, Tokenizer("english"))

        summarizer_map = {
            "LSA（潜在语义分析）": LsaSummarizer(),
            "LexRank（图排序）":   LexRankSummarizer(),
            "Luhn（关键词频率）":  LuhnSummarizer(),
        }
        summarizer = summarizer_map.get(method, LsaSummarizer())
        sentences = summarizer(parser.document, sentence_count)
        summary = " ".join(str(s) for s in sentences)
        return summary if summary.strip() else "摘要生成失败，请尝试其他算法。"

    except Exception:
        # 降级：按句号切分取前 N 句
        sentences = [s.strip() for s in cleaned.replace("。", ".").split(".") if s.strip()]
        return "（简单截取模式）\n\n" + ". ".join(sentences[:sentence_count]) + "."


# =============================================================================
# 摘要生成：DeepSeek API（生成式摘要）
# =============================================================================

# 文本截断阈值：避免超出模型上下文窗口或产生过高费用
# deepseek-chat 支持 64K token，约 4 个字符 = 1 token，128000 字符约 32K token
MAX_CHARS = 12000  # 保守截断，约 3000 token，足够摘要大多数文档

def summarize_with_deepseek(
    text: str,
    api_key: str,
    model: str,
    language: str,
    sentence_count: int,
) -> str:
    """
    调用 DeepSeek API 生成生成式摘要。

    生成式摘要：模型理解全文语义后，用自己的语言重新表述核心内容，
    比抽取式摘要更连贯、更易读。

    【API 调用流程】
      1. 创建 OpenAI 客户端（base_url 指向 DeepSeek）
      2. 构造 messages 列表（system + user 两条消息）
      3. 调用 client.chat.completions.create()
      4. 从响应中取出 choices[0].message.content

    Args:
        text          : 从 PDF 提取的原始文本
        api_key       : DeepSeek API Key
        model         : 模型名称（deepseek-chat 或 deepseek-reasoner）
        language      : 摘要输出语言（中文 / 英文）
        sentence_count: 期望的摘要句数（写入 prompt 引导模型）

    Returns:
        摘要字符串，或错误信息
    """
    if not api_key or not api_key.strip():
        load_dotenv()
        api_key = os.getenv("DEEPSEEK_API_KEY")     #从环境变量中获得API Key
        if not api_key or not api_key.strip():
            return "❌ 请先输入 DeepSeek API Key。"

    if not text.strip():
        return "未能提取到有效文本内容。"

    # 文本过长时截断，并提示用户
    truncated = False
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS]
        truncated = True

    # 根据语言选择 prompt
    lang_instruction = "请用中文输出摘要。" if language == "中文" else "Please output the summary in English."

    # -------------------------------------------------------------------------
    # Prompt 设计
    # -------------------------------------------------------------------------
    # system message：定义模型角色和行为规范
    # user message  ：提供具体任务和待处理文本
    # -------------------------------------------------------------------------
    system_prompt = (
        "你是一位专业的文档分析助手，擅长提炼文章核心内容。"
        "请根据用户提供的文本，生成简洁、准确、连贯的摘要。"
        "不要添加原文中没有的信息，不要重复相同的内容。"
    )

    user_prompt = (
        f"{lang_instruction}\n"
        f"请对以下文本生成约 {sentence_count} 句话的摘要：\n\n"
        f"---\n{text}\n---"
    )

    try:
        # 创建客户端
        client = get_deepseek_client(api_key.strip())

        # 调用 Chat Completions API
        # 这与 OpenAI 的调用方式完全相同，只是 base_url 不同
        response = client.chat.completions.create(
            model=model,                # 模型名：deepseek-chat / deepseek-reasoner
            messages=[
                {"role": "system", "content": system_prompt},  # 系统角色设定
                {"role": "user",   "content": user_prompt},    # 用户请求
            ],
            temperature=0.3,    # 较低温度：输出更稳定、更忠实于原文（0~2，默认1）
            max_tokens=1024,    # 限制输出长度，避免过长响应
            stream=False,       # 非流式：等待完整响应后返回
                                # stream=True 可逐字输出，适合聊天场景
        )

        # 从响应对象中提取文本内容
        # response.choices 是候选回复列表（n=1 时只有一个）
        # .message.content 是模型生成的文本
        summary = response.choices[0].message.content.strip()

        # 附加截断提示
        if truncated:
            summary += f"\n\n⚠️ 注：原文超过 {MAX_CHARS} 字符，已截取前段进行摘要。"

        # 附加 token 用量信息（便于了解费用）
        usage = response.usage
        if usage:
            summary += (
                f"\n\n📊 Token 用量：输入 {usage.prompt_tokens}，"
                f"输出 {usage.completion_tokens}，"
                f"合计 {usage.total_tokens}"
            )

        return summary

    except Exception as e:
        error_msg = str(e)
        # 常见错误提示
        if "401" in error_msg or "authentication" in error_msg.lower():
            return "❌ API Key 无效或已过期，请检查后重试。"
        elif "429" in error_msg:
            return "❌ 请求频率超限，请稍后重试。"
        elif "insufficient_quota" in error_msg:
            return "❌ API 余额不足，请前往 platform.deepseek.com 充值。"
        else:
            return f"❌ API 调用失败：{error_msg}"


# =============================================================================
# 主处理函数（Gradio 事件处理器）
# =============================================================================

def process_pdf(
    pdf_file,
    summary_mode: str,
    # 本地算法参数
    local_method: str,
    sentence_count: int,
    # DeepSeek 参数
    api_key: str,
    ds_model: str,
    ds_language: str,
    ds_sentences: int,
    # 显示选项
    show_full_text: bool,
):
    """
    【Gradio 事件处理函数】

    参数顺序严格对应 inputs 列表中组件的顺序。
    返回值顺序严格对应 outputs 列表中组件的顺序。

    Returns:
        (info_str, summary_str, full_text_str)
    """
    if pdf_file is None:
        return "请先上传 PDF 文件。", "", ""

    try:
        pdf_path = pdf_file
        file_name = os.path.basename(pdf_path)
        file_size = os.path.getsize(pdf_path) / 1024  # KB

        # 提取 PDF 文本
        full_text, page_count = extract_text_from_pdf(pdf_path)

        if not full_text.strip():
            return (
                f"文件：{file_name}\n页数：{page_count} 页\n\n"
                "⚠️ 该 PDF 可能是扫描件或图片型 PDF，无法直接提取文本。",
                "", "",
            )

        # 根据用户选择的模式生成摘要
        if summary_mode == "🤖 DeepSeek AI（生成式）":
            summary = summarize_with_deepseek(
                full_text, api_key, ds_model, ds_language, ds_sentences
            )
        else:
            summary = summarize_local(full_text, local_method, sentence_count)

        # 构建文件信息
        info = (
            f"📄 文件名：{file_name}\n"
            f"📏 文件大小：{file_size:.1f} KB\n"
            f"📑 总页数：{page_count} 页\n"
            f"🔤 提取字符数：{len(full_text):,} 个字符\n"
            f"🧠 摘要模式：{summary_mode}"
        )

        full_text_output = full_text if show_full_text else "（已隐藏，勾选【显示完整文本】可查看）"
        return info, summary, full_text_output

    except Exception as e:
        return f"处理失败：{str(e)}", "", ""


def toggle_panels(mode: str):
    """
    根据摘要模式切换参数面板的显示/隐藏。

    【Gradio 动态显示技巧】
    返回 gr.update(visible=True/False) 可以在运行时控制组件的可见性。
    这个函数绑定到 Radio 的 .change() 事件，实现面板的动态切换。

    Returns:
        (local_panel_update, deepseek_panel_update)
    """
    is_deepseek = (mode == "🤖 DeepSeek AI（生成式）")
    return (
        gr.update(visible=not is_deepseek),  # 本地算法面板
        gr.update(visible=is_deepseek),      # DeepSeek 面板
    )


# =============================================================================
# Gradio 界面构建
# =============================================================================

with gr.Blocks(
    title="PDF 摘要提取工具",
    theme=gr.themes.Soft(),
    css="""
    .title-text    { text-align: center; margin-bottom: 8px; }
    .subtitle-text { text-align: center; color: #666; margin-bottom: 20px; }
    .api-key-box textarea { font-family: monospace; }
    """,
) as demo:

    gr.Markdown("# 📄 PDF 摘要提取工具", elem_classes="title-text")
    gr.Markdown(
        "上传 PDF 文件，支持本地算法（无需 Key）和 DeepSeek AI（生成式摘要）两种模式。",
        elem_classes="subtitle-text",
    )

    with gr.Row():

        # ── 左侧：输入与参数 ──────────────────────────────────────────────────
        with gr.Column(scale=1):

            # 文件上传
            # type="filepath" 让 Gradio 把上传的文件保存到临时目录并返回路径
            pdf_input = gr.File(
                label="📂 上传 PDF 文件",
                file_types=[".pdf"],
                type="filepath",
            )

            # 摘要模式选择
            # 用户切换时触发 toggle_panels，动态显示/隐藏对应参数面板
            summary_mode = gr.Radio(
                choices=["📊 本地算法（抽取式）", "🤖 DeepSeek AI（生成式）"],
                value="📊 本地算法（抽取式）",
                label="摘要模式",
                info="本地算法无需网络；DeepSeek AI 需要 API Key，摘要质量更高",
            )

            # ── 本地算法参数面板 ──────────────────────────────────────────────
            # gr.Group：将多个组件视觉上分组，不影响布局
            # visible=True：默认显示（与默认摘要模式对应）
            with gr.Group(visible=True) as local_panel:
                gr.Markdown("#### 本地算法参数")

                local_method = gr.Radio(
                    choices=["LSA（潜在语义分析）", "LexRank（图排序）", "Luhn（关键词频率）"],
                    value="LSA（潜在语义分析）",
                    label="算法选择",
                    info="LSA 适合学术文档；LexRank 适合新闻；Luhn 适合技术文档",
                )

                sentence_count = gr.Slider(
                    minimum=3, maximum=20, value=5, step=1,
                    label="摘要句数",
                )

            # ── DeepSeek 参数面板 ─────────────────────────────────────────────
            # visible=False：默认隐藏，切换模式后才显示
            with gr.Group(visible=False) as deepseek_panel:
                gr.Markdown("#### DeepSeek API 参数")

                api_key_input = gr.Textbox(
                    label="🔑 API Key",
                    placeholder="sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
                    type="password",    # 密码模式：输入内容显示为 ●●●●
                    info="前往 platform.deepseek.com/api_keys 申请",
                    elem_classes="api-key-box",
                    # 优先从环境变量读取，方便开发时不用每次手动输入
                    value=os.environ.get("DEEPSEEK_API_KEY", ""),

                )

                ds_model = gr.Dropdown(
                    choices=[
                        "deepseek-chat",      # 通用对话模型，速度快，费用低
                        "deepseek-reasoner",  # 推理增强模型，质量更高，费用较高
                    ],
                    value="deepseek-chat",
                    label="模型",
                    info="deepseek-chat 速度快；deepseek-reasoner 推理能力更强",
                )

                ds_language = gr.Radio(
                    choices=["中文", "英文"],
                    value="中文",
                    label="摘要语言",
                )

                ds_sentences = gr.Slider(
                    minimum=3, maximum=15, value=5, step=1,
                    label="期望摘要句数",
                    info="作为提示词传给模型，实际输出可能略有差异",
                )

            # 显示完整文本选项
            show_full = gr.Checkbox(
                label="显示完整提取文本",
                value=False,
            )

            submit_btn = gr.Button("🚀 开始提取摘要", variant="primary", size="lg")

        # ── 右侧：输出区 ──────────────────────────────────────────────────────
        with gr.Column(scale=2):
            gr.Markdown("### 📊 处理结果")

            info_output = gr.Textbox(
                label="文件信息",
                lines=6,
                interactive=False,
                placeholder="文件信息将在此显示...",
            )

            summary_output = gr.Textbox(
                label="📝 摘要内容",
                lines=12,
                interactive=False,
                placeholder="摘要将在此显示...",
            )

            full_text_output = gr.Textbox(
                label="📃 完整提取文本",
                lines=15,
                interactive=False,
                placeholder="完整文本将在此显示（需勾选上方选项）...",
            )

    gr.Markdown(
        """
        ---
        **使用说明：**
        - **本地算法**：无需网络，直接运行，适合快速预览
        - **DeepSeek AI**：需要 API Key，生成连贯的中文/英文摘要，理解能力更强

        > ⚠️ 扫描版 PDF（图片型）无法直接提取文本，需先进行 OCR 处理。
        """
    )

    # =========================================================================
    # 事件绑定
    # =========================================================================

    # 事件1：摘要模式切换 → 动态显示/隐藏参数面板
    # outputs 对应两个 gr.Group，gr.update(visible=...) 控制其可见性
    summary_mode.change(
        fn=toggle_panels,
        inputs=[summary_mode],
        outputs=[local_panel, deepseek_panel],
    )

    # 所有输入组件的列表（顺序必须与 process_pdf 参数顺序完全一致）
    all_inputs = [
        pdf_input,
        summary_mode,
        local_method,
        sentence_count,
        api_key_input,
        ds_model,
        ds_language,
        ds_sentences,
        show_full,
    ]
    all_outputs = [info_output, summary_output, full_text_output]

    # 事件2：点击按钮 → 执行摘要
    submit_btn.click(
        fn=process_pdf,
        inputs=all_inputs,
        outputs=all_outputs,
    )

    # 事件3：上传文件后自动触发（使用本地算法时体验更流畅）
    pdf_input.change(
        fn=process_pdf,
        inputs=all_inputs,
        outputs=all_outputs,
    )


# =============================================================================
# 启动服务
# =============================================================================

if __name__ == "__main__":
    # 绕过系统代理，避免 Gradio 健康检查被拦截
    os.environ["no_proxy"] = "localhost,127.0.0.1"
    os.environ["NO_PROXY"] = "localhost,127.0.0.1"

    print("=" * 50)
    print("  PDF 摘要提取工具")
    print("  访问地址：http://127.0.0.1:7860")
    print("=" * 50)


    demo.launch(
        server_name="127.0.0.1",
        server_port=None,   # None = 自动从 7860 开始向上找第一个空闲端口
        share=False,
        inbrowser=False,
    )
