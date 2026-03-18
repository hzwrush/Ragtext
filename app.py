import os
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# ==========================================
# 1. 页面配置与侧边栏设置 (前端外衣)
# ==========================================
st.set_page_config(page_title="学术论文速读助手 (RAG)", layout="wide")
st.title("📚 基于 RAG 的前沿学术论文智能助手")

with st.sidebar:
    st.header("⚙️ 配置区")
    # 这里以 DeepSeek 为例，如果你用其他模型，修改 base_url 即可
    api_key = st.text_input("请输入大模型 API Key", type="password")
    uploaded_file = st.file_uploader("请上传一篇 PDF 论文", type="pdf")

# ==========================================
# 2. 核心链路：文档解析 -> 切分 -> 向量化 (构建记忆)
# ==========================================
# 使用 st.cache_resource 缓存向量数据库，避免每次提问都重新解析 PDF
@st.cache_resource
def process_pdf_and_create_vectorstore(file_path):
    with st.spinner("正在解析 PDF 并构建本地知识库，请稍候..."):
        # 1. 加载文档
        loader = PyPDFLoader(file_path)
        docs = loader.load()

        # 2. 文本切分 (面试考点：兼顾语义与检索粒度)
        # chunk_size=1000表示每块约1000字符，overlap=100保留上下文连贯性防止公式被生硬截断
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, 
            chunk_overlap=100
        )
        splits = text_splitter.split_documents(docs)

        # 3. 本地 Embedding 模型 (把文字变向量，跑在你服务器的 CPU/GPU 上)
        # 选用 BAAI 的开源中文/多语言模型，效果极佳
        #embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-large-zh-v1.5")
        embeddings = HuggingFaceEmbeddings(model_name="./bge-model")

        # 4. 存入轻量级向量数据库 Chroma
        vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
        return vectorstore

# 如果用户上传了文件，保存到本地并处理
if uploaded_file and api_key:
    # 临时保存上传的文件
    temp_pdf_path = f"./temp_{uploaded_file.name}"
    with open(temp_pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    # 触发 RAG 核心处理流程
    vectorstore = process_pdf_and_create_vectorstore(temp_pdf_path)
    st.sidebar.success("✅ 知识库构建完成！现在可以开始提问了。")

    # ==========================================
    # 3. 问答链路：构建 Prompt -> 检索 -> LLM 生成
    # ==========================================
    # 实例化大模型 (把模型当大脑)
    # 替换前：
    # llm = ChatOpenAI(
    #     api_key=api_key, 
    #     base_url="https://api.deepseek.com", 
    #     model="deepseek-chat", 
    #     ...
    # )

    # 替换后 (智谱永久免费模型 glm-4-flash)：
    llm = ChatOpenAI(
        api_key=api_key, # 网页侧边栏里填你刚申请的智谱 API Key
        base_url="https://open.bigmodel.cn/api/paas/v4/", # 智谱的接口地址
        model="glm-4-flash", # 永久免费的模型版本！
        max_tokens=1024
    )

    # 护栏设计：严格的 System Prompt 防止幻觉
    system_prompt = (
        "你是一个严谨的学术助手。请严格根据以下【参考资料】回答用户的问题。\n"
        "如果你在【参考资料】中找不到答案，请直接回答“根据提供的文档，我无法回答该问题”，绝不能自己编造。\n"
        "如果用到原文内容，请尽量提炼核心思想。\n\n"
        "【参考资料】\n{context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    # 拼装 RAG 链 (LangChain 的核心魅力)
    from langchain_core.runnables import RunnableLambda

    # 初始化检索器
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3}) # 每次找最相关的 3 个文本块

    # 我们手写一个稳如老狗的 RAG 执行引擎，彻底抛弃 LangChain 的黑盒封装
    def custom_rag_flow(inputs: dict):
        query = inputs["input"]
        # 1. 检索最相关的文档块 (大海捞针)
        docs = retriever.invoke(query)
        # 2. 将文档块合并为纯文本格式 (整理线索)
        context_text = "\n\n".join([doc.page_content for doc in docs])
        # 3. 将文本和用户问题传入 Prompt 和大模型 (大脑思考)
        chain = prompt | llm
        answer = chain.invoke({"context": context_text, "input": query})
        # 4. 封装成字典返回（包含大模型答案和原文溯源，与原框架无缝对接）
        return {"answer": answer.content, "context": docs}

    # 用 RunnableLambda 包装，让它完全兼容后面的调用逻辑
    rag_chain = RunnableLambda(custom_rag_flow)

    # ==========================================
    # 4. 聊天交互界面 (类似微信对话框)
    # ==========================================
    # 初始化聊天历史记录
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # 展示历史消息
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # 接收用户输入
    if user_query := st.chat_input("例如：这篇论文的核心贡献是什么？用到了哪些数学公式？"):
        # 打印用户问题
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        # RAG 链进行思考和回答
        with st.chat_message("assistant"):
            with st.spinner("思考中..."):
                # 调用 RAG 链
                response = rag_chain.invoke({"input": user_query})
                answer = response["answer"]
                st.markdown(answer)
                
                # （进阶加分项）在前端展示大模型是参考了哪些原文段落回答的
                with st.expander("点击查看原文溯源"):
                    for i, doc in enumerate(response["context"]):
                        st.write(f"**来源片段 {i+1}** (第 {doc.metadata.get('page', '未知')} 页):")
                        st.text(doc.page_content)

        # 保存助手回答
        st.session_state.messages.append({"role": "assistant", "content": answer})

else:
    st.info("👈 请先在左侧输入 API Key 并上传一篇 PDF 论文。")