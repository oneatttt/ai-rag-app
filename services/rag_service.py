from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

#内存存储
store={}


def get_seesion_history(session_id:str):
    if session_id not in store:
        store[session_id]=InMemoryChatMessageHistory()
    return store[session_id]

def rag_chat_memory(query,session_id="default"):
    #1检索知识库
    docs=search_docs(query)
        # 2. 拼接上下文
    context = "\n\n".join([
        doc.page_content
        for doc in docs
    ])

    # 3. Prompt
    prompt = ChatPromptTemplate.from_template(
        """
你是一名专业AI知识库助手。

请结合历史聊天记录与知识库内容回答问题。

知识库内容：
{context}

用户问题：
{question}
"""
    )

    # 4. chain
    chain = prompt | llm
        # 5. 包装Memory
    chain_with_history = RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="question"
    )

    # 6. 调用
    response = chain_with_history.invoke(
        {
            "context": context,
            "question": query
        },
        config={
            "configurable": {
                "session_id": session_id
            }
        }
    )

    return response.content

# embedding模型
embeddings = OllamaEmbeddings(
    model="bge-m3"
)

# 初始化LLM
llm = ChatOllama(
    model="qwen3"
)

# 连接qdrant客户端
client = QdrantClient(
    host="localhost",
    port=6333,
    check_compatibility=False
)

COLLECTION_NAME = "pdf_knowledge"

# 把文档存入向量库
def save_to_qdrant(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_text(text)
    docs = []

    for chunk in chunks:
        docs.append(
            Document(
                page_content=chunk
            )
        )

    QdrantVectorStore.from_documents(
        docs,
        embeddings,
        url="http://localhost:6333",
        collection_name=COLLECTION_NAME
    )

# 搜索文档
def search_docs(query):
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings
    )
    results = vector_store.similarity_search(query, k=3)
    return results

# RAG问答函数（核心）
def rag_chat(query):
    # 1. 检索相关文档
    docs = search_docs(query)  # 修复：doce → docs

    # 2. 拼接上下文
    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    # 3. prompt模板
    prompt = ChatPromptTemplate.from_template(
        """
        你是一名专业的AI知识库助手。
        请严格基于下面提供的知识库内容回答问题。
        如果知识库中没有相关内容，请明确说明：“知识库中未找到相关内容”。

        知识库内容：
        {context}

        用户问题：
        {question}
        """
    )

    # 4. 生成chain
    chain = prompt | llm

    # 5. 调用模型
    response = chain.invoke({
        "context": context,
        "question": query
    })

    return {
        "answer": response.content,
        "docs": context
    }


def rag_chat_stream(query):

    # 1. 检索文档
    docs = search_docs(query)

    # 2. 拼接上下文
    context = "\n\n".join([
        doc.page_content
        for doc in docs
    ])

    # 3. Prompt
    prompt = f"""
你是一名专业AI知识库助手。

请严格基于知识库内容回答。

如果知识库没有相关内容，请明确说明。

知识库内容：
{context}

用户问题：
{query}
"""

    # 4. 流式输出
    for chunk in llm.stream(prompt):

        if chunk.content:
            yield chunk.content