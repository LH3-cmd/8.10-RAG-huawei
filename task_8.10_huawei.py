#我们的任务是将下载在本地的华为年报
#选择一个合理的分块策略，跑通基本的rag流程
#加载文本-分块-embedding编码-prompt拼接-llm生成回答这一个完整的流程
#而embedding选择（https://huggingface.co/BAAI/bge-large-zh/tree/main）本地加载


#导入相关库
import os
# 此处修正：LangChain 1.x 已拆包，旧路径 from langchain.* 全部改为新包路径
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma                                      # 此处修正：from langchain.vectorstores → langchain_chroma
from langchain_community.document_loaders import DirectoryLoader, PDFPlumberLoader  # 此处修正：补齐 DirectoryLoader/PDFPlumberLoader，走 langchain_community
from langchain_text_splitters import RecursiveCharacterTextSplitter     # 此处修正：from langchain.text_splitter → langchain_text_splitters
from langchain_core.prompts import ChatPromptTemplate                    # 此处修正：from langchain.prompts → langchain_core.prompts
from langchain_openai import ChatOpenAI                                  # 此处修正：from langchain.llms import ChatOpenAI → langchain_openai；删除已废弃的 OpenAI
from dotenv import load_dotenv
load_dotenv()

api_key = os.getenv("API_KEY")
base_url = os.getenv("BASE_URL")
model_name = os.getenv("MODEL_NAME")


#1、加载文件+切块
def load_and_split_pdfs(docs_dir="./docs1"):
    """
    负责从指定目录加载所有 PDF 文件，并将其切分为文本块
    """
    if not os.path.exists(docs_dir):
        os.makedirs(docs_dir)
        print(f"提示: 已自动创建 '{docs_dir}' 文件夹，请将 PDF 文件放入该文件夹后重新运行。")
        return []

    print(f"▶ 正在从 [{docs_dir}] 文件夹批量加载 PDF 文件...")
    loader = DirectoryLoader(
        docs_dir,
        glob="**/*.pdf",
        loader_cls=PDFPlumberLoader
    )
    documents = loader.load()

    if not documents:
        print(f"提示: '{docs_dir}' 文件夹中没有找到 PDF 文件，请放入文件后重试。")
        return []

    print(f"✅ 成功加载文档，共提取 {len(documents)} 页内容。")

    print("▶ 正在进行文本分割...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,    # 每个文本块的最大长度
        chunk_overlap=50   # 文本块之间的重叠长度，保持上下文连贯
    )
    split_docs = text_splitter.split_documents(documents)
    print(f"✅ 文档已成功分割为 {len(split_docs)} 个文本块。")

    return split_docs


#2、加载embedding+构建向量数据库
# 此处修正：删除了原第64-65行 importlib 动态导入（importlib 未导入会崩，且会把读 ./docs1 的本地函数覆盖成读 ./docs 的版本）
def build_vector_store(split_docs, persist_directory="./chroma_db_huawei"):
    # 此处修正：题目要求本地加载，./bge-large-zh 目录已存在，改用本地路径（原 "BAAI/bge-large-zh" 会走网络下载）
    embeddings = HuggingFaceEmbeddings(
        model_name="./bge-large-zh",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )
    # 此处修正：原代码只建了空库从不写入。改用 from_documents 把分块真正写入向量库
    # 此处修正：persist_directory 换成 ./chroma_db_huawei，避免和之前 small-bge(512维) 的 ./chroma_db 混用导致维度冲突
    store = Chroma.from_documents(
        documents=split_docs,
        collection_name="huawei",
        embedding=embeddings,
        persist_directory=persist_directory
    )
    print(f"✅ 向量库构建完成，共 {store._collection.count()} 个分块。")
    return store


#3、prompt拼接+llm生成
#初始化llm大模型
llm = ChatOpenAI(
    api_key=api_key,
    base_url=base_url,
    model=model_name,        # 此处修正：ChatOpenAI 的参数是 model，不是 model_name
    temperature=0
)


def generate_answer(vectorstore, query):
    # 此处修正：补上"检索"这一步——原代码完全没用 vectorstore，不是 RAG
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    # 此处修正：BGE 原版模型查询必须加指令前缀，否则查询向量与文档向量不在同一空间，检索错乱
    # （文档向量化时不需要加，只有查询加；这是 bge-large-zh 原版的非对称特性，v1.5 已弱化）
    BGE_QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："
    docs = retriever.invoke(BGE_QUERY_INSTRUCTION + query)
    context = "\n".join(d.page_content for d in docs)

    print("\n" + "=" * 60)
    print(f"📄 检索到 {len(docs)} 个相关分块")
    print("=" * 60)

    # 此处修正：prompt 里加入 {context}，把检索到的内容喂给 LLM
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个专业的华为年报问答助手。请严格基于以下参考内容回答问题，找不到就说不知道。\n\n【参考内容】\n{context}"),
        ("human", "{query}"),
    ])
    # 此处修正：原 llm = OpenAI(...) 覆盖了上面的 ChatOpenAI 并用了废弃接口，改为直接复用全局 llm
    response = llm.invoke(prompt.format(context=context, query=query))
    return response.content


#4、测试
if __name__ == "__main__":
    docs = load_and_split_pdfs()
    if not docs:
        print("❌ 没有可用文档，请把华为年报 PDF 放入 ./docs1 后重试。")
    else:
        vectorstore = build_vector_store(docs)
        query = "董事长致辞重点是什么？"
        answer = generate_answer(vectorstore, query)
        print("\n" + "=" * 60)
        print(f"👤 提问: {query}")
        print(f"🤖 回答: {answer}")
        print("=" * 60)
