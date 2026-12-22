import json
import logging

from langgraph.constants import START, END
from langgraph.graph import StateGraph

from decision_workflow.processor.import_process.Nodes.node_entry import NodeEntry
from decision_workflow.processor.import_process.Nodes.node_pdf_to_md import NodePdfToMd
from decision_workflow.processor.import_process.Nodes.node_md_img import NodeMdImg
from decision_workflow.processor.import_process.base import setup_logging
from decision_workflow.processor.import_process.state import ImportGraphState, create_default_state
from processor.import_process.Nodes.node_chunks_embedding import NodeChunksEmbedding
from processor.import_process.Nodes.node_chunks_milvus import NodeChunksMilvus
from processor.import_process.Nodes.node_doc_split import NodeDocumentSplit
from processor.import_process.Nodes.node_item_name_recognition import NodeItemNameRecognition


def my_router(state: ImportGraphState):
    """
    根据状态选择路由，返回下一个节点的名称
    """
    if state["is_pdf_read_enabled"]:
        return "pdf"
    elif state["is_md_read_enabled"]:
        return "md"
    else:
        return "unknown"


def create_import_graph():
    """
       创建导入流程图对象
       """
    # 1、创建图对象
    graph = StateGraph(ImportGraphState)
    # 2、添加节点
    graph.add_node("node_entry", NodeEntry())
    graph.add_node("node_md_img", NodeMdImg())
    graph.add_node("node_pdf_to_md", NodePdfToMd())
    graph.add_node("node_doc_split", NodeDocumentSplit())
    graph.add_node("node_item_name_recognition", NodeItemNameRecognition())
    graph.add_node("node_chunks_embedding", NodeChunksEmbedding())
    graph.add_node("node_chunks_milvus", NodeChunksMilvus())
    # 3、添加边
    graph.add_edge(START, "node_entry")
    graph.add_conditional_edges(
        source="node_entry",
        path=my_router,
        path_map={"pdf": "node_pdf_to_md", "md": "node_md_img", "unknown": END},
    )
    graph.add_edge("node_pdf_to_md", "node_md_img")
    graph.add_edge("node_md_img", "node_doc_split")
    graph.add_edge("node_doc_split", "node_item_name_recognition")
    graph.add_edge("node_item_name_recognition", "node_chunks_embedding")
    graph.add_edge("node_chunks_embedding", "node_chunks_milvus")
    graph.add_edge("node_chunks_milvus", END)
    # 4、编译图
    return graph.compile()


if __name__ == "__main__":
    setup_logging()
    # 获取编译后的图对象
    graph = create_import_graph()
    # 初始化节点默认值
    state = create_default_state(
        import_file_path=r"D:\PythonProject\ai_decision_agent\docs\hak180产品安全手册.pdf",
        file_dir=r"D:\PythonProject\ai_decision_agent\docs"
    )
    # 运行图对象
    result = graph.invoke(state)
    # 把字典对象，格式化为json，日志输出
    logging.getLogger().info(json.dumps(result, indent=4, ensure_ascii=False))
