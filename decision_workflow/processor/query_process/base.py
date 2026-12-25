"""
查询流程节点基类
本模块定义了查询工作流（Graph）中所有节点的统一接口规范（NodeBase）。
它通过抽象基类约束子类必须实现 process 方法，并在 __call__ 中统一
封装了节点执行前后的日志、异常捕获等通用逻辑，避免子类重复编写模板代码。
设计意图：
    - 统一入口：所有节点对外的调用入口均为 __call__，便于工作流调度器统一调用；
    - 统一日志：自动打印节点开始/结束/失败日志，方便排查流水线问题；
    - 统一异常处理：捕获异常并记录日志后原样抛出，交由上层（调度器/工作流）决定后续策略。
"""
from abc import abstractmethod, ABC
from typing import TypeVar
from decision_workflow.processor.query_process.logger import logger
# 泛型状态类型 T：
#   用于描述"输入状态 → 输出状态"的同一类型流转关系，
#   在本项目中通常具体化为 QueryGraphState 等 TypedDict 类型。
T = TypeVar("T")
class NodeBase(ABC):
    """
    查询流程节点抽象基类
    所有查询节点（检索、融合、重排、生成等）都应继承本类，
    并实现 process 方法以提供具体的业务逻辑。
    """
    # 节点名称：子类应覆盖为具有业务含义的名称（如 "retrieve"、"rerank"），
    # 主要用于日志打印与流程追踪。
    name: str = "base_node"
    def __call__(self, state: T) -> T:
        """
        节点执行入口（模板方法）
        这是节点对外的统一调用方式，封装了日志、异常处理等横切逻辑，
        而具体的业务处理则委托给子类实现的 process 方法。
        执行流程：
            1. 打印节点开始日志；
            2. 调用 self.process(state) 执行节点核心逻辑；
            3. 打印节点完成日志并返回处理后的状态；
            4. 若过程中出现异常，记录错误日志并原样抛出。
        :param state: 输入的工作流状态对象
        :return: 处理后的工作流状态对象
        :raises Exception: 节点执行过程中出现的任何异常都会被记录后重新抛出
        """
        try:
            # 1. 打印节点开始日志，便于观察流水线执行进度
            logger.info(f"--- {self.name} 开始执行 ---")
            # 2. 调用子类实现的核心逻辑处理状态
            result = self.process(state)
            # 3. 打印节点完成日志，表示该节点已顺利执行完毕
            logger.info(f"--- {self.name} 执行完成 ---")
            return result
        except Exception as e:
            # 4. 捕获异常并记录错误日志，随后原样抛出，交由上层处理
            logger.error(f"{self.name} 执行失败: {e}")
            raise
    @abstractmethod
    def process(self, state: T) -> T:
        """
        节点核心处理逻辑（由子类实现）
        该方法承载具体的业务逻辑，例如：发起检索、调用重排模型、
        组装 Prompt、调用大模型生成答案等。子类必须实现此方法。
        :param state: 输入的工作流状态对象
        :return: 更新后的工作流状态对象（通常在原状态基础上补充/修改字段）
        """
        pass