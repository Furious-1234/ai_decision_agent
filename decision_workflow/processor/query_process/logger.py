"""
全局日志工具模块
本模块在导入时初始化一个基于 colorlog 的全局 logger，实现：
    - 统一日志级别（INFO）；
    - 统一日志格式（时间 + 文件:行号 + 级别 + 消息）；
    - 按日志级别着色，便于在终端中快速区分信息类型。
使用方式：
    from tool.logger import logger
    logger.info("...")
    logger.error("...")
"""
import logging
import colorlog
# 获取根 logger（logging.getLogger() 不带参数即返回 root logger）
# 这样全项目通过 from tool.logger import logger 拿到的都是同一个 logger 实例，
# 保证各处日志格式、级别、输出目标完全一致。
logger = logging.getLogger()
# 设置全局日志级别为 INFO：
#   低于 INFO 的 DEBUG 日志将被过滤，INFO 及以上（WARNING/ERROR/CRITICAL）会输出。
# logger.setLevel(logging.INFO)
logger.setLevel(logging.DEBUG)
# 创建带颜色输出的 StreamHandler（默认输出到 stderr）
handler = colorlog.StreamHandler()
# 为 handler 设置彩色格式化器
handler.setFormatter(colorlog.ColoredFormatter(
    # 日志模板：
    #   %(log_color)s   —— colorlog 注入的颜色控制符
    #   %(asctime)s     —— 日志时间
    #   %(filename)s:%(lineno)d —— 产生日志的文件名与行号，便于定位代码
    #   %(levelname)s   —— 日志级别
    #   %(message)s     —— 日志正文
    '%(log_color)s%(asctime)s - %(filename)s:%(lineno)d - %(levelname)s - %(message)s',
    # 时间格式：年-月-日 时:分:秒
    datefmt='%Y-%m-%d %H:%M:%S',
    # 不同日志级别对应的颜色映射，便于终端中一眼识别日志严重程度
    log_colors={
        'DEBUG': 'cyan',         # 调试信息：青色
        'INFO': 'green',         # 普通信息：绿色
        'WARNING': 'yellow',     # 警告信息：黄色
        'ERROR': 'red',          # 错误信息：红色
        'CRITICAL': 'bold_red',  # 严重错误：加粗红色
    }
))
# 清除 root logger 上可能已存在的 handler（如第三方库或重复 import 时添加的），
# 避免重复输出。当前保留注释，可根据实际场景开启。
# logger.handlers.clear()
# 将彩色 handler 挂载到 root logger，使其对所有使用该 logger 的模块生效
logger.addHandler(handler)
