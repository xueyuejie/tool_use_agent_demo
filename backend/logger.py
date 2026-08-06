"""
全局日志工具类
统一管理项目日志输出，默认输出到控制台
"""
import logging
import logging.handlers
import os
import sys
from typing import Optional

# 日志目录
LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'logs')

# 全局配置状态
_configured = False


def setup_logger(
    name: str = "app",
    level: str = "INFO",
    log_to_file: bool = False,
    log_file: Optional[str] = None,
) -> logging.Logger:
    """
    创建并配置 logger

    Args:
        name: logger 名称，用于模块区分
        level: 日志级别 (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_to_file: 是否同时输出到文件
        log_file: 日志文件名（如果 log_to_file=True）

    Returns:
        配置好的 logger 实例
    """
    global _configured

    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # 如果已经配置过且是根 logger，直接返回
    if _configured and name == "app":
        return logger

    # 如果 logger 已有 handler，直接返回（避免重复添加）
    if logger.handlers:
        return logger

    logger.propagate = False

    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # 控制台处理器（输出到 stderr）
    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setLevel(logger.level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 文件处理器（可选）
    if log_to_file:
        os.makedirs(LOG_DIR, exist_ok=True)
        if log_file is None:
            log_file = f"{name}.log"
        file_path = os.path.join(LOG_DIR, log_file)
        file_handler = logging.handlers.RotatingFileHandler(
            file_path,
            maxBytes=10 * 1024 * 1024,  # 10MB
            backupCount=5,
            encoding='utf-8'
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    if name == "app":
        _configured = True

    return logger


def get_logger(name: str = "app") -> logging.Logger:
    """
    获取 logger 实例（便捷方法）

    Args:
        name: logger 名称

    Returns:
        logger 实例
    """
    return setup_logger(name)


# 预定义常用 logger
def get_app_logger():
    """获取应用主 logger"""
    return setup_logger("app", level="INFO")


def get_agent_logger():
    """获取 Agent 模块 logger"""
    return setup_logger("agent", level="INFO")


def get_llm_logger():
    """获取 LLM 适配器 logger"""
    return setup_logger("llm", level="INFO")


def get_api_logger():
    """获取 API 模块 logger"""
    return setup_logger("api", level="INFO")
