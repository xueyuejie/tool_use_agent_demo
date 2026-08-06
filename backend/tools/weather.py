from dataclasses import dataclass
from typing import Any, Dict

from langchain_core.tools import BaseTool, create_schema_from_function

from backend.trace import ToolError

CITY_TEMPS: Dict[str, float] = {
    "上海": 32.0,
    "北京": 28.5,
    "重庆": 30.0,
}


@dataclass
class WeatherResult:
    city: str
    temp_c: float


def get_weather(city: str) -> WeatherResult:
    """根据 city 返回一个 WeatherResult。
    若 city 不在字典内，抛出可重试的 ToolError（例如 agent 可尝试修正参数）。
    """
    # 期望接收到例如 '上海' 这样的城市名；如果收到 '上海今天' 等词组，agent 可通过 reflect 修正为 '上海'
    if city in CITY_TEMPS:
        return WeatherResult(city=city, temp_c=CITY_TEMPS[city])

    raise ToolError(message=f"city '{city}' not found", retryable=True, details={"city": city})


class WeatherTool(BaseTool):
    name: str = "get_weather"
    description: str = "查询指定城市的温度。"
    args_schema: Any = create_schema_from_function("WeatherArgs", get_weather)

    def _run(self, city: str, **kwargs: Any) -> WeatherResult:
        return get_weather(city)
