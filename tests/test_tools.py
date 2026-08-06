"""Test cases for backend.tools.weater and backend.tools.calculate modules."""
import pytest

from backend.tools.weather import get_weather, WeatherResult, WeatherTool, CITY_TEMPS
from backend.tools.calc import calculate, CalcResult, CalcTool
from backend.trace import ToolError


# ============ Weather Tests ============

class TestGetWeather:
    """Tests for get_weather function."""

    def test_known_city(self):
        """Test weather query for known city."""
        result = get_weather("北京")
        assert isinstance(result, WeatherResult)
        assert result.city == "北京"
        assert result.temp_c == CITY_TEMPS["北京"]

    def test_all_known_cities(self):
        """Test all cities in CITY_TEMPS."""
        for city, temp in CITY_TEMPS.items():
            result = get_weather(city)
            assert result.city == city
            assert result.temp_c == temp

    def test_unknown_city_raises_tool_error(self):
        """Test that unknown city raises ToolError."""
        with pytest.raises(ToolError) as exc_info:
            get_weather("未知城市")
        assert "未知城市" in str(exc_info.value)
        assert exc_info.value.retryable is True
        assert exc_info.value.details == {"city": "未知城市"}


class TestWeatherResult:
    """Tests for WeatherResult dataclass."""

    def test_creation(self):
        """Test creating WeatherResult."""
        r = WeatherResult(city="上海", temp_c=32.0)
        assert r.city == "上海"
        assert r.temp_c == 32.0


class TestWeatherTool:
    """Tests for WeatherTool class."""

    def test_tool_metadata(self):
        """Test WeatherTool metadata."""
        tool = WeatherTool()
        assert tool.name == "get_weather"
        assert "城市" in tool.description or "city" in tool.description.lower()

    def test_invoke_known_city(self):
        """Test invoking WeatherTool for known city."""
        tool = WeatherTool()
        result = tool.invoke({"city": "上海"})
        assert isinstance(result, WeatherResult)
        assert result.city == "上海"

    def test_invoke_unknown_city_raises(self):
        """Test invoking WeatherTool for unknown city raises error."""
        tool = WeatherTool()
        with pytest.raises(ToolError):
            tool.invoke({"city": "未知"})


# ============ Calculate Tests ============

class TestCalculate:
    """Tests for calculate function."""

    def test_addition(self):
        """Test addition operation."""
        result = calculate(10, "+", 5)
        assert result.result == 15
        assert result.a == 10
        assert result.b == 5
        assert result.op == "+"

    def test_subtraction(self):
        """Test subtraction operation."""
        result = calculate(10, "-", 3)
        assert result.result == 7

    def test_multiplication(self):
        """Test multiplication operation."""
        result = calculate(4, "*", 6)
        assert result.result == 24

    def test_multiplication_x_alias(self):
        """Test multiplication with 'x' alias."""
        result = calculate(4, "x", 6)
        assert result.result == 24

    def test_division(self):
        """Test division operation."""
        result = calculate(10, "/", 2)
        assert result.result == 5.0

    def test_division_by_zero_raises(self):
        """Test division by zero raises non-retryable ToolError."""
        with pytest.raises(ToolError) as exc_info:
            calculate(10, "/", 0)
        assert exc_info.value.retryable is False

    def test_unsupported_op_raises(self):
        """Test unsupported operator raises error."""
        with pytest.raises(ToolError) as exc_info:
            calculate(10, "%", 3)
        assert exc_info.value.retryable is False
        assert "unsupported op" in str(exc_info.value)


class TestCalcResult:
    """Tests for CalcResult dataclass."""

    def test_creation(self):
        """Test creating CalcResult."""
        r = CalcResult(a=10, op="+", b=5, result=15)
        assert r.a == 10
        assert r.op == "+"
        assert r.b == 5
        assert r.result == 15


class TestCalcTool:
    """Tests for CalcTool class."""

    def test_tool_metadata(self):
        """Test CalcTool metadata."""
        tool = CalcTool()
        assert tool.name == "calculate"

    def test_invoke_addition(self):
        """Test invoking CalcTool for addition."""
        tool = CalcTool()
        result = tool.invoke({"a": 10, "op": "+", "b": 5})
        assert result.result == 15

    def test_invoke_subtraction(self):
        """Test invoking CalcTool for subtraction."""
        tool = CalcTool()
        result = tool.invoke({"a": 10, "op": "-", "b": 3})
        assert result.result == 7

    def test_invoke_multiplication(self):
        """Test invoking CalcTool for multiplication."""
        tool = CalcTool()
        result = tool.invoke({"a": 4, "op": "*", "b": 6})
        assert result.result == 24

    def test_invoke_division(self):
        """Test invoking CalcTool for division."""
        tool = CalcTool()
        result = tool.invoke({"a": 10, "op": "/", "b": 2})
        assert result.result == 5.0

    def test_invoke_divide_by_zero_raises(self):
        """Test division by zero raises error via CalcTool."""
        tool = CalcTool()
        with pytest.raises(ToolError) as exc_info:
            tool.invoke({"a": 10, "op": "/", "b": 0})
        assert exc_info.value.retryable is False
