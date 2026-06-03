"""Test DataFrame serialization in tool mode."""

import pandas as pd
import pytest
from lfx.base.tools.component_tool import ComponentToolkit
from lfx.custom import Component
from lfx.io import MessageTextInput, Output
from lfx.schema.dataframe import DataFrame


class DataFrameComponent(Component):
    """Test component that returns a DataFrame."""

    display_name = "DataFrame Test Component"
    description = "Returns a DataFrame for testing tool serialization"
    icon = "test"
    name = "DataFrameTest"

    inputs = [
        MessageTextInput(
            name="search_query",
            display_name="Search Query",
            tool_mode=True,
        ),
    ]

    outputs = [
        Output(
            name="get_data",
            display_name="Data",
            method="get_data",
        ),
    ]

    def get_data(self) -> DataFrame:
        """Return a DataFrame with content that would be truncated by pandas default repr."""
        # Create data with long content to trigger truncation if using pandas repr
        long_content = (
            "This is a very long piece of content that would be truncated to 50 "
            "characters by pandas default display settings"
        )
        data = [
            {
                "id": "1",
                "content": long_content,
                "score": 0.95,
            },
            {
                "id": "2",
                "content": long_content,
                "score": 0.87,
            },
        ]
        # Convert to DataFrame then back to our DataFrame schema
        df = pd.DataFrame(data)
        return DataFrame(
            data=[{"id": row["id"], "content": row["content"], "score": row["score"]} for _, row in df.iterrows()]
        )


def test_dataframe_tool_serialization():
    """Test that DataFrames are properly serialized when used as agent tools."""
    component = DataFrameComponent()
    component_toolkit = ComponentToolkit(component=component)
    tool = component_toolkit.get_tools()[0]

    # Invoke the tool
    result = tool.invoke(input={"search_query": "test query"})

    # Result should be a list of dicts, not a truncated string repr of DataFrame
    assert isinstance(result, list), f"Expected list, got {type(result)}"
    assert len(result) == 2

    # Each item should be a dict with full content (not truncated at 50 chars)
    for item in result:
        assert isinstance(item, dict)
        assert "content" in item
        # The full content should be present, not truncated
        assert "very long piece of content" in item["content"]
        # Should not contain pandas truncation marker
        assert "..." not in item["content"]
        assert item["score"] is not None


def test_dataframe_tool_result_format():
    """Test that DataFrame tool results are serialized to list of dicts."""
    component = DataFrameComponent()
    component_toolkit = ComponentToolkit(component=component)
    tool = component_toolkit.get_tools()[0]

    result = tool.invoke(input={"search_query": "test"})

    # Verify structure
    assert isinstance(result, list)
    assert all(isinstance(item, dict) for item in result)

    # Verify all expected keys are present
    expected_keys = {"id", "content", "score"}
    for item in result:
        assert set(item.keys()) == expected_keys


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
