# SPDX-License-Identifier: Apache-2.0
"""Tests for the unified apply_chat_template helper."""

from unittest.mock import MagicMock

import pytest

from vllm_mlx.utils.tokenizer import apply_chat_template


MESSAGES = [
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "Hi"},
]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather",
            "parameters": {"type": "object", "properties": {}},
        },
    }
]


class TestApplyChatTemplate:
    """Tests for the unified apply_chat_template function."""

    def test_all_kwargs_passed_through(self):
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.return_value = "formatted prompt"

        result = apply_chat_template(
            tokenizer, MESSAGES, tools=TOOLS, enable_thinking=True
        )

        assert result == "formatted prompt"
        tokenizer.apply_chat_template.assert_called_once_with(
            MESSAGES,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
            tools=TOOLS,
        )

    def test_drops_enable_thinking_first_keeps_tools(self):
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.side_effect = [
            TypeError("unexpected keyword argument 'enable_thinking'"),
            "formatted prompt",
        ]

        result = apply_chat_template(
            tokenizer, MESSAGES, tools=TOOLS, enable_thinking=True
        )

        assert result == "formatted prompt"
        second_call_kwargs = tokenizer.apply_chat_template.call_args_list[1][1]
        assert "tools" in second_call_kwargs
        assert "enable_thinking" not in second_call_kwargs

    def test_drops_both_optional_kwargs_progressively(self):
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.side_effect = [
            TypeError("unexpected keyword argument 'enable_thinking'"),
            TypeError("unexpected keyword argument 'tools'"),
            "formatted prompt",
        ]

        result = apply_chat_template(
            tokenizer, MESSAGES, tools=TOOLS, enable_thinking=True
        )

        assert result == "formatted prompt"
        final_kwargs = tokenizer.apply_chat_template.call_args_list[2][1]
        assert "tools" not in final_kwargs
        assert "enable_thinking" not in final_kwargs

    def test_typeerror_propagates_with_no_optional_kwargs(self):
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.side_effect = TypeError("always fails")

        with pytest.raises(TypeError, match="always fails"):
            apply_chat_template(tokenizer, MESSAGES)

    def test_non_typeerror_propagates_immediately(self):
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.side_effect = ValueError("bad template")

        with pytest.raises(ValueError, match="bad template"):
            apply_chat_template(
                tokenizer, MESSAGES, tools=TOOLS, enable_thinking=True
            )

    def test_fallback_without_apply_chat_template_method(self):
        tokenizer = object()

        result = apply_chat_template(tokenizer, MESSAGES)

        assert "system: You are helpful." in result
        assert "user: Hi" in result
        assert result.endswith("assistant:")

    @pytest.mark.parametrize(
        "tools,enable_thinking",
        [
            (None, None),      # neither provided
            (None, True),      # only enable_thinking
            ([], None),        # empty tools list (falsy)
        ],
        ids=["neither", "only-enable-thinking", "empty-tools"],
    )
    def test_optional_kwargs_only_added_when_truthy(self, tools, enable_thinking):
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.return_value = "prompt"

        apply_chat_template(tokenizer, MESSAGES, tools=tools, enable_thinking=enable_thinking)

        call_kwargs = tokenizer.apply_chat_template.call_args[1]
        if not tools:
            assert "tools" not in call_kwargs
        if enable_thinking is None:
            assert "enable_thinking" not in call_kwargs
        else:
            assert call_kwargs["enable_thinking"] == enable_thinking
