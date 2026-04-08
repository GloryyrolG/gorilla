"""
Handler for Qwen3.5 family (Qwen/Qwen3.5-4B, etc).

Differences from QwenFCHandler (Qwen3):
- Output format is the qwen3_coder XML style:
    <tool_call>
    <function=NAME>
    <parameter=KEY>
    VALUE
    </parameter>
    ...
    </function>
    </tool_call>
  NOT Qwen3's `<tool_call>{"name":..., "arguments":{...}}</tool_call>` JSON.
- Architecture is multimodal (Qwen3_5ForConditionalGeneration); we feed only
  text, vLLM serves text-only inputs without the vision encoder being touched.
- Default chat template injects `<think>\n` after the assistant header — model
  starts in thinking mode by default. We keep thinking on (full model behavior).
  Set BFCL_QWEN35_DISABLE_THINKING=1 to inject `<think>\n\n</think>\n\n`
  instead, which short-circuits the reasoning block (useful when thinking
  output blows past max_tokens before the actual tool call is emitted).
- Prompt formatting uses tokenizer.apply_chat_template directly so we get the
  exact qwen3_coder system message + tools serialization without re-implementing.
  This diverges from QwenFCHandler's hand-rolled formatter; the trade-off is
  that the hybrid Qwen3.5 template is non-trivial (262k context, multimodal
  tokens, last_query_index reasoning gating) and bug-for-bug replication
  would be more brittle than delegating to the model's bundled jinja.

Parser logic mirrors vLLM's Qwen3CoderToolParser._parse_xml_function_call.
"""

import ast
import json
import os
import re
from typing import Any

from bfcl_eval.model_handler.local_inference.base_oss_handler import OSSHandler
from bfcl_eval.model_handler.utils import convert_to_function_call
from overrides import override


# Regex copied from vllm/tool_parsers/qwen3coder_tool_parser.py
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>(.*?)</tool_call>|<tool_call>(.*?)$", re.DOTALL)
_FUNCTION_BLOCK_RE = re.compile(r"<function=(.*?)</function>|<function=(.*)$", re.DOTALL)
_PARAMETER_BLOCK_RE = re.compile(
    r"<parameter=(.*?)(?:</parameter>|(?=<parameter=)|(?=</function>)|$)",
    re.DOTALL,
)


def _coerce_param_value(raw: str) -> Any:
    """Best-effort type coercion without access to the schema.

    Mirrors the fallback path in vLLM's Qwen3CoderToolParser when no schema is
    available: try ast.literal_eval, else return the raw string.
    """
    if raw.lower() == "null":
        return None
    try:
        return ast.literal_eval(raw)
    except (ValueError, SyntaxError, TypeError):
        return raw


def _parse_xml_function_call(function_call_str: str) -> dict | None:
    """Parse a single `<function=NAME>...</function>` block into a dict.

    Returns {"name": str, "arguments": dict} or None on parse failure.
    """
    end_idx = function_call_str.find(">")
    if end_idx == -1:
        return None
    name = function_call_str[:end_idx]
    body = function_call_str[end_idx + 1 :]

    args: dict[str, Any] = {}
    for raw in _PARAMETER_BLOCK_RE.findall(body):
        gt = raw.find(">")
        if gt == -1:
            continue
        pname = raw[:gt]
        pvalue = raw[gt + 1 :]
        if pvalue.startswith("\n"):
            pvalue = pvalue[1:]
        if pvalue.endswith("\n"):
            pvalue = pvalue[:-1]
        args[pname] = _coerce_param_value(pvalue)

    return {"name": name, "arguments": args}


def _extract_tool_calls(model_output: str) -> list[dict]:
    """Extract every tool call from model_output. Same flow as vLLM parser:
    find <tool_call>...</tool_call> ranges, then <function=...> within each.
    Falls back to scanning the whole output if no <tool_call> tags are present.
    """
    matched_ranges = _TOOL_CALL_BLOCK_RE.findall(model_output)
    raw_tool_calls = [m[0] if m[0] else m[1] for m in matched_ranges]
    if not raw_tool_calls:
        raw_tool_calls = [model_output]

    raw_function_calls: list[str] = []
    for tc in raw_tool_calls:
        for fmatch in _FUNCTION_BLOCK_RE.findall(tc):
            raw_function_calls.append(fmatch[0] if fmatch[0] else fmatch[1])

    parsed: list[dict] = []
    for fc in raw_function_calls:
        result = _parse_xml_function_call(fc)
        if result is not None:
            parsed.append(result)
    return parsed


class Qwen35FCHandler(OSSHandler):
    def __init__(
        self,
        model_name,
        temperature,
        registry_name,
        is_fc_model,
        dtype="bfloat16",
        **kwargs,
    ) -> None:
        super().__init__(model_name, temperature, registry_name, is_fc_model, **kwargs)
        self.model_name_huggingface = model_name

    @override
    def decode_ast(self, result, language, has_tool_call_tag):
        tool_calls = _extract_tool_calls(result)
        if not isinstance(tool_calls, list) or any(not isinstance(t, dict) for t in tool_calls):
            raise ValueError(f"Model did not return a list of function calls: {result}")
        return [{tc["name"]: dict(tc["arguments"])} for tc in tool_calls]

    @override
    def decode_execute(self, result, has_tool_call_tag):
        tool_calls = _extract_tool_calls(result)
        if not isinstance(tool_calls, list) or any(not isinstance(t, dict) for t in tool_calls):
            raise ValueError(f"Model did not return a list of function calls: {result}")
        decoded = [{tc["name"]: tc["arguments"]} for tc in tool_calls]
        return convert_to_function_call(decoded)

    @override
    def _format_prompt(self, messages, function):
        """Use the model's bundled chat_template to do the heavy lifting.

        The Qwen3.5 chat template (chat_template.jinja in the model repo)
        already injects:
          - the qwen3_coder system message + <tools> JSON when `tools=...` is passed
          - <think>\n after the assistant header (thinking mode on by default)
          - <tool_response>...</tool_response> wrapping for `role: "tool"` messages
        Replicating that by hand is error-prone for a hybrid template, so we
        delegate to apply_chat_template.

        BFCL_QWEN35_DISABLE_THINKING=1 toggles enable_thinking=False so the
        template emits an empty `<think>\\n\\n</think>\\n\\n` block at the
        assistant header. Useful when long reasoning eats the max_tokens
        budget before any tool call is produced.
        """
        # BFCL passes function as a list of OpenAI-style {"type": "function", "function": ...}
        # OR as raw {"name", "description", "parameters"}. The chat template expects
        # the OpenAI-style wrapper, so normalize.
        tools = []
        for fn in function:
            if isinstance(fn, dict) and "function" in fn and "type" in fn:
                tools.append(fn)
            else:
                tools.append({"type": "function", "function": fn})

        chat_template_kwargs = {}
        if os.environ.get("BFCL_QWEN35_DISABLE_THINKING"):
            chat_template_kwargs["enable_thinking"] = False

        return self.tokenizer.apply_chat_template(
            messages,
            tools=tools if tools else None,
            tokenize=False,
            add_generation_prompt=True,
            **chat_template_kwargs,
        )

    @override
    def _pre_query_processing_prompting(self, test_entry: dict) -> dict:
        """FC models manage their own system prompt via chat_template; skip BFCL's default."""
        functions: list = test_entry["function"]
        return {"message": [], "function": functions}

    @override
    def _parse_query_response_prompting(self, api_response: Any) -> dict:
        """Split <think>...</think> reasoning from the assistant content,
        record any tool_calls so multi-turn replay can reconstruct them in
        the chat-template's expected shape.
        """
        model_response = api_response.choices[0].text

        reasoning_content = ""
        cleaned_response = model_response
        if "</think>" in model_response:
            parts = model_response.split("</think>")
            reasoning_content = parts[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
            cleaned_response = parts[-1].lstrip("\n")

        extracted_tool_calls = _extract_tool_calls(cleaned_response)

        if extracted_tool_calls:
            chat_history_message = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": tc["arguments"],
                        },
                    }
                    for tc in extracted_tool_calls
                ],
            }
        else:
            chat_history_message = {
                "role": "assistant",
                "content": cleaned_response,
            }

        chat_history_message["reasoning_content"] = reasoning_content

        return {
            "model_responses": cleaned_response,
            "reasoning_content": reasoning_content,
            "model_responses_message_for_chat_history": chat_history_message,
            "input_token": api_response.usage.prompt_tokens,
            "output_token": api_response.usage.completion_tokens,
        }

    @override
    def _add_assistant_message_prompting(
        self, inference_data: dict, model_response_data: dict
    ) -> dict:
        inference_data["message"].append(
            model_response_data["model_responses_message_for_chat_history"],
        )
        return inference_data
