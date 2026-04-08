"""Gemma 4 (FC) handler for BFCL.

Gemma 4 ships with a *new* native tool-calling format that is incompatible with
Gemma 3 / FunctionGemma. Tool definitions and tool calls are emitted using a
custom DSL with dedicated special tokens (NOT JSON):

  Tool definitions (in system turn):
    <|tool>declaration:NAME{description:<|"|>...<|"|>,parameters:{...}}<tool|>

  Tool calls (in assistant turn):
    <|tool_call>call:NAME{key:val,key:val}<tool_call|>

  Where values are encoded by `format_argument` macro:
    string  -> <|"|>...<|"|>
    bool    -> true / false
    mapping -> {key:val,...}        (bare keys for tool_call args)
    seq     -> [val,val,...]
    other   -> literal

The chat template lives in chat_template.jinja (separate file from
tokenizer_config.json — the modern HF convention) and we delegate prompt
formatting to `tokenizer.apply_chat_template`.

Because tool-call output uses special tokens that vLLM strips by default, we
set `skip_special_tokens=False` so the OSS handler base passes that through
to the completions request and we can regex-extract the tool calls from raw
text.
"""

import json
import logging
import re
from typing import Any

from bfcl_eval.model_handler.local_inference.base_oss_handler import OSSHandler
from bfcl_eval.model_handler.utils import convert_to_function_call
from overrides import override

_logger = logging.getLogger(__name__)


# DSL constants from chat_template.jinja
GEMMA4_QUOTE = '<|"|>'
TOOL_CALL_BLOCK_RE = re.compile(
    # Function names may contain `.` (e.g. `math.factorial`) and `-`. The
    # chat template emits the BFCL function name verbatim, so we must accept
    # the same character class.
    r"<\|tool_call>call:([\w.\-]+)\{(.*?)\}<tool_call\|>",
    re.DOTALL,
)
# Quote bare object keys: matches `name:` not preceded by a word char or quote.
BARE_KEY_RE = re.compile(r'(?<![\w"])([A-Za-z_][\w\-]*)\s*:')

# Gemma 4 stop tokens. Both are EOS in config.json (`eos_token_id = [1, 106]`):
#   - 1   : `<eos>` (formal EOS)
#   - 106 : `<turn|>` (end-of-turn marker, what chat generation actually emits)
# We pass both to vLLM via `stop_token_ids` defensively, so generation halts on
# whichever appears first instead of relying on vLLM's eos handling.
GEMMA4_STOP_TOKEN_IDS = [1, 106]


def _gemma4_dsl_to_json(s: str) -> str:
    """Convert a Gemma 4 tool-call DSL value-body into a JSON string.

    The body is what appears between the outer braces of `call:NAME{...}`,
    e.g. `city:<|"|>Boston<|"|>,units:<|"|>celsius<|"|>`.
    """
    # 1. Gemma's string quote token -> JSON `"`.
    s = s.replace(GEMMA4_QUOTE, '"')
    # 2. Quote bare keys (`city:` -> `"city":`).
    s = BARE_KEY_RE.sub(r'"\1":', s)
    return s


def _parse_gemma4_tool_calls(text: str) -> list[dict]:
    """Extract `[{name, arguments}, ...]` from raw text containing
    `<|tool_call>...<tool_call|>` blocks. Returns [] when none present.

    Unparseable calls are skipped (best-effort) so a single bad emission
    does not crash the eval, but each skip is logged at WARNING level so
    regressions are visible in the eval log instead of silent zeros.
    """
    out = []
    for name, body in TOOL_CALL_BLOCK_RE.findall(text):
        body = body.strip()
        if not body:
            args: dict = {}
        else:
            try:
                args = json.loads("{" + _gemma4_dsl_to_json(body) + "}")
            except Exception as exc:
                _logger.warning(
                    "gemma4 parser failed on call:%s body=%r err=%s; skipping",
                    name, body[:120], exc,
                )
                continue
        out.append({"name": name, "arguments": args})
    return out


class Gemma4FCHandler(OSSHandler):
    """Function-calling handler for the Gemma 4 family (E2B/E4B/26B/31B)."""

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
        # Keep `<|tool_call>` etc. in the decoded text so we can parse them.
        self.skip_special_tokens = False
        # Stop on either EOS (1) or end-of-turn (106). See note above.
        self.stop_token_ids = list(GEMMA4_STOP_TOKEN_IDS)

    @override
    def _format_prompt(self, messages, function):
        """Use the model's own jinja chat template (chat_template.jinja).

        BFCL passes `function` as a list of raw function dicts:
            [{"name": ..., "description": ..., "parameters": {...}}, ...]
        Gemma 4's chat template expects OpenAI tool format, so wrap each one.
        """
        tools = [{"type": "function", "function": fn} for fn in function] if function else None
        return self.tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
        )

    @override
    def _pre_query_processing_prompting(self, test_entry: dict) -> dict:
        # FC handler with a behavior nudge.
        #
        # Gemma 4's chat_template.jinja injects tool DEFINITIONS into the
        # system turn but does NOT tell the model "you should call them" the
        # way Qwen / Granite templates do. Without that nudge, Gemma 4 falls
        # back to its default polite-assistant behavior — it asks the user
        # for clarification ("Could you tell me your location?") instead of
        # invoking the function with reasonable defaults.
        #
        # That cratered Live Relevance to 37.5% in the first eval (8/10
        # failures were the model emitting plain text rather than a tool
        # call). Other 4-8B models score 80-95% on this category.
        #
        # We prepend a short system message to enable that behavior. The
        # tool definitions are STILL emitted by the chat template — we do
        # NOT inline them here, so there's no duplication.
        return {
            "message": [
                {
                    "role": "system",
                    "content": (
                        "You are an expert at composing function calls. You are "
                        "given a user request and a set of available tools. "
                        "Whenever the request can be answered by calling one or "
                        "more of the provided tools, call them directly using "
                        "the tool-call format. If a parameter has a reasonable "
                        "default or can be inferred from context, use it instead "
                        "of asking the user — only ask for clarification when "
                        "essential information is genuinely missing. If none of "
                        "the available tools is relevant, reply in plain text "
                        "and explain why."
                    ),
                }
            ],
            "function": test_entry["function"],
        }

    @override
    def _parse_query_response_prompting(self, api_response: Any) -> dict:
        model_response = api_response.choices[0].text
        extracted_tool_calls = _parse_gemma4_tool_calls(model_response)

        if extracted_tool_calls:
            # Gemma 4's chat template requires the OpenAI-nested form
            # `{"function": {"name": ..., "arguments": ...}}` and accesses
            # `tool_call['function']['name']` strictly. Wrap each parsed call
            # so the next-turn prompt re-application succeeds.
            chat_message = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": call["name"],
                            "arguments": call["arguments"],
                        },
                    }
                    for call in extracted_tool_calls
                ],
            }
        else:
            chat_message = {
                "role": "assistant",
                "content": model_response,
            }

        return {
            "model_responses": model_response,
            "model_responses_message_for_chat_history": chat_message,
            "input_token": api_response.usage.prompt_tokens,
            "output_token": api_response.usage.completion_tokens,
        }

    @override
    def _add_assistant_message_prompting(
        self, inference_data: dict, model_response_data: dict
    ) -> dict:
        inference_data["message"].append(
            model_response_data["model_responses_message_for_chat_history"]
        )
        return inference_data

    @override
    def _add_execution_results_prompting(
        self,
        inference_data: dict,
        execution_results: list[str],
        model_response_data: dict,
    ) -> dict:
        # Gemma 4's chat template expects tool execution results inside a
        # message with `tool_responses=[{'name': ..., 'response': ...}]`,
        # NOT the OpenAI-style `{role: 'tool', content: ...}` that the base
        # OSSHandler emits. Group all responses for one assistant turn into
        # a single tool message.
        tool_responses = [
            {"name": decoded_name, "response": exec_result}
            for exec_result, decoded_name in zip(
                execution_results, model_response_data["model_responses_decoded"]
            )
        ]
        inference_data["message"].append(
            {"role": "tool", "tool_responses": tool_responses}
        )
        return inference_data

    @override
    def decode_ast(self, result, language, has_tool_call_tag):
        tool_calls = _parse_gemma4_tool_calls(result)
        if not isinstance(tool_calls, list) or any(not isinstance(c, dict) for c in tool_calls):
            raise ValueError(f"Model did not return a list of function calls: {result}")
        return [
            {call["name"]: dict(call["arguments"])}
            for call in tool_calls
        ]

    @override
    def decode_execute(self, result, has_tool_call_tag):
        tool_calls = _parse_gemma4_tool_calls(result)
        if not isinstance(tool_calls, list) or any(not isinstance(c, dict) for c in tool_calls):
            raise ValueError(f"Model did not return a list of function calls: {result}")
        decoded = [{c["name"]: c["arguments"]} for c in tool_calls]
        return convert_to_function_call(decoded)
