"""Data loading and formatting functions for instruction tuning.

Converts structured records (Alpaca, ShareGPT) into prompted text that the
tokenizer can process.  HuggingFace ``datasets`` handles the actual I/O.
"""

from __future__ import annotations

import json
from typing import Callable, Dict, List, Optional

from datasets import Dataset
from transformers import PreTrainedTokenizer

from ...config.schema import DataConfig


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_dataset_from_config(data_cfg: DataConfig, split: str = "train") -> Dataset:
    """Load a split from the configured file, UC table or Hub dataset.

    Kept as the instruction-tuning entry point; the loading itself is shared
    by every task (src/utils/data_sources.py).
    """
    from ...utils.data_sources import load_split

    return load_split(data_cfg, split)


# ---------------------------------------------------------------------------
# Formatting functions
# ---------------------------------------------------------------------------

def _format_alpaca(
    examples: Dict[str, List],
    data_cfg: DataConfig,
    tokenizer: PreTrainedTokenizer,
) -> List[str]:
    """Convert Alpaca-format records into chat-templated strings."""
    instructions = examples[data_cfg.instruction_column]
    inputs = examples.get(data_cfg.input_column, [None] * len(instructions))
    outputs = examples[data_cfg.output_column]

    texts = []
    for instruction, inp, output in zip(instructions, inputs, outputs):
        messages = []
        if data_cfg.system_prompt:
            messages.append({"role": "system", "content": data_cfg.system_prompt})

        user_content = instruction
        if inp:
            user_content = f"{instruction}\n\n{inp}"
        messages.append({"role": "user", "content": user_content})
        messages.append({"role": "assistant", "content": output})

        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False,
            )
        else:
            text = _fallback_chat_format(messages)

        texts.append(text)

    return texts


def _format_sharegpt(
    examples: Dict[str, List],
    data_cfg: DataConfig,
    tokenizer: PreTrainedTokenizer,
) -> List[str]:
    """Convert ShareGPT-format conversations into chat-templated strings."""
    conversations_list = examples[data_cfg.conversations_column]
    texts = []

    role_map = {"human": "user", "gpt": "assistant", "system": "system",
                "user": "user", "assistant": "assistant"}

    for conversations in conversations_list:
        if isinstance(conversations, str):
            conversations = json.loads(conversations)

        messages = []
        if data_cfg.system_prompt and not any(
            c.get("from", c.get("role", "")) == "system" for c in conversations
        ):
            messages.append({"role": "system", "content": data_cfg.system_prompt})

        for turn in conversations:
            role = turn.get("from", turn.get("role", "user"))
            content = turn.get("value", turn.get("content", ""))
            messages.append({"role": role_map.get(role, role), "content": content})

        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False,
            )
        else:
            text = _fallback_chat_format(messages)

        texts.append(text)

    return texts


def _fallback_chat_format(messages: List[Dict[str, str]]) -> str:
    """Simple fallback when the tokenizer lacks a chat template."""
    parts = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            parts.append(f"### System:\n{content}\n")
        elif role == "user":
            parts.append(f"### User:\n{content}\n")
        elif role == "assistant":
            parts.append(f"### Assistant:\n{content}\n")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------

def build_formatting_fn(
    data_cfg: DataConfig,
    tokenizer: PreTrainedTokenizer,
) -> Optional[Callable]:
    """Return a formatting function matching the configured data format.

    Returns ``None`` if no formatting is needed (e.g., pre-formatted text field).
    """
    if data_cfg.data_format == "alpaca":
        def fn(examples):
            return _format_alpaca(examples, data_cfg, tokenizer)
        return fn

    if data_cfg.data_format == "sharegpt":
        def fn(examples):
            return _format_sharegpt(examples, data_cfg, tokenizer)
        return fn

    return None


# ---------------------------------------------------------------------------
# Prompt/completion splitting (for completion-only loss)
# ---------------------------------------------------------------------------

def _split_alpaca(
    examples: Dict[str, List],
    data_cfg: DataConfig,
    tokenizer: PreTrainedTokenizer,
) -> Dict[str, List[str]]:
    """Render Alpaca records as separate prompt and completion strings.

    Keeping the two apart lets TRL mask the prompt so the loss covers only the
    assistant's response.  Training on the prompt as well teaches the model to
    reproduce its own template and wastes capacity that small models do not
    have to spare.
    """
    instructions = examples[data_cfg.instruction_column]
    inputs = examples.get(data_cfg.input_column, [None] * len(instructions))
    outputs = examples[data_cfg.output_column]

    prompts, completions = [], []
    for instruction, inp, output in zip(instructions, inputs, outputs):
        messages = []
        if data_cfg.system_prompt:
            messages.append({"role": "system", "content": data_cfg.system_prompt})

        user_content = instruction
        if inp:
            user_content = f"{instruction}\n\n{inp}"
        messages.append({"role": "user", "content": user_content})

        prompts.append(_render_prompt(messages, tokenizer))
        completions.append(output)

    return {"prompt": prompts, "completion": completions}


def _split_sharegpt(
    examples: Dict[str, List],
    data_cfg: DataConfig,
    tokenizer: PreTrainedTokenizer,
) -> Dict[str, List[str]]:
    """Render ShareGPT conversations as prompt (everything up to the final
    assistant turn) and completion (that turn)."""
    conversations_list = examples[data_cfg.conversations_column]

    prompts, completions = [], []
    for conversations in conversations_list:
        if isinstance(conversations, str):
            conversations = json.loads(conversations)

        messages = _to_messages(conversations, data_cfg)

        # Split at the last assistant turn.
        last_assistant = None
        for i in range(len(messages) - 1, -1, -1):
            if messages[i]["role"] == "assistant":
                last_assistant = i
                break

        if last_assistant is None:
            # No assistant turn to learn from; emit an empty completion so the
            # row can be filtered rather than silently training on the prompt.
            prompts.append(_render_prompt(messages, tokenizer))
            completions.append("")
            continue

        prompts.append(_render_prompt(messages[:last_assistant], tokenizer))
        completions.append(messages[last_assistant]["content"])

    return {"prompt": prompts, "completion": completions}


def _to_messages(conversations, data_cfg: DataConfig) -> List[Dict[str, str]]:
    """Normalise ShareGPT turns into role/content messages."""
    role_map = {"human": "user", "gpt": "assistant", "system": "system",
                "user": "user", "assistant": "assistant"}

    messages = []
    if data_cfg.system_prompt and not any(
        c.get("from", c.get("role", "")) == "system" for c in conversations
    ):
        messages.append({"role": "system", "content": data_cfg.system_prompt})

    for turn in conversations:
        role = turn.get("from", turn.get("role", "user"))
        content = turn.get("value", turn.get("content", ""))
        messages.append({"role": role_map.get(role, role), "content": content})

    return messages


def _render_prompt(
    messages: List[Dict[str, str]], tokenizer: PreTrainedTokenizer,
) -> str:
    """Render messages as a prompt, ending where the model should start writing."""
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
    return _fallback_chat_format(messages) + "\n### Assistant:\n"


def build_split_fn(
    data_cfg: DataConfig,
    tokenizer: PreTrainedTokenizer,
) -> Optional[Callable]:
    """Return a prompt/completion splitter for the configured data format.

    ``None`` when the format has no notion of a prompt boundary, in which case
    the caller falls back to whole-text training.
    """
    if data_cfg.data_format == "alpaca":
        return lambda examples: _split_alpaca(examples, data_cfg, tokenizer)

    if data_cfg.data_format == "sharegpt":
        return lambda examples: _split_sharegpt(examples, data_cfg, tokenizer)

    return None
