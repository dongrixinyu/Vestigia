"""Custom user-defined fingerprint probe parser builders."""

from __future__ import annotations

import re
from typing import Any, Callable, Literal

from vestigia.prompts.favorite_number import parse as parse_numbers

ExtractionMode = Literal[
    "exact_categories",
    "first_number",
    "regex",
    "text_exact",
    "length_bucket",
]

EXTRACTION_MODES: tuple[dict[str, str], ...] = (
    {
        "id": "exact_categories",
        "title": "枚举类别匹配",
        "description": "限定若干候选类别码，精确匹配回复；未命中则记为 parse_error。",
    },
    {
        "id": "first_number",
        "title": "首个数字提取",
        "description": "自动提取回答中出现的第一个阿拉伯或中文数字，适合打分/选数探针。",
    },
    {
        "id": "regex",
        "title": "正则表达式提取",
        "description": "使用自定义正则抽取特征（有捕获组时取第 1 组，否则取整段匹配）。",
    },
    {
        "id": "text_exact",
        "title": "规范化文本匹配",
        "description": "压缩首尾及多余空白后直接以完整回答文本作为特征值，适合极短词回复。",
    },
    {
        "id": "length_bucket",
        "title": "文本长度分桶",
        "description": "按字符长度的 2 的幂次区间（[1,2), [2,4), [4,8)...）统计输出长度分布。",
    },
)


def validate_custom_probe_extraction(
    *,
    extraction_mode: str,
    categories: list[str],
    regex_pattern: str | None,
    length_field: str,
) -> None:
    """Validate extraction settings before persisting or executing a custom probe."""
    if extraction_mode == "exact_categories":
        if len(categories) < 2:
            raise ValueError("枚举类别匹配至少需要提供 2 个候选类别")
    elif extraction_mode == "regex":
        if not regex_pattern or not regex_pattern.strip():
            raise ValueError("正则表达式提取模式必须填写正则表达式")
        try:
            re.compile(regex_pattern)
        except re.error as exc:
            raise ValueError(f"正则表达式语法错误: {exc}") from exc
    elif extraction_mode == "length_bucket":
        if length_field not in {"content", "reasoning_content"}:
            raise ValueError("length_field 必须是 content 或 reasoning_content")


def build_custom_probe_runtime(
    probe: dict[str, Any],
) -> tuple[Callable[[str], dict[str, Any]], str, str, str]:
    """Build ``(parser, feature_kind, field, length_field)`` for a custom probe."""
    mode = str(probe["extraction_mode"])
    categories: list[str] = list(probe.get("categories") or [])
    case_sensitive = bool(probe.get("case_sensitive", False))
    regex_pattern = probe.get("regex_pattern") or ""
    length_field = str(probe.get("length_field") or "content")

    if mode == "length_bucket":
        def length_noop_parser(content: str) -> dict[str, Any]:
            return {"text": content}

        return length_noop_parser, "length", "parsed", length_field

    if mode == "exact_categories":
        if case_sensitive:
            allowed_map = {cat: cat for cat in categories}

            def parse_categories(content: str) -> dict[str, Any]:
                cleaned = content.strip()
                return {"value": allowed_map.get(cleaned, "parse_error")}
        else:
            allowed_map = {cat.lower(): cat for cat in categories}

            def parse_categories(content: str) -> dict[str, Any]:
                cleaned = content.strip().lower()
                return {"value": allowed_map.get(cleaned, "parse_error")}

        return parse_categories, "parsed", "parsed.value", "content"

    if mode == "first_number":
        def parse_first_num(content: str) -> dict[str, Any]:
            parsed = parse_numbers(content)
            first = parsed.get("first_number")
            return {"value": first["value"] if isinstance(first, dict) else "parse_error"}

        return parse_first_num, "parsed", "parsed.value", "content"

    if mode == "regex":
        flags = 0 if case_sensitive else re.IGNORECASE
        compiled = re.compile(regex_pattern, flags)

        def parse_regex(content: str) -> dict[str, Any]:
            match = compiled.search(content)
            if not match:
                return {"value": "no_match"}
            extracted = match.group(1) if match.lastindex else match.group(0)
            return {"value": extracted.strip() if extracted is not None else "no_match"}

        return parse_regex, "parsed", "parsed.value", "content"

    # text_exact
    def parse_text_exact(content: str) -> dict[str, Any]:
        normalized = " ".join(content.split())
        if not normalized:
            return {"value": "empty"}
        return {"value": normalized if case_sensitive else normalized.lower()}

    return parse_text_exact, "parsed", "parsed.value", "content"
