"""Generator-agnostic, task-agnostic ReflectionPolicy with single-pass structured visual audit."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
import re
from typing import Any

from PIL import Image

from .contracts import EditAction, ObserverBackend, ReflectionDecision

VALID_EDIT_ACTIONS: frozenset[str] = frozenset({"none", "add", "remove", "attr", "move", "other"})


STRUCTURED_AUDIT_SYSTEM = (
    "You are a strict visual auditor for text-to-image generation. "
    "Step 1: First inspect ONLY the image and enumerate every visible object with its count, "
    "color/material, and rough position. Do not hallucinate missing items. "
    "Step 2: Compare your visual inventory against the target prompt. "
    "Step 3: Output ONLY a single valid JSON object matching the requested schema. "
    "When an edit is needed, provide one clear, atomic, single-action edit instruction."
)

STRUCTURED_AUDIT_TEMPLATE = (
    "Target prompt: {prompt}\n\n"
    "Return ONLY valid JSON with these exact keys:\n"
    "{{\n"
    '  "observed_objects": [{{"name": "<noun>", "count": <int>, "attributes": "<color/material>", "location": "<rough area>"}}],\n'
    '  "missing_or_wrong": ["<short discrepancy>"],\n'
    '  "match": <true or false>,\n'
    '  "action": "<none | add | remove | attr | move | other>",\n'
    '  "instruction": "<one concise single-action edit instruction or empty string if match is true>",\n'
    '  "target_rewrite": "<clean declarative target prompt describing the desired image>",\n'
    '  "confidence": <float in 0.0..1.0>\n'
    "}}\n\n"
    "Rules:\n"
    "- Keep the edit instruction concise and atomic (one concrete visual correction).\n"
    "- If the image already satisfies all constraints (even if rough/early preview), set match=true, action='none', instruction=''."
)

COMPACT_AUDIT_TEMPLATE = (
    "Target prompt: {prompt}\n\n"
    "Return ONLY minified JSON (no extra prose) with these exact keys:\n"
    '{{"counts":{{"<obj>":<int>}},"match":<true|false>,"action":"<none|add|remove|attr|move|other>",'
    '"instruction":"<one concise single-action edit instruction; empty if match>",'
    '"rewrite":"<clean declarative target prompt describing desired image; empty if match>",'
    '"conf":<float 0..1>}}'
)


def _strip_think(text: str) -> str:
    return re.sub(r"<think>[\s\S]*?</think>", "", str(text or ""), flags=re.I).strip()


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    cleaned = _strip_think(raw_text)
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if 0 <= start < end:
        try:
            obj = json.loads(cleaned[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def classify_action(instruction: str, declared: str | None = None) -> EditAction:
    valid = {"none", "add", "remove", "attr", "move", "other"}
    if declared and declared.strip().lower() in valid and declared.strip().lower() != "other":
        return declared.strip().lower()  # type: ignore[return-value]
    low = " ".join(str(instruction or "").split()).lower()
    if not low:
        return "none"
    if low.startswith("add "):
        return "add"
    if low.startswith("remove "):
        return "remove"
    if low.startswith(("move ", "relocate ", "reposition ", "swap ", "rearrange ")):
        return "move"
    if low.startswith(("change ", "replace ", "recolor ", "make ")):
        return "attr"
    return "other"


def compile_concise_imperative(instruction: str) -> str:
    """Normalize an edit instruction into a single concise atomic sentence."""
    text = " ".join(str(instruction or "").split()).strip()
    if not text:
        return ""
    # Take the first atomic sentence and strip generic trailing preservation boilerplate.
    first_sent = re.split(r"(?<=[.!?])\s+", text, maxsplit=1)[0].strip()
    cleaned = re.sub(r"[;,.]?\s*keep\s+everything\s+else\s+unchanged\.?$", "", first_sent, flags=re.I).strip(" ,.;:")
    if not cleaned:
        return ""
    return f"{cleaned}."


@dataclass
class ReflectionPolicyConfig:
    confidence_threshold: float = 0.75
    compact_schema: bool = True
    max_new_tokens: int = 144
    temperature: float = 0.0


class ReflectionPolicy:
    """Task-agnostic single-pass observer policy with confidence gating."""

    def __init__(self, config: ReflectionPolicyConfig | None = None):
        self.config = config or ReflectionPolicyConfig()

    def reflect(
        self,
        observer: ObserverBackend,
        preview_image: Image.Image,
        original_prompt: str,
    ) -> ReflectionDecision:
        audit_tmpl = COMPACT_AUDIT_TEMPLATE if self.config.compact_schema else STRUCTURED_AUDIT_TEMPLATE
        audit_max_tok = min(int(self.config.max_new_tokens), 144) if self.config.compact_schema else int(self.config.max_new_tokens)
        raw_text = observer.query_image(
            preview_image,
            audit_tmpl.format(prompt=original_prompt),
            system_prompt=STRUCTURED_AUDIT_SYSTEM,
            max_new_tokens=audit_max_tok,
            temperature=self.config.temperature,
        )
        parsed = _extract_json_object(raw_text)
        if parsed is None:
            return ReflectionDecision(
                outcome="gated_noop",
                action="none",
                confidence=0.0,
                gated_by="failed_json_parse",
                raw={"audit_raw": raw_text},
            )

        raw_payload = {"audit": parsed, "audit_raw": raw_text}
        obs_payload = parsed.get("observed_objects") if "observed_objects" in parsed else parsed.get("counts", {})
        obs_summary = json.dumps(obs_payload, ensure_ascii=False)

        raw_match = parsed.get("match")
        if "match" not in parsed or not isinstance(raw_match, bool):
            return ReflectionDecision(
                outcome="gated_noop",
                action="none",
                confidence=0.0,
                gated_by="invalid_match",
                observed_summary=obs_summary,
                raw=raw_payload,
            )

        raw_action = parsed.get("action")
        if not isinstance(raw_action, str) or raw_action.strip().lower() not in VALID_EDIT_ACTIONS:
            return ReflectionDecision(
                outcome="gated_noop",
                action="none",
                confidence=0.0,
                gated_by="invalid_action",
                observed_summary=obs_summary,
                raw=raw_payload,
            )
        declared_action = raw_action.strip().lower()

        has_conf = ("confidence" in parsed) or ("conf" in parsed)
        raw_conf = parsed["confidence"] if "confidence" in parsed else parsed.get("conf")
        if not has_conf or isinstance(raw_conf, bool) or not isinstance(raw_conf, (int, float)):
            return ReflectionDecision(
                outcome="gated_noop",
                action="none",
                confidence=0.0,
                gated_by="invalid_confidence",
                observed_summary=obs_summary,
                raw=raw_payload,
            )
        confidence = float(raw_conf)
        if not math.isfinite(confidence) or not (0.0 <= confidence <= 1.0):
            return ReflectionDecision(
                outcome="gated_noop",
                action="none",
                confidence=0.0,
                gated_by="invalid_confidence",
                observed_summary=obs_summary,
                raw=raw_payload,
            )

        raw_instr = parsed.get("instruction")
        if raw_instr is not None and not isinstance(raw_instr, str):
            return ReflectionDecision(
                outcome="gated_noop",
                action="none",
                confidence=confidence,
                gated_by="invalid_instruction",
                observed_summary=obs_summary,
                raw=raw_payload,
            )
        instruction = " ".join((raw_instr or "").split()).strip()
        target_rewrite = " ".join(
            str(parsed.get("target_rewrite") or parsed.get("rewrite") or original_prompt).split()
        ).strip()

        if raw_match is True:
            return ReflectionDecision(
                outcome="satisfied",
                action="none",
                instruction="",
                target_rewrite=target_rewrite,
                confidence=confidence,
                observed_summary=obs_summary,
                raw=raw_payload,
            )

        if not instruction:
            return ReflectionDecision(
                outcome="gated_noop",
                action="none",
                instruction="",
                target_rewrite=target_rewrite,
                confidence=confidence,
                gated_by="missing_instruction",
                observed_summary=obs_summary,
                raw=raw_payload,
            )
        if declared_action == "none":
            return ReflectionDecision(
                outcome="gated_noop",
                action="none",
                instruction="",
                target_rewrite=target_rewrite,
                confidence=confidence,
                gated_by="contradictory_action",
                gated_instruction=instruction,
                observed_summary=obs_summary,
                raw=raw_payload,
            )

        action = classify_action(instruction, declared_action)
        decision = ReflectionDecision(
            outcome="edit",
            action=action,
            instruction=instruction,
            target_rewrite=target_rewrite,
            confidence=confidence,
            observed_summary=obs_summary,
            raw=raw_payload,
        )
        if confidence < self.config.confidence_threshold:
            return replace(
                decision,
                outcome="gated_noop",
                instruction="",
                gated_by="low_confidence",
                gated_instruction=instruction,
            )
        return decision
