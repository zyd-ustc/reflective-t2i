"""Generator-agnostic, task-agnostic ReflectionPolicy with single-pass structured visual audit."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import re
from typing import Any

from PIL import Image

from .contracts import EditAction, ObserverBackend, ReflectionDecision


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
    '  "coarse_region_hint": "<coarse empty/target region hint or empty string>",\n'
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
    '"hint":"<short region or empty>","conf":<float 0..1>}}'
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


def compile_concise_imperative(
    instruction: str,
    *,
    action: str | None = None,
    coarse_region_hint: str = "",
) -> str:
    """Normalize an edit instruction into a single concise sentence uniformly across all edit types."""
    del action, coarse_region_hint
    text = " ".join(str(instruction or "").split()).strip()
    if not text:
        return ""
    # Take the first atomic sentence and strip generic trailing preservation boilerplate.
    first_sent = re.split(r"(?<=[.!?])\s+", text, maxsplit=1)[0].strip()
    cleaned = re.sub(r"[;,.]?\s*keep\s+everything\s+else\s+unchanged\.?$", "", first_sent, flags=re.I).strip(" ,.;:")
    return f"{cleaned}." if cleaned else ""


@dataclass
class ReflectionPolicyConfig:
    confidence_threshold: float = 0.75
    compact_schema: bool = False
    max_new_tokens: int = 384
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
        audit_max_tok = min(int(self.config.max_new_tokens), 128) if self.config.compact_schema else int(self.config.max_new_tokens)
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

        matched = bool(parsed.get("match", True))
        instruction = " ".join(str(parsed.get("instruction") or "").split()).strip()
        target_rewrite = " ".join(str(parsed.get("target_rewrite") or original_prompt).split()).strip()
        coarse_hint = " ".join(str(parsed.get("coarse_region_hint") or parsed.get("hint") or "").split()).strip()
        try:
            confidence = float(parsed.get("confidence", parsed.get("conf", 1.0)))
        except (TypeError, ValueError):
            confidence = 0.0
        action = classify_action(instruction, parsed.get("action"))
        obs_payload = parsed.get("observed_objects") if "observed_objects" in parsed else parsed.get("counts", {})
        obs_summary = json.dumps(obs_payload, ensure_ascii=False)

        if matched or not instruction or action == "none":
            return ReflectionDecision(
                outcome="satisfied",
                action="none",
                instruction="",
                target_rewrite=target_rewrite,
                coarse_region_hint="",
                confidence=confidence,
                observed_summary=obs_summary,
                raw={"audit": parsed, "audit_raw": raw_text},
            )

        decision = ReflectionDecision(
            outcome="edit",
            action=action,
            instruction=instruction,
            target_rewrite=target_rewrite,
            coarse_region_hint=coarse_hint,
            confidence=confidence,
            observed_summary=obs_summary,
            raw={"audit": parsed, "audit_raw": raw_text},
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
