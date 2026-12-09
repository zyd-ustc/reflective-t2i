"""Generator-agnostic, task-agnostic ReflectionPolicy with single-pass structured visual audit."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
import re
from typing import Any, Sequence

from PIL import Image

from .contracts import EditAction, ObserverBackend, PairwiseJudgeDecision, ReflectionDecision

VALID_EDIT_ACTIONS: frozenset[str] = frozenset({"none", "add", "remove", "attr", "move", "other"})

ACTION_SYNONYMS: dict[str, EditAction] = {
    "none": "none",
    "keep": "none",
    "ok": "none",
    "match": "none",
    "noop": "none",
    "no_op": "none",
    "no-op": "none",
    "satisfied": "none",
    "unchanged": "none",
    "add": "add",
    "insert": "add",
    "create": "add",
    "place": "add",
    "put": "add",
    "append": "add",
    "include": "add",
    "draw": "add",
    "count_add": "add",
    "increase": "add",
    "remove": "remove",
    "delete": "remove",
    "erase": "remove",
    "drop": "remove",
    "omit": "remove",
    "clear": "remove",
    "eliminate": "remove",
    "count_remove": "remove",
    "decrease": "remove",
    "reduce": "remove",
    "move": "move",
    "relocate": "move",
    "reposition": "move",
    "shift": "move",
    "swap": "move",
    "rearrange": "move",
    "position": "move",
    "spatial": "move",
    "align": "move",
    "attr": "attr",
    "attribute": "attr",
    "recolor": "attr",
    "color": "attr",
    "colour": "attr",
    "modify": "attr",
    "change": "attr",
    "replace": "attr",
    "edit": "attr",
    "adjust": "attr",
    "update": "attr",
    "style": "attr",
    "material": "attr",
    "size": "attr",
    "resize": "attr",
    "transform": "attr",
    "fix": "attr",
    "correct": "attr",
    "other": "other",
}

CONFIDENCE_KEYS: tuple[str, ...] = ("verdict_conf", "audit_conf", "confidence", "conf")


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
    '  "verdict_conf": <float in 0.0..1.0>\n'
    "}}\n\n"
    "Rules:\n"
    "- Keep the edit instruction concise and atomic (one concrete visual correction).\n"
    "- If the image already satisfies all constraints (even if rough/early preview), set match=true, action='none', instruction=''.\n"
    "- `verdict_conf` is your CERTAINTY in your audit verdict (output 0.9-1.0 when a prompt constraint is clearly violated OR clearly satisfied; output 0.5-0.7 ONLY if the preview is too blurry/ambiguous to judge). NEVER output image-prompt match score or partial object-match fraction (do NOT output 0.0 or 0.5 just because objects are missing or wrong)."
)

COMPACT_AUDIT_TEMPLATE = (
    "Target prompt: {prompt}\n\n"
    "Check ONLY explicit constraints stated in the target prompt (objects, exact counts, colors/attributes, relative positions). "
    "Do NOT invent unrequested details, text, or backgrounds, and do NOT nitpick rough early-preview textures.\n"
    "Return ONLY minified JSON (no extra prose) with these exact keys:\n"
    '{{"counts":{{"<obj>":<int>}},'
    '"issue":"<short discrepancy vs prompt, <=12 words; empty if match>",'
    '"match":<true|false>,'
    '"action":"<none|add|remove|attr|move|other>",'
    '"instruction":"<one specific imperative specifying WHICH object and WHERE to place/move/edit it; empty if match>",'
    '"rewrite":"<clean declarative target prompt matching the original prompt; empty if match>",'
    '"verdict_conf":<float 0..1>}}\n'
    "Rules:\n"
    "- If all prompt constraints are already satisfied (even if rough/noisy preview), set issue='', match=true, action='none', instruction='', rewrite=''.\n"
    "- Never output a no-op edit (e.g. changing X to X) or invent attributes not in the target prompt.\n"
    "- For add/move/remove/attr, explicitly anchor WHICH object and WHERE (e.g. 'Add one red apple to the right of the bowl', 'Move the dog above the bench', 'Remove the extra wine glass on the left', 'Recolor the ceramic cup on the right from blue to yellow').\n"
    "- `verdict_conf` is your CERTAINTY in your audit verdict: output 0.9-1.0 whenever a prompt mismatch is clearly visible OR when the image clearly matches; output 0.5-0.7 ONLY if the preview is too blurry/ambiguous to judge. NEVER output image-prompt match ratio or object-match fraction (for example, do NOT output 0.0 or 0.5 just because objects are missing or wrong)."
)

STATEFUL_HISTORY_BLOCK = (
    "\n\nRound-1 edit(s) already applied to produce this image:\n"
    "{history}\n"
    "First inspect the CURRENT image neutrally against the target prompt:\n"
    "1. If the image NOW satisfies all explicit constraints in the target prompt, "
    "set issue='', match=true, action='none', instruction='', rewrite=''.\n"
    "2. If a DIFFERENT defect remains, target that remaining defect directly.\n"
    "3. If the SAME defect targeted by Round-1 STILL remains, do NOT copy the Round-1 wording verbatim; "
    "instead REFINE and SPECIFY it with concrete visual details from the current image "
    "(exact empty space/landmark for placement, or exact appearance/position of the object to move/remove/recolor) "
    "so Round-2 succeeds.\n"
    "Keep `instruction` a single concise executable imperative (<= 16 words; no multi-clause lists)."
)

PAIRWISE_JUDGE_SYSTEM = (
    "You are a strict, impartial visual comparator for text-to-image generation. "
    "Given a target prompt and two candidate images (Image A and Image B), decide which image better satisfies the prompt."
)

PAIRWISE_JUDGE_TEMPLATE = (
    "Target prompt: {prompt}\n\n"
    "Compare Image A (first) and Image B (second):\n"
    "1. Primary criterion: Which image satisfies MORE explicit constraints in the target prompt "
    "(required objects, exact counts, colors/attributes, relative spatial positions)?\n"
    "2. Secondary criterion (if both satisfy the prompt equally well): Which image has cleaner, more natural "
    "visual quality (less blur, no ghosting/double objects, no harsh pasted seams or distortion)?\n"
    'Return ONLY minified JSON: {{"winner":"A"|"B","reason":"<short 5-15 word reason>"}}'
)


def _strip_think(text: str) -> str:
    return re.sub(r"<think>[\s\S]*?</think>", "", str(text or ""), flags=re.I).strip()


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    cleaned = _strip_think(raw_text)
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    candidates: list[str] = [cleaned]
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if 0 <= start < end:
        sub = cleaned[start : end + 1]
        if sub != cleaned:
            candidates.append(sub)

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
        # Repair common BPE double-brace typo right after nested `"counts":{...}},"` (e.g. Qwen3/U1.5)
        repaired = re.sub(r'("counts"\s*:\s*\{[^{}]*\})\s*\}\s*,', r"\1,", cand)
        if repaired != cand:
            try:
                obj = json.loads(repaired)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
    return None


def normalize_declared_action(raw_action: Any) -> EditAction | None:
    """Normalize canonical edit actions and common VLM synonyms (rejecting unknown strings)."""
    if not isinstance(raw_action, str):
        return None
    key = raw_action.strip().lower().replace(" ", "_")
    return ACTION_SYNONYMS.get(key)


def _extract_confidence(parsed: dict[str, Any]) -> float | None:
    """Extract verdict certainty from new/legacy confidence keys (`verdict_conf`, `audit_conf`, `confidence`, `conf`)."""
    raw_conf: Any = None
    found = False
    for key in CONFIDENCE_KEYS:
        if key in parsed:
            raw_conf = parsed[key]
            found = True
            break
    if not found or isinstance(raw_conf, bool):
        return None
    if isinstance(raw_conf, (int, float)):
        val = float(raw_conf)
    elif isinstance(raw_conf, str) and re.fullmatch(r"\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)\s*", raw_conf):
        val = float(raw_conf)
    else:
        return None
    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
        return None
    return val


def classify_action(instruction: str, declared: str | None = None) -> EditAction:
    norm = normalize_declared_action(declared) if declared else None
    if norm is not None and norm != "other":
        return norm
    low = " ".join(str(instruction or "").split()).lower()
    if not low:
        return "none"
    if low.startswith(("add ", "insert ", "place ", "put ", "create ")):
        return "add"
    if low.startswith(("remove ", "delete ", "erase ")):
        return "remove"
    if low.startswith(("move ", "relocate ", "reposition ", "swap ", "rearrange ", "shift ")):
        return "move"
    if low.startswith(("change ", "replace ", "recolor ", "make ", "modify ", "adjust ")):
        return "attr"
    return "other"


_COUNT_WORD_MAP: dict[str, int] = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

_SPATIAL_PHRASES: tuple[str, ...] = (
    "left of",
    "right of",
    "above",
    "below",
    "on top of",
    "underneath",
    "behind",
    "in front of",
)

_TEXT_HALLUCINATION_RE = re.compile(
    r"\b(?:with\s+text|text\s+on|bearing\s+text|labeled\s+with\s+text)\b",
    flags=re.I,
)

_TEXT_PROMPT_RE = re.compile(
    r"\b(?:text|word|words|letter|letters|sign|label|caption|title|logo|written|says|saying|quote|number|numbers)\b",
    flags=re.I,
)

_NON_VISUAL_META_PREFIX_RE = re.compile(
    r"^(?:provide|clarify|specify|write|give|supply|describe|ensure|make\s+sure)\b",
    flags=re.I,
)

_VISUAL_EDIT_VERB_RE = re.compile(
    r"\b(?:add|insert|place|put|draw|remove|delete|erase|move|shift|swap|reposition|relocate|"
    r"recolor|change|replace|make|paint|color|turn|resize|enlarge|shrink|rotate|flip)\b",
    flags=re.I,
)


def _extract_cardinals(text: str) -> set[int]:
    found: set[int] = set()
    low = text.lower()
    for word, val in _COUNT_WORD_MAP.items():
        if re.search(rf"\b{word}\b", low):
            found.add(val)
    for m in re.finditer(r"\b([2-9]|10)\b", low):
        found.add(int(m.group(1)))
    return found


def sanitize_target_rewrite(original_prompt: str, candidate_rewrite: str | None) -> str:
    """Fall back to `original_prompt` if a self-observer rewrite drops or corrupts explicit constraints."""
    orig = " ".join(str(original_prompt or "").split()).strip()
    cand = " ".join(str(candidate_rewrite or "").split()).strip()
    if not orig:
        return cand
    if not cand or cand.lower() == orig.lower():
        return orig
    if len(cand) < max(6, int(0.5 * len(orig))):
        return orig
    orig_low = orig.lower()
    cand_low = cand.lower()

    # Block hallucinated "with text / text on ..." injected when original prompt never mentions text
    if not _TEXT_PROMPT_RE.search(orig_low) and _TEXT_HALLUCINATION_RE.search(cand_low):
        return orig

    # Block dropped/altered explicit cardinal counts (e.g. "four books" -> "three books")
    orig_nums = _extract_cardinals(orig_low)
    if orig_nums:
        cand_nums = _extract_cardinals(cand_low)
        if not orig_nums.issubset(cand_nums):
            return orig

    # Block dropped/reversed explicit spatial relations (e.g. "left of" removed or flipped)
    for phrase in _SPATIAL_PHRASES:
        if re.search(rf"\b{re.escape(phrase)}\b", orig_low):
            if not re.search(rf"\b{re.escape(phrase)}\b", cand_low):
                return orig
    return cand


def _is_non_visual_meta_instruction(action: EditAction, instruction: str) -> bool:
    """Detect meta/prompt-feedback hallucinations (e.g. 'Provide a clear and specific prompt...')."""
    if action != "other":
        return False
    low = " ".join(str(instruction or "").split()).strip().lower()
    if not low:
        return True
    if _VISUAL_EDIT_VERB_RE.search(low):
        return False
    if _NON_VISUAL_META_PREFIX_RE.match(low) or re.search(r"\b(?:prompt|caption|description|instruction)\b", low):
        return True
    return False


def compile_concise_imperative(instruction: str) -> str:
    """Normalize an edit instruction while preserving compound clauses and decimals."""
    text = " ".join(str(instruction or "").split()).strip()
    if not text:
        return ""
    cleaned = re.sub(
        r"\s*[;,]?\s*keep\s+everything\s+else\s+unchanged\b",
        "",
        text,
        flags=re.I,
    )
    cleaned = re.sub(r"\s+([.!?])", r"\1", cleaned)
    cleaned = re.sub(r"\.\s*\.", ".", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,;:")
    if not cleaned:
        return ""
    if cleaned[-1] in ".!?":
        return cleaned
    return f"{cleaned}."


@dataclass
class ReflectionPolicyConfig:
    confidence_threshold: float = 0.75
    compact_schema: bool = True
    max_new_tokens: int = 192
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
        *,
        previous_attempts: Sequence[str] = (),
    ) -> ReflectionDecision:
        audit_tmpl = COMPACT_AUDIT_TEMPLATE if self.config.compact_schema else STRUCTURED_AUDIT_TEMPLATE
        audit_max_tok = int(self.config.max_new_tokens)
        prev_list: list[str] = []
        seen_prev: set[str] = set()
        for item in previous_attempts or ():
            clean_item = " ".join(str(item or "").split()).strip()
            if clean_item and clean_item.lower() not in seen_prev:
                seen_prev.add(clean_item.lower())
                prev_list.append(clean_item)
        user_prompt = audit_tmpl.format(prompt=original_prompt)
        if prev_list:
            history_lines = "\n".join(f"- {it}" for it in prev_list)
            user_prompt = user_prompt + STATEFUL_HISTORY_BLOCK.format(history=history_lines)
        raw_text = observer.query_image(
            preview_image,
            user_prompt,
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
                raw={"audit_raw": raw_text, "previous_attempts": prev_list},
            )

        raw_payload = {"audit": parsed, "audit_raw": raw_text, "previous_attempts": prev_list}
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

        declared_action = normalize_declared_action(parsed.get("action"))
        if declared_action is None:
            return ReflectionDecision(
                outcome="gated_noop",
                action="none",
                confidence=0.0,
                gated_by="invalid_action",
                observed_summary=obs_summary,
                raw=raw_payload,
            )

        confidence = _extract_confidence(parsed)
        if confidence is None:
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
        raw_rewrite = parsed.get("target_rewrite") or parsed.get("rewrite") or original_prompt
        target_rewrite = sanitize_target_rewrite(original_prompt, str(raw_rewrite))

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
        if _is_non_visual_meta_instruction(action, instruction):
            return ReflectionDecision(
                outcome="gated_noop",
                action="none",
                instruction="",
                target_rewrite=target_rewrite,
                confidence=confidence,
                gated_by="non_visual_instruction",
                gated_instruction=instruction,
                observed_summary=obs_summary,
                raw=raw_payload,
            )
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

    def choose_better(
        self,
        observer: ObserverBackend,
        image_a: Image.Image,
        image_b: Image.Image,
        original_prompt: str,
        *,
        round_idx: int = 1,
        max_new_tokens: int = 48,
    ) -> PairwiseJudgeDecision:
        """Zero-train pairwise comparator returning winner ('A'=keep previous, 'B'=accept candidate)."""
        raw_text = observer.query_images(
            [image_a, image_b],
            PAIRWISE_JUDGE_TEMPLATE.format(prompt=original_prompt),
            system_prompt=PAIRWISE_JUDGE_SYSTEM,
            max_new_tokens=int(max_new_tokens),
            temperature=self.config.temperature,
        )
        parsed = _extract_json_object(raw_text)
        winner = "A"
        reason = ""
        if parsed is not None:
            raw_w = str(parsed.get("winner") or "").strip().upper()
            if raw_w in ("A", "IMAGE A"):
                winner = "A"
            elif raw_w in ("B", "IMAGE B"):
                winner = "B"
            reason = " ".join(str(parsed.get("reason") or "").split()).strip()
        else:
            cleaned = _strip_think(raw_text)
            m = re.search(r'"winner"\s*:\s*"?(A|B)\b', cleaned, flags=re.I)
            if m:
                winner = m.group(1).upper()
        return PairwiseJudgeDecision(
            winner="A" if winner == "A" else "B",
            reason=reason,
            rolled_back=(winner == "A"),
            round_idx=int(round_idx),
            raw=raw_text,
        )
