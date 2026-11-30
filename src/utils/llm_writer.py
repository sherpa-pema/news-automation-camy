"""Standalone LLM broadcast script writer for zero-Antigravity operation.

Reads `<run_dir>/script/editor_brief.md` and writes `draft_script.json` and
`selection.json`, then runs `EditorAgent.validate_draft()` with up to 5 rounds
of surgical scene-level (or full-script fallback) self-correction on validation errors.

Supported providers (configured via environment variables or `.env`):
  - Zhipu/BigModel: ZHIPU_API_KEY (or BIGMODEL_API_KEY; model ZHIPU_MODEL, default glm-5.3-flash)
  - Gemini:         GEMINI_API_KEY (optional: GEMINI_MODEL, default gemini-2.5-flash)
  - Anthropic:      ANTHROPIC_API_KEY (optional: ANTHROPIC_MODEL, default claude-sonnet-4-5)
  - OpenAI:         OPENAI_API_KEY (optional: OPENAI_MODEL, default gpt-4o-mini)
  - Ollama:         OLLAMA_MODEL (optional: OLLAMA_URL, default http://localhost:11434)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
import os
from pathlib import Path
import re
import time
from typing import Any

from dotenv import load_dotenv
import requests

logger = logging.getLogger("editor")


def detect_configured_provider(preferred: str | None = None) -> tuple[str | None, str | None]:
    """Detects an available LLM provider and model from env/.env."""
    load_dotenv(override=False)
    pref = preferred.strip().lower() if preferred else None
    order = [pref] if pref else ["zhipu", "gemini", "anthropic", "openai", "ollama"]
    for p in order:
        if p in ("zhipu", "bigmodel") and (os.getenv("ZHIPU_API_KEY") or os.getenv("BIGMODEL_API_KEY")):
            return "zhipu", os.getenv("ZHIPU_MODEL", "glm-5.3-flash")
        if p == "gemini" and os.getenv("GEMINI_API_KEY"):
            return "gemini", os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        if p == "anthropic" and os.getenv("ANTHROPIC_API_KEY"):
            return "anthropic", os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5")
        if p == "openai" and os.getenv("OPENAI_API_KEY"):
            return "openai", os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        if p == "ollama" and os.getenv("OLLAMA_MODEL"):
            return "ollama", os.getenv("OLLAMA_MODEL")
    return None, None


def _extract_json_object(text: str) -> dict[str, Any]:
    """Extracts a JSON object from raw model output (stripping markdown fences)."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    if start != -1:
        decoder = json.JSONDecoder()
        try:
            obj, _ = decoder.raw_decode(cleaned[start:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        end = cleaned.rfind("}")
        if end != -1 and end > start:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed

    return json.loads(cleaned)


def _call_llm(provider: str, model: str, messages: list[dict[str, str]], timeout: int = 180) -> str:
    """Calls the configured LLM provider via standard HTTPS REST API with exponential backoff retries."""
    max_retries = 3
    base_backoff = 2.0
    last_err: Exception | None = None

    for attempt in range(max_retries):
        try:
            if provider == "zhipu":
                api_key = os.getenv("ZHIPU_API_KEY") or os.environ["BIGMODEL_API_KEY"]
                base_url = os.getenv("ZHIPU_BASE_URL", "https://open.bigmodel.cn/api/paas/v4").rstrip("/")
                thinking_type = os.getenv("ZHIPU_THINKING", "enabled")
                reasoning_effort = os.getenv("ZHIPU_REASONING_EFFORT", "low")
                payload: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "temperature": 0.2,
                    "max_tokens": 16384,
                    "thinking": {"type": thinking_type},
                    "reasoning_effort": reasoning_effort,
                }
                resp = requests.post(
                    f"{base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=timeout,
                )
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                    time.sleep(base_backoff * (2 ** attempt))
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(f"Zhipu API error {resp.status_code}: {resp.text}")
                data = resp.json()
                choice = data["choices"][0]
                msg = choice["message"]
                content = msg.get("content") or ""
                if isinstance(content, list):
                    content = "".join(
                        part.get("text", "") for part in content if isinstance(part, dict)
                    )
                text = str(content).strip()
                if not text:
                    raise RuntimeError(
                        f"Zhipu returned empty content (finish_reason={choice.get('finish_reason')}, "
                        f"usage={data.get('usage')})"
                    )
                return text

            if provider == "gemini":
                api_key = os.environ["GEMINI_API_KEY"]
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
                contents = []
                for msg in messages:
                    role = "user" if msg["role"] == "user" else "model"
                    contents.append({"role": role, "parts": [{"text": msg["content"]}]})
                resp = requests.post(
                    url,
                    headers={
                        "x-goog-api-key": api_key,
                        "Content-Type": "application/json",
                    },
                    json={
                        "contents": contents,
                        "generationConfig": {
                            "temperature": 0.2,
                            "responseMimeType": "application/json",
                        },
                    },
                    timeout=timeout,
                )
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                    time.sleep(base_backoff * (2 ** attempt))
                    continue
                resp.raise_for_status()
                data = resp.json()
                return data["candidates"][0]["content"]["parts"][0]["text"]

            if provider == "anthropic":
                api_key = os.environ["ANTHROPIC_API_KEY"]
                resp = requests.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={
                        "x-api-key": api_key,
                        "anthropic-version": "2023-06-01",
                        "content-type": "application/json",
                    },
                    json={
                        "model": model,
                        "max_tokens": 16384,
                        "temperature": 0.2,
                        "messages": messages,
                    },
                    timeout=timeout,
                )
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                    time.sleep(base_backoff * (2 ** attempt))
                    continue
                resp.raise_for_status()
                data = resp.json()
                return "".join(block.get("text", "") for block in data.get("content", []))

            if provider == "openai":
                api_key = os.environ["OPENAI_API_KEY"]
                base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
                resp = requests.post(
                    f"{base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": model,
                        "temperature": 0.2,
                        "response_format": {"type": "json_object"},
                        "messages": messages,
                    },
                    timeout=timeout,
                )
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                    time.sleep(base_backoff * (2 ** attempt))
                    continue
                resp.raise_for_status()
                data = resp.json()
                return data["choices"][0]["message"]["content"]

            if provider == "ollama":
                base_url = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
                resp = requests.post(
                    f"{base_url}/api/chat",
                    json={
                        "model": model,
                        "format": "json",
                        "stream": False,
                        "messages": messages,
                    },
                    timeout=timeout,
                )
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                    time.sleep(base_backoff * (2 ** attempt))
                    continue
                resp.raise_for_status()
                data = resp.json()
                return data["message"]["content"]

            raise ValueError(f"Unsupported LLM provider: {provider}")
        except (requests.RequestException, RuntimeError) as e:
            last_err = e
            if attempt < max_retries - 1:
                time.sleep(base_backoff * (2 ** attempt))
                continue
            raise

    if last_err:
        raise last_err
    raise RuntimeError("Failed to call LLM after retries")


def _load_json_if_exists(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


_EXCLUDED_SECTIONS_RE = re.compile(
    r"\n---\s*\n##\s*[56]\.\s*Excluded\s+(?:Opinion|Stale)[\s\S]*$",
    re.IGNORECASE,
)
_DETAILS_BLOCK_RE = re.compile(
    r"(\n[ \t]*\*Summary\*:[\s\S]*?)\n[ \t]*<details><summary>Click to view extracted full text</summary>[\s\S]*?</details>",
    re.IGNORECASE,
)


def _compact_brief_for_llm(brief_text: str) -> str:
    """Strips excluded sections and redundant full-text <details> blocks to cut LLM prompt tokens."""
    if not brief_text:
        return brief_text

    # 1. Remove Sections 5 & 6 (Excluded Opinion / Stale Previews) which the writer must never use
    compacted = _EXCLUDED_SECTIONS_RE.sub("", brief_text)

    # 2. Collapse redundant <details> full_text blocks whenever *Summary* already carries >= 40 chars
    def _collapse_details(match: re.Match[str]) -> str:
        summary_line = match.group(1)
        summary_body = re.sub(r"\*Summary\*:|\*\*\[NEPALI[^\]]*\]\*\*", "", summary_line).strip()
        if len(summary_body) >= 40:
            return summary_line
        # Keep a short excerpt if summary was missing/very short
        block = match.group(0)
        code_match = re.search(r"```text\s*([\s\S]*?)```", block)
        if code_match:
            excerpt_words = code_match.group(1).strip().split()[:100]
            if excerpt_words:
                return f"{summary_line}\n    *Excerpt*: {' '.join(excerpt_words)}"
        return summary_line

    compacted = _DETAILS_BLOCK_RE.sub(_collapse_details, compacted)
    return compacted.strip()


def _is_word_budget_global_error(message: str) -> bool:
    low = (message or "").lower()
    return (
        "total narration word count" in low
        or "total word count" in low
        or "total words" in low
        or "word budget" in low
        or "total estimated duration" in low
        or "estimated duration" in low
    )


def _enforce_canonical_intro_scene(draft_obj: dict[str, Any], intro_info: dict[str, Any] | None) -> None:
    """Enforces that the intro scene strictly uses the canonical, pre-warmed category template."""
    if not intro_info or not isinstance(draft_obj, dict):
        return
    scenes = draft_obj.get("scenes", [])
    if not isinstance(scenes, list) or not scenes:
        return
    for sc in scenes:
        if sc.get("id") == "intro" or sc.get("type") == "intro":
            sc["id"] = "intro"
            sc["type"] = "intro"
            if intro_info.get("headline"):
                sc["headline"] = intro_info["headline"]
            if intro_info.get("narration"):
                sc["narration"] = intro_info["narration"]
            if intro_info.get("visual_keywords"):
                sc["visual_keywords"] = list(intro_info["visual_keywords"])
            sc["category"] = None
            sc["sensitive"] = False
            sc.setdefault("source", "Nepal News Desk")
            sc["source_urls"] = []
            sc["evidence"] = []
            break


def _build_surgical_repair_prompt(
    scenes: list[dict[str, Any]],
    failing_indices: list[int],
    structured_errors: list[dict[str, Any]],
    shortlist: list[dict[str, Any]],
    budget: dict[str, Any],
    intro_info: dict[str, Any] | None = None,
) -> str:
    """Builds a targeted prompt containing only failing scene(s), their errors, matched cluster, and remaining budget."""
    locked_words = sum(
        len(scenes[i].get("narration", "").split())
        for i in range(len(scenes))
        if i not in failing_indices
    )
    global_min = int(budget.get("min_total_words", 250))
    global_max = int(budget.get("max_total_words", 380))
    rem_min = max(0, global_min - locked_words)
    rem_max = max(rem_min, global_max - locked_words)

    url_to_cluster: dict[str, dict[str, Any]] = {}
    for c in shortlist:
        for a in c.get("articles", []):
            url_to_cluster[a.get("url", "")] = c

    if budget.get("format") in ("focused", "headlines"):
        is_headlines_mode = (budget.get("format") == "headlines")
    else:
        is_headlines_mode = (
            budget.get("scene_targets", {}).get("story", {}).get("max_words", 60) <= 28
            or len(shortlist) >= 10
            or len(scenes) >= 9
        )
    narration_rule = (
        "- SINGLE-LINE HEADLINES ONLY: Story scene narration MUST be strictly ONE single sentence (10 to 25 words)."
        if is_headlines_mode
        else "- FOCUSED STORY FORMAT: Each story scene narration MUST have 2 to 3 clear spoken sentences (25 to 58 words), with evidence mapping every sentence_index (0, 1, ...) to a member source_url."
    )

    lines: list[str] = [
        "SURGICAL SCENE REPAIR: All other scenes in draft_script.json passed validation and are LOCKED.",
        "Fix ONLY the failing scene(s) below while keeping every locked scene untouched.",
        'Return a SINGLE valid JSON object (no markdown fences) with key "scenes": [...] containing ONLY the repaired scene object(s), preserving each scene\'s exact "id" and "type".',
        "",
        f"REMAINING GLOBAL WORD BUDGET across the {len(failing_indices)} failing scene(s): {rem_min} to {rem_max} total words (locked scenes already use {locked_words} words; total must stay within [{global_min}, {global_max}]).",
        "",
        "RULES REMINDER:",
        narration_rule,
        "- Narration: ZERO digits (0-9), ZERO %, $, &, /, (), [], or non-ASCII characters. Spell all numbers out.",
        "- Do NOT use blocked acronyms (e.g. NEA, NRB, NEPSE, CIAA, CIB, CAAN, NOC, KMC, TU, UML, RSP) unless expanded to full institution name.",
        "- PERMISSIBLE NUMBERS & ANTI-HALLUCINATION: Every number in narration must be grounded in the latest non-superseded source article of its matched cluster. DO NOT INVENT NUMBERS. Use qualitative terms (e.g. 'several', 'multiple', 'substantially') if exact numbers do not appear in the source text.",
        "- Never copy 8+ consecutive words from source text.",
        "- Visual keywords: 3 to 5 generic Nepal-appropriate stock terms (no blocked Western terms).",
        "- SENSITIVITY: If an error mentions 'sensitive is false' or the cluster text contains sensitive triggers (fatal, death, casualties, accident, suicide, rape, murder, arrest, etc.), you MUST set \"sensitive\": true on that scene object.",
        *(
            ["- CATEGORY SEQUENCE: Story scenes MUST follow the 6 sequential broadcast blocks: national_politics -> society_local -> culture_entertainment -> business_economics -> science_technology -> sports."]
            if is_headlines_mode
            else []
        ),
        "",
    ]

    SLOT_CATEGORIES = {
        1: "national_politics",
        2: "society_local",
        3: "culture_entertainment",
        4: "business_economics",
        5: "science_technology",
        6: "sports",
    }

    for idx in failing_indices:
        sc = scenes[idx]
        sc_id = sc.get("id", f"scene_{idx}")
        sc_type = sc.get("type", "story")
        if is_headlines_mode:
            sc_min, sc_max = (10, 25) if sc_type in ("intro", "outro") else (10, 25)
        else:
            sc_min, sc_max = (10, 25) if sc_type == "intro" else ((15, 38) if sc_type == "outro" else (25, 58))
        if len(failing_indices) == 1:
            adj_min = max(sc_min, rem_min)
            adj_max = min(sc_max, rem_max)
            if adj_min <= adj_max:
                sc_min, sc_max = adj_min, adj_max

        sc_errs = [
            e.get("message", "")
            for e in structured_errors
            if e.get("scene_index") == idx
        ]

        # Resolve matched cluster
        matched_cluster = None
        for u in sc.get("source_urls", []):
            if u in url_to_cluster:
                matched_cluster = url_to_cluster[u]
                break
        if matched_cluster is None:
            for ev in sc.get("evidence", []):
                u = ev.get("source_url", "")
                if u in url_to_cluster:
                    matched_cluster = url_to_cluster[u]
                    break

        lines.append(f"=== FAILING SCENE index={idx}, id='{sc_id}', type='{sc_type}' ===")
        if (sc_type == "intro" or sc_id == "intro") and intro_info:
            lines.append(f"CATEGORY INTRO DIRECTIVE: {intro_info.get('prompt_instruction', '')}")
            lines.append(f"TARGET EVERGREEN INTRO: \"{intro_info.get('narration', '')}\"")
        elif sc.get("category"):
            lines.append(f"Category: '{sc.get('category')}'")
        elif is_headlines_mode and idx in SLOT_CATEGORIES:
            lines.append(f"Designated Broadcast Slot: '{SLOT_CATEGORIES[idx]}' (category MUST be '{SLOT_CATEGORIES[idx]}')")
        lines.append(f"Allowed word count for this scene: {sc_min}-{sc_max} words (currently {len(sc.get('narration', '').split())} words).")
        lines.append("Validation errors to fix:")
        for err in sc_errs:
            lines.append(f"  - {err}")
            if "sensitive is false" in err.lower():
                lines.append('    -> ACTION REQUIRED: You MUST set "sensitive": true on this scene object!')
        lines.append("Current scene JSON:")
        lines.append(json.dumps(sc, indent=2, ensure_ascii=False))

        if matched_cluster:
            lines.append(f"Matched cluster ({matched_cluster.get('cluster_id')}): {matched_cluster.get('primary_title')}")
            lines.append(f"Cluster URLs: {json.dumps(matched_cluster.get('urls', []))}")
            if matched_cluster.get("synthesis_notes"):
                lines.append(f"  * SYNTHESIS DIRECTIVE: {matched_cluster['synthesis_notes']}")
            if matched_cluster.get("conflicting_figures_resolution"):
                lines.append(f"  * CONFLICT RESOLUTION: {matched_cluster['conflicting_figures_resolution']}")
            for art in matched_cluster.get("articles", []):
                sup_note = " [OLDER UPDATE — DO NOT USE FOR NUMBERS]" if art.get("superseded") else ""
                lines.append(f"  * [{art.get('source')}] {art.get('title')} ({art.get('url')}){sup_note}")
                art_body = (art.get("full_text") or art.get("text_summary") or "").strip()
                art_words = art_body.split()
                if len(art_words) > 160:
                    art_body = " ".join(art_words[:160]) + " ... [TRUNCATED]"
                lines.append(f"    {art_body}")
        lines.append("")

    return "\n".join(lines)


def _extract_repaired_scenes(parsed: dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(parsed.get("scenes"), list):
        return [s for s in parsed["scenes"] if isinstance(s, dict)]
    ds = parsed.get("draft_script")
    if isinstance(ds, dict) and isinstance(ds.get("scenes"), list):
        return [s for s in ds["scenes"] if isinstance(s, dict)]
    if isinstance(parsed.get("repaired_scenes"), list):
        return [s for s in parsed["repaired_scenes"] if isinstance(s, dict)]
    if "id" in parsed and "narration" in parsed:
        return [parsed]
    return []


def _load_broadcast_sequence_rules() -> list[tuple[int, str, str, set[str]]]:
    """Loads broadcast category sequence rules from config/editor.yaml or fallback."""
    import yaml

    cfg_path = Path("config/editor.yaml")
    broadcast_seq_cfg = None
    if cfg_path.exists():
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                y = yaml.safe_load(f) or {}
                broadcast_seq_cfg = y.get("broadcast_sequence")
        except Exception:
            broadcast_seq_cfg = None

    if broadcast_seq_cfg and isinstance(broadcast_seq_cfg, list):
        rules = []
        for idx, entry in enumerate(broadcast_seq_cfg, 1):
            s_id = entry.get("id", f"scene_{idx:02d}")
            s_cat = entry.get("category", "")
            s_aliases = set(entry.get("aliases", [s_cat])) | {s_cat}
            rules.append((idx, s_id, s_cat, s_aliases))
        return rules

    return [
        (1, "scene_01", "national_politics", {"national_politics", "politics", "political", "government", "parliament"}),
        (2, "scene_02", "society_local", {"society_local", "society", "social", "local", "education", "health", "transport", "disaster", "crime", "weather", "climate", "environment", "international", "world"}),
        (3, "scene_03", "culture_entertainment", {"culture_entertainment", "culture", "cultural", "entertainment", "heritage", "festival", "arts", "tourism"}),
        (4, "scene_04", "business_economics", {"business_economics", "economy", "economic", "business", "market", "finance", "trade"}),
        (5, "scene_05", "science_technology", {"science_technology", "technology", "tech", "science", "digital", "telecom", "cyber"}),
        (6, "scene_06", "sports", {"sports", "sport", "cricket", "football", "athletics"}),
    ]


def _apply_deterministic_pre_patches(
    draft_obj: dict[str, Any],
    rep: dict[str, Any],
    intro_info: dict[str, Any] | None = None,
    shortlist: list[dict[str, Any]] | None = None,
) -> bool:
    """Applies deterministic, zero-latency Python fixes to common LLM formatting mistakes."""
    from src.utils.editor_validator import split_sentences

    scenes = draft_obj.get("scenes") or []
    if not scenes:
        return False

    patched = False
    structured_errors = rep.get("structured_errors") or []
    error_by_idx: dict[int, list[str]] = {}
    for err in structured_errors:
        idx = err.get("scene_index")
        if idx is not None:
            error_by_idx.setdefault(int(idx), []).append(str(err.get("message", "")).lower())

    shortlist_urls: set[str] = set()
    if shortlist and isinstance(shortlist, list):
        for c in shortlist:
            if isinstance(c, dict):
                for u in c.get("urls") or []:
                    if u:
                        shortlist_urls.add(u)
                for a in c.get("articles") or []:
                    if isinstance(a, dict) and a.get("url"):
                        shortlist_urls.add(a["url"])

    # 1. Stable-sort story scenes by the broadcast category sequence defined in config/editor.yaml
    rules = _load_broadcast_sequence_rules()

    def get_cat_rank(sc: dict[str, Any]) -> int:
        cat_val = (sc.get("category") or "").strip().lower()
        for idx, _, s_cat, s_aliases in rules:
            if cat_val == s_cat or cat_val in s_aliases:
                return idx
        return 999

    intro_scenes = [sc for sc in scenes if sc.get("type") == "intro" or sc.get("id") == "intro"]
    outro_scenes = [sc for sc in scenes if sc.get("type") == "outro" or sc.get("id") == "outro"]
    story_scenes = [sc for sc in scenes if sc not in intro_scenes and sc not in outro_scenes]

    sorted_story = sorted(story_scenes, key=get_cat_rank)
    if [id(s) for s in sorted_story] != [id(s) for s in story_scenes]:
        patched = True
        story_scenes = sorted_story
        # Re-number story scene IDs cleanly (scene_01, scene_02, ...)
        for idx, sc in enumerate(story_scenes, start=1):
            clean_id = f"scene_{idx:02d}"
            sc["id"] = clean_id

    scenes = intro_scenes + story_scenes + outro_scenes
    draft_obj["scenes"] = scenes

    for i, sc in enumerate(scenes):
        sc_type = sc.get("type") or ("intro" if sc.get("id") == "intro" else ("outro" if sc.get("id") == "outro" else "story"))
        err_msgs = error_by_idx.get(i, [])

        # 2. Trailing period on headline
        hl = sc.get("headline", "")
        if hl.endswith("."):
            sc["headline"] = hl.rstrip(".")
            patched = True

        # 3. Intro/Outro category and evidence hygiene
        if sc_type in ("intro", "outro"):
            if sc.get("category") is not None:
                sc["category"] = None
                patched = True
            if sc.get("evidence"):
                sc["evidence"] = []
                patched = True

        # 4. Intro passive greetings
        if sc_type == "intro" and intro_info:
            has_greeting_err = any("passive greetings" in m for m in err_msgs)
            if has_greeting_err:
                sc["narration"] = intro_info.get("narration", sc["narration"])
                if sc.get("spoken_text"):
                    sc["spoken_text"] = None
                patched = True

        # 5. Sensitive flag missing
        if any("sensitive is false" in m for m in err_msgs):
            if not sc.get("sensitive", False):
                sc["sensitive"] = True
                patched = True

        # 6. visual_keywords: if more than 5, deterministically slice to 5
        vk = sc.get("visual_keywords")
        if isinstance(vk, list) and len(vk) > 5:
            sc["visual_keywords"] = vk[:5]
            patched = True

        # 7. Single-line headlines evidence sync:
        # If story scene has valid source_urls matching a shortlisted cluster but is missing evidence for sentence_index 0,
        # populate evidence = [{"sentence_index": 0, "source_url": chosen_url}]
        if sc_type == "story":
            src_urls = sc.get("source_urls")
            if isinstance(src_urls, list) and src_urls:
                ev_list = sc.get("evidence")
                has_ev_0 = isinstance(ev_list, list) and any(
                    isinstance(e, dict) and e.get("sentence_index") == 0 and e.get("source_url")
                    for e in ev_list
                )
                if not has_ev_0:
                    chosen_url = None
                    if shortlist_urls:
                        chosen_url = next((u for u in src_urls if u in shortlist_urls), None)
                    if not chosen_url:
                        chosen_url = src_urls[0]
                    sc["evidence"] = [{"sentence_index": 0, "source_url": chosen_url}]
                    patched = True

        # 8. Multi-sentence story narration in single-line headlines mode
        if sc_type == "story" and any("strictly 1 sentence" in m for m in err_msgs):
            narr = sc.get("narration", "")
            sents = split_sentences(narr)
            if len(sents) > 1:
                lead = sents[0].strip()
                lead_words = len(lead.split())
                if 10 <= lead_words <= 28:
                    sc["narration"] = lead
                    if sc.get("spoken_text"):
                        sp_sents = split_sentences(sc["spoken_text"])
                        sc["spoken_text"] = sp_sents[0].strip() if sp_sents else None
                    ev = [e for e in sc.get("evidence", []) if e.get("sentence_index") == 0]
                    if not ev and sc.get("source_urls"):
                        chosen_url = (
                            next((u for u in sc["source_urls"] if u in shortlist_urls), None)
                            if shortlist_urls
                            else sc["source_urls"][0]
                        ) or sc["source_urls"][0]
                        ev = [{"sentence_index": 0, "source_url": chosen_url}]
                    sc["evidence"] = ev
                    patched = True

    return patched


def _check_cluster_diversity(scenes_list: list[dict[str, Any]], shortlist: list[dict[str, Any]]) -> bool:
    """Verifies that each story scene originates from a distinct shortlisted cluster."""
    story_scenes = [sc for sc in scenes_list if sc.get("type", "story") == "story" and sc.get("id") not in ("intro", "outro")]
    story_count = len(story_scenes)
    if len(shortlist) >= 5 and story_count >= 2:
        url_to_cid = {
            a.get("url", ""): c.get("cluster_id")
            for c in shortlist
            for a in c.get("articles", [])
            if isinstance(a, dict)
        }
        story_cids: list[str] = []
        for sc in story_scenes:
            cid = next((url_to_cid[u] for u in sc.get("source_urls", []) if u in url_to_cid), None)
            if cid:
                story_cids.append(cid)
        if len(story_cids) == story_count and len(set(story_cids)) < story_count:
            return False
    return True


def _assess_surgical_repair(
    current_draft_obj: dict[str, Any],
    rep: dict[str, Any],
    shortlist: list[dict[str, Any]],
    budget: dict[str, Any],
    intro_info: dict[str, Any] | None,
) -> tuple[bool, list[int], list[dict[str, Any]], list[dict[str, str]]]:
    """Evaluates whether current errors can be fixed surgically.

    Returns:
        (can_surgical, failing_indices, structured_errors, repair_messages)
    """
    scenes_list = current_draft_obj.get("scenes") or []
    structured_errors = list(rep.get("structured_errors") or [])
    global_errors = [e for e in structured_errors if e.get("scene_index") is None]
    non_budget_global_errors = [
        e for e in global_errors if not _is_word_budget_global_error(str(e.get("message", "")))
    ]
    budget_only_global = bool(global_errors) and not non_budget_global_errors
    failing_indices = sorted(
        {int(e["scene_index"]) for e in structured_errors if e.get("scene_index") is not None}
    )

    if budget_only_global and not failing_indices and scenes_list:
        total_w = int((rep.get("metrics") or {}).get("total_words") or sum(len(s.get("narration", "").split()) for s in scenes_list))
        g_min = int(budget.get("min_total_words", 250))
        g_max = int(budget.get("max_total_words", 380))
        dur_range = budget.get("duration_range_sec") or [
            budget.get("min_duration_sec", 120.0),
            budget.get("max_duration_sec", 180.0),
        ]
        min_dur = float(dur_range[0])
        max_dur = float(dur_range[1])
        if budget.get("format") in ("focused", "headlines"):
            is_headlines = (budget.get("format") == "headlines")
        else:
            is_headlines = not (0 < len(shortlist) < 8)
        if is_headlines and len(scenes_list) < 20:
            min_dur = min_dur * (len(scenes_list) / 20.0)
        total_est_dur = float((rep.get("metrics") or {}).get("total_est_duration_sec", 0.0))

        story_wcs = [
            (len(sc.get("narration", "").split()), i)
            for i, sc in enumerate(scenes_list)
            if sc.get("type", "story") == "story" and sc.get("id") not in ("intro", "outro")
        ]
        if story_wcs:
            if total_w > g_max or (total_est_dur > 0 and total_est_dur > max_dur + 5.0):
                story_wcs.sort(reverse=True)
                picked = [i for _, i in story_wcs[:3]]
                adj_msg = f"Global budget exceeded (words: {total_w}/{g_max}, duration: {total_est_dur:.1f}s/{max_dur + 5.0:.1f}s); tighten this scene slightly while preserving facts."
            elif total_w < g_min or (total_est_dur > 0 and total_est_dur < min_dur - 5.0):
                story_wcs.sort()
                picked = [i for _, i in story_wcs[:3]]
                adj_msg = f"Global budget below minimum (words: {total_w}/{g_min}, duration: {total_est_dur:.1f}s/{min_dur - 5.0:.1f}s); expand this scene slightly within its single-sentence limit."
            else:
                story_wcs.sort(reverse=True)
                picked = [i for _, i in story_wcs[:3]]
                adj_msg = "Adjust this scene slightly to satisfy global word/duration budget constraints."
            failing_indices = sorted(picked)
            structured_errors = list(structured_errors) + [
                {"scene_index": idx, "scene_id": scenes_list[idx].get("id"), "message": adj_msg}
                for idx in failing_indices
            ]

    diversity_ok = _check_cluster_diversity(scenes_list, shortlist)

    can_surgical = (
        len(scenes_list) >= 3
        and not non_budget_global_errors
        and diversity_ok
        and 0 < len(failing_indices) < len(scenes_list)
    )

    if can_surgical:
        repair_prompt = _build_surgical_repair_prompt(
            scenes=scenes_list,
            failing_indices=failing_indices,
            structured_errors=structured_errors,
            shortlist=shortlist,
            budget=budget,
            intro_info=intro_info,
        )
        return True, failing_indices, structured_errors, [{"role": "user", "content": repair_prompt}]

    return False, failing_indices, structured_errors, []


def _is_cluster_sensitive(cluster: dict[str, Any], cfg: dict[str, Any] | None = None) -> bool:
    """Pre-computes sensitive: True in Python for any cluster matching sensitive triggers."""
    if cfg is None:
        cfg_path = Path("config/editor.yaml")
        if cfg_path.exists():
            try:
                import yaml
                with open(cfg_path, "r", encoding="utf-8") as f:
                    cfg = yaml.safe_load(f) or {}
            except Exception:
                cfg = {}
        else:
            cfg = {}

    triggers = cfg.get("sensitive_triggers", [])
    exclusions = cfg.get("sensitive_exclusions", [])
    text_parts = [cluster.get("primary_title", "")]
    for a in cluster.get("articles", []):
        if isinstance(a, dict):
            text_parts.append(a.get("title", ""))
            text_parts.append(a.get("full_text", ""))
            text_parts.append(a.get("text_summary", ""))
    comb = " ".join(text_parts).lower()
    for excl in exclusions:
        if excl and excl.lower() in comb:
            comb = comb.replace(excl.lower(), " ")
    for trig in triggers:
        if not trig:
            continue
        pattern = rf"\b{re.escape(trig.lower())}\b"
        if re.search(pattern, comb):
            return True
    return False


def _group_and_select_clusters(
    shortlist: list[dict[str, Any]],
    rules: list[tuple[int, str, str, set[str]]],
    min_stories: int,
    max_stories: int,
) -> list[tuple[str, list[dict[str, Any]]]]:
    """Groups shortlisted clusters into the 6 ordered broadcast categories and selects up to max_stories."""
    by_category: dict[str, list[dict[str, Any]]] = {rule[2]: [] for rule in rules}
    alias_to_cat: dict[str, str] = {}
    for _, _, s_cat, s_aliases in rules:
        for alias in s_aliases:
            alias_to_cat[alias.lower()] = s_cat

    for c in shortlist:
        c_cat = (c.get("category_guess") or "").strip().lower()
        target_cat = alias_to_cat.get(c_cat)
        if not target_cat:
            for a in c.get("articles", []):
                if isinstance(a, dict):
                    hint = (a.get("category_hint") or "").strip().lower()
                    if hint in alias_to_cat:
                        target_cat = alias_to_cat[hint]
                        break
        if not target_cat:
            target_cat = "society_local"
        by_category[target_cat].append(c)

    for cat in by_category:
        by_category[cat].sort(key=lambda x: float(x.get("editorial_priority") or 0.0), reverse=True)

    selected_by_category: dict[str, list[dict[str, Any]]] = {rule[2]: [] for rule in rules}
    total_selected = 0
    cap_per_cat = 4
    for rule in rules:
        cat = rule[2]
        available = by_category[cat]
        take = available[:cap_per_cat]
        selected_by_category[cat].extend(take)
        total_selected += len(take)

    if total_selected < max_stories:
        remaining: list[tuple[float, str, dict[str, Any]]] = []
        for cat, clusters in by_category.items():
            for c in clusters[cap_per_cat:]:
                prio = float(c.get("editorial_priority") or 0.0)
                remaining.append((prio, cat, c))
        remaining.sort(key=lambda x: x[0], reverse=True)
        for _, cat, c in remaining:
            if total_selected >= max_stories:
                break
            selected_by_category[cat].append(c)
            total_selected += 1

    result = []
    for rule in rules:
        cat = rule[2]
        if selected_by_category[cat]:
            result.append((cat, selected_by_category[cat]))
    return result


def _build_category_prompt(category_name: str, clusters: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Builds a compact prompt for a single category block."""
    cluster_prompts = []
    for idx, c in enumerate(clusters, 1):
        cid = c.get("cluster_id", f"c_{idx}")
        title = c.get("primary_title", "")
        article_texts = []
        for a in c.get("articles", [])[:2]:
            if isinstance(a, dict):
                a_title = a.get("title", "")
                a_summ = a.get("text_summary") or a.get("full_text") or ""
                words = a_summ.split()[:50]
                if words:
                    excerpt = " ".join(words)
                    article_texts.append(f"  * {a_title}: {excerpt}")
        articles_block = "\n".join(article_texts)
        notes = c.get("synthesis_notes") or ""
        notes_line = f"  * Editorial notes: {notes}" if notes else ""
        cluster_prompts.append(
            f"Story Cluster {idx} (cluster_id: \"{cid}\"):\n"
            f"Title: {title}\n"
            f"{articles_block}\n"
            f"{notes_line}".strip()
        )

    all_clusters_text = "\n\n".join(cluster_prompts)

    system_instruction = (
        f"You are a broadcast news writer drafting single-line headline scenes for the '{category_name}' category block.\n"
        "For each story cluster listed below, write exactly ONE story scene with these 3 creative fields:\n"
        "1. cluster_id: the exact cluster_id provided.\n"
        "2. headline: max 10 words, sentence case, NO ending period.\n"
        "3. narration: strictly ONE single spoken sentence (10 to 22 words, target ~15 words) summarizing the core event.\n"
        "   - ZERO digits (0-9), ZERO %, $, &, /, (), []. Spell all numbers out in plain words (e.g. 'fourteen', 'twenty percent').\n"
        "   - Do NOT invent numbers. If an exact number is not in the source text, use qualitative language ('several', 'substantially').\n"
        "   - ASCII characters only.\n"
        "4. visual_keywords: exactly 3 to 5 generic Nepal-appropriate stock phrases (e.g. [\"kathmandu valley\", \"government building\", \"official press conference\"]). No Western blocked terms.\n\n"
        "Respond with a SINGLE JSON object with key 'scenes':\n"
        "{\n"
        '  "scenes": [\n'
        '    {\n'
        '      "cluster_id": "...",\n'
        '      "headline": "...",\n'
        '      "narration": "...",\n'
        '      "visual_keywords": ["...", "..."]\n'
        '    }\n'
        "  ]\n"
        "}"
    )

    return [
        {"role": "user", "content": f"{system_instruction}\n\nCLUSTERS TO DRAFT:\n{all_clusters_text}"}
    ]


def _draft_category_batch(
    category_name: str,
    clusters: list[dict[str, Any]],
    chosen_provider: str,
    chosen_model: str,
    max_local_retries: int = 2,
) -> list[dict[str, Any]]:
    """Calls LLM for a single category block and parses the returned creative scenes."""
    messages = _build_category_prompt(category_name, clusters)

    for attempt in range(max_local_retries + 1):
        try:
            raw_reply = _call_llm(chosen_provider, chosen_model, messages, timeout=60)
            parsed = _extract_json_object(raw_reply)
            if isinstance(parsed, list):
                raw_scenes = parsed
            elif isinstance(parsed.get("scenes"), list):
                raw_scenes = parsed["scenes"]
            elif isinstance(parsed.get("draft_script"), dict) and isinstance(parsed["draft_script"].get("scenes"), list):
                raw_scenes = parsed["draft_script"]["scenes"]
            elif "narration" in parsed:
                raw_scenes = [parsed]
            else:
                raw_scenes = []

            repaired = []
            for idx, c in enumerate(clusters):
                cid = c.get("cluster_id")
                matched_sc = next((s for s in raw_scenes if isinstance(s, dict) and s.get("cluster_id") == cid), None)
                if not matched_sc and idx < len(raw_scenes) and isinstance(raw_scenes[idx], dict):
                    matched_sc = raw_scenes[idx]
                if matched_sc:
                    repaired.append({
                        "cluster_id": cid,
                        "headline": str(matched_sc.get("headline", c.get("primary_title", ""))).strip().rstrip("."),
                        "narration": str(matched_sc.get("narration", "")).strip(),
                        "visual_keywords": list(matched_sc.get("visual_keywords", ["kathmandu valley", "news report", "nepal update"]))[:5],
                    })
                else:
                    title = c.get("primary_title", "News Update").rstrip(".")
                    repaired.append({
                        "cluster_id": cid,
                        "headline": title[:60],
                        "narration": f"{title} according to reports from local authorities today.",
                        "visual_keywords": ["kathmandu valley", "press conference", "nepal update"],
                    })

            has_fatal = False
            for sc in repaired:
                if re.search(r"\d", sc["narration"]):
                    has_fatal = True
                    break
            if not has_fatal:
                return repaired
            if attempt < max_local_retries:
                messages.append({"role": "assistant", "content": raw_reply})
                messages.append({"role": "user", "content": "Error: Digits found in narration. Spell all numbers out completely in English words (e.g. 'twenty four'). Return corrected JSON object."})
                continue
            return repaired
        except Exception as e:
            logger.warning(f"Category batch {category_name} attempt {attempt} failed: {e}")
            if attempt == max_local_retries:
                fallback_scenes = []
                for c in clusters:
                    title = c.get("primary_title", "News Update").rstrip(".")
                    fallback_scenes.append({
                        "cluster_id": c.get("cluster_id"),
                        "headline": title[:60],
                        "narration": f"{title} according to reports from local authorities today.",
                        "visual_keywords": ["kathmandu valley", "press conference", "nepal update"],
                    })
                return fallback_scenes

    return []


def _draft_outro(chosen_provider: str, chosen_model: str) -> dict[str, Any]:
    """Generates outro scene via compact LLM prompt with reliable fallback."""
    messages = [
        {
            "role": "user",
            "content": (
                "Write a broadcast news outro scene for Nepal News Bot.\n"
                "Return a SINGLE JSON object:\n"
                "{\n"
                '  "headline": "...",\n'
                '  "narration": "...",\n'
                '  "visual_keywords": ["...", "..."]\n'
                "}\n"
                "Rules:\n"
                "- headline: max 10 words, no period (e.g. 'Daily News Briefing Concludes')\n"
                "- narration: 12 to 22 words thanking viewers and closing the broadcast, zero digits (0-9), ASCII only.\n"
                "- visual_keywords: 3 to 5 generic stock phrases (e.g. ['kathmandu skyline', 'news studio', 'broadcast sign off'])"
            ),
        }
    ]
    try:
        raw_reply = _call_llm(chosen_provider, chosen_model, messages, timeout=45)
        parsed = _extract_json_object(raw_reply)
        sc = parsed.get("scene") or (parsed.get("draft_script", {}).get("scenes", [{}])[-1] if parsed.get("draft_script") else parsed)
        if isinstance(sc, dict) and sc.get("narration"):
            narr = str(sc["narration"]).strip()
            if not re.search(r"\d", narr):
                return {
                    "id": "outro",
                    "type": "outro",
                    "category": None,
                    "headline": str(sc.get("headline", "Daily Briefing Concludes")).strip().rstrip("."),
                    "narration": narr,
                    "visual_keywords": list(sc.get("visual_keywords", ["kathmandu skyline", "news studio", "broadcast sign off"]))[:5],
                    "sensitive": False,
                    "source": "Nepal News Desk",
                    "source_urls": [],
                    "evidence": [],
                }
    except Exception as e:
        logger.warning(f"Outro generation via LLM failed ({e}); using canonical default.")

    return {
        "id": "outro",
        "type": "outro",
        "category": None,
        "headline": "Daily Briefing Concludes",
        "narration": "That concludes our daily news briefing for tonight. Thank you for watching Nepal News Bot and please stay safe this evening.",
        "visual_keywords": ["kathmandu skyline", "news studio", "broadcast sign off"],
        "sensitive": False,
        "source": "Nepal News Desk",
        "source_urls": [],
        "evidence": [],
    }


def _generate_batched_headlines_draft(
    shortlist: list[dict[str, Any]],
    manifest: dict[str, Any],
    rdir: Path,
    intro_info: dict[str, Any],
    editor_cfg: dict[str, Any],
    chosen_provider: str,
    chosen_model: str,
    min_stories: int,
    max_stories: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generates a complete draft_script and selection object via batched per-category generation."""
    rules = _load_broadcast_sequence_rules()
    category_batches = _group_and_select_clusters(
        shortlist,
        rules=rules,
        min_stories=min_stories,
        max_stories=max_stories,
    )

    batch_results: dict[str, list[dict[str, Any]]] = {}
    outro_scene: dict[str, Any] = {}

    with ThreadPoolExecutor(max_workers=3) as executor:
        future_to_cat = {
            executor.submit(_draft_category_batch, cat, clusters, chosen_provider, chosen_model): cat
            for cat, clusters in category_batches
        }
        outro_future = executor.submit(_draft_outro, chosen_provider, chosen_model)

        for future in as_completed(future_to_cat):
            cat = future_to_cat[future]
            try:
                batch_results[cat] = future.result()
            except Exception as exc:
                logger.warning(f"Category batch {cat} worker failed: {exc}")
                batch_results[cat] = []

        try:
            outro_scene = outro_future.result()
        except Exception as exc:
            logger.warning(f"Outro worker failed: {exc}")
            outro_scene = _draft_outro(chosen_provider, chosen_model)

    story_scenes: list[dict[str, Any]] = []
    story_counter = 1
    selected_cluster_ids: list[str] = []

    for cat, clusters in category_batches:
        scenes_data = batch_results.get(cat) or []
        cid_to_scene = {s["cluster_id"]: s for s in scenes_data if "cluster_id" in s}
        for idx, c in enumerate(clusters):
            cid = c.get("cluster_id")
            if cid:
                selected_cluster_ids.append(cid)
            sc_creative = cid_to_scene.get(cid)
            if not sc_creative and idx < len(scenes_data):
                sc_creative = scenes_data[idx]

            urls = c.get("urls") or [a.get("url") for a in c.get("articles", []) if isinstance(a, dict) and a.get("url")]
            primary_url = urls[0] if urls else "https://example.com/news"

            raw_hl = sc_creative.get("headline", c.get("primary_title", "")).strip() if sc_creative else str(c.get("primary_title", "News Update"))
            hl = raw_hl.rstrip(".")
            hl_words = hl.split()
            if len(hl_words) > 10:
                hl = " ".join(hl_words[:10])

            raw_narr = sc_creative.get("narration", "").strip() if sc_creative else ""
            if not raw_narr:
                raw_narr = f"{hl} as reported by authorities in Nepal today."

            vk = list(sc_creative.get("visual_keywords", ["kathmandu valley", "breaking news", "regional update"]))[:5] if sc_creative else ["kathmandu valley", "breaking news", "regional update"]
            sensitive = _is_cluster_sensitive(c, editor_cfg)
            src = c.get("sources", ["Nepal News Desk"])[0] if c.get("sources") else "Nepal News Desk"

            story_scenes.append({
                "id": f"scene_{story_counter:02d}",
                "type": "story",
                "category": cat,
                "headline": hl,
                "narration": raw_narr,
                "visual_keywords": vk,
                "sensitive": sensitive,
                "source": src,
                "source_urls": urls,
                "evidence": [{"sentence_index": 0, "source_url": primary_url}],
            })
            story_counter += 1

    intro_scene = {
        "id": "intro",
        "type": "intro",
        "category": None,
        "headline": str(intro_info.get("headline", "Daily News Briefing")).rstrip("."),
        "narration": intro_info.get("narration", "The top headlines, breaking news updates, and major developments from across the nation right now."),
        "visual_keywords": list(intro_info.get("visual_keywords", ["kathmandu valley", "news studio", "map of nepal"]))[:5],
        "sensitive": False,
        "source": "Nepal News Desk",
        "source_urls": [],
        "evidence": [],
    }

    draft_script_obj = {
        "language": "English",
        "origin": "editor",
        "run_kind": manifest.get("run_kind", "test"),
        "date": manifest.get("date") or rdir.name,
        "scenes": [intro_scene] + story_scenes + [outro_scene],
    }

    skipped_clusters = [
        {"cluster_id": c.get("cluster_id"), "reason": "Budget cap reached"}
        for c in shortlist
        if c.get("cluster_id") not in selected_cluster_ids
    ]
    selection_obj = {
        "selected_clusters": [{"cluster_id": cid, "reason": "Shortlisted priority story"} for cid in selected_cluster_ids],
        "skipped_clusters": skipped_clusters,
    }

    return draft_script_obj, selection_obj


def generate_and_validate_draft(
    run_dir: Path | str,
    *,
    provider: str | None = None,
    max_rounds: int = 5,
    categories: list[str] | str | None = None,
    fresh: bool = False,
) -> dict[str, Any]:
    """Generates draft_script.json + selection.json via LLM and validates up to max_rounds."""
    from src.agents.editor import EditorAgent
    from src.utils.category_intro import resolve_category_intro
    from src.utils.editor_brief import format_spoken_date
    from src.utils.manifest import load_manifest
    from src.utils.office_events import emit_office_event

    rdir = Path(run_dir)
    script_dir = rdir / "script"
    brief_path = script_dir / "editor_brief.md"
    if not brief_path.exists():
        return {"ok": False, "error": f"Missing editor brief at {brief_path}. Run --morning first."}

    chosen_provider, chosen_model = detect_configured_provider(provider)
    if not chosen_provider or not chosen_model:
        return {
            "ok": False,
            "error": (
                "No standalone LLM provider configured in .env. Set one of: "
                "ZHIPU_API_KEY, GEMINI_API_KEY, ANTHROPIC_API_KEY, OPENAI_API_KEY, or OLLAMA_MODEL."
            ),
        }

    raw_brief_text = brief_path.read_text(encoding="utf-8")
    manifest_path = rdir / "manifest.json"
    manifest = load_manifest(manifest_path) if manifest_path.exists() else {"stages": {}}
    editor_agent = EditorAgent(rdir, editor_mode="llm_writer")
    shortlist = _load_json_if_exists(script_dir / "shortlist.json", [])
    budget = _load_json_if_exists(script_dir / "budget.json", {})
    if budget.get("format") in ("focused", "headlines"):
        focused_bulletin = (budget.get("format") == "focused")
    else:
        focused_bulletin = 0 < len(shortlist) < 8
    brief_text = (
        _EXCLUDED_SECTIONS_RE.sub("", raw_brief_text).strip()
        if focused_bulletin
        else _compact_brief_for_llm(raw_brief_text)
    )

    eff_categories = (
        categories
        or manifest.get("selected_categories")
        or manifest.get("stages", {}).get("scraper", {}).get("metrics", {}).get("selected_categories")
    )
    spoken_date = format_spoken_date(manifest.get("date") or rdir.name)
    intro_info = resolve_category_intro(
        categories=eff_categories,
        spoken_date=spoken_date,
        custom_templates=editor_agent.editor_cfg.get("intro_templates"),
    )

    if focused_bulletin:
        system_prompt = (
            "You are a broadcast news writer for Nepal News Bot. Read the Editor Brief carefully and "
            "return a SINGLE valid JSON object (no markdown fences, no commentary outside JSON) with "
            "exactly two top-level keys:\n"
            '  "draft_script": { "language": "English", "origin": "editor", "run_kind": "...", "date": "YYYY-MM-DD", "scenes": [...] },\n'
            '  "selection": { "selected_clusters": [...], "skipped_clusters": [...] }\n'
            "CRITICAL RULES (FOCUSED 7-SCENE TOPIC BULLETIN):\n"
            f"1. Exactly 7 scenes: intro (id='intro', FIXED 10-20 words, with the EXACT canonical hook: \"{intro_info['narration']}\". Do NOT add greetings like 'Good evening' or conversational filler), followed by 5 distinct story scenes (scene_01..scene_05, each from a different shortlisted cluster), and outro (id='outro', 15-35 words).\n"
            "2. STORY NARRATION: Each story scene narration MUST contain 2 to 3 crisp broadcast sentences (44 to 56 words per story scene) summarizing the verified facts from its cluster.\n"
            "3. Total spoken words across all 7 scenes MUST fall inside the allowed range in Section 1.\n"
            "4. Narration MUST contain ZERO digits (0-9), ZERO %, $, &, /, (), [], or non-ASCII characters. Spell all numbers out (e.g. 'forty percent', 'ten million').\n"
            "5. PERMISSIBLE NUMBERS & ANTI-HALLUCINATION: Every number/quantity mentioned in narration must exist in that story's source cluster (and use latest non-superseded update). DO NOT INVENT NUMBERS. If exact numbers are not present in the cluster text, use qualitative language instead.\n"
            "6. Headlines: max 10 words, sentence case, NO ending period.\n"
            "7. visual_keywords: 3 to 5 generic Nepal-appropriate stock phrases per scene (no blocked Western terms).\n"
            "8. Story scenes: source_urls must come from the chosen cluster; evidence must map EVERY sentence_index (0, 1, ...) to a member article source_url; never copy 8+ consecutive words from source text; set sensitive: true if crime/death/fatal/accident/minor/children trigger applies.\n"
            "9. Categories: set each story scene's category to its topic (e.g. 'health' or 'society_local'); intro and outro categories MUST be null.\n"
            "10. TRANSLATION: Member articles marked NEPALI must be translated to English first. Narration stays ASCII-only (rule 4). Numbers must be transliterated from Devanagari (०-९) and must still trace to the Nepali source."
        )
    else:
        avail_clusters = len(shortlist) if shortlist else 20
        min_stories = 18 if avail_clusters >= 18 else min(avail_clusters, 12)
        max_stories = min(avail_clusters, 24)
        total_min_scenes = min_stories + 2
        total_max_scenes = max_stories + 2

        system_prompt = (
            "You are a broadcast news writer for Nepal News Bot. Read the Editor Brief carefully and "
            "return a SINGLE valid JSON object (no markdown fences, no commentary outside JSON) with "
            "exactly two top-level keys:\n"
            '  "draft_script": { "language": "English", "origin": "editor", "run_kind": "...", "date": "YYYY-MM-DD", "scenes": [...] },\n'
            '  "selection": { "selected_clusters": [...], "skipped_clusters": [...] }\n'
            "CRITICAL RULES (HEADLINES-ONLY BULLETIN):\n"
            f"1. Exactly {total_min_scenes} to {total_max_scenes} scenes: intro (id='intro', FIXED 10-20 words, with the EXACT canonical hook: \"{intro_info['narration']}\". Do NOT add greetings like 'Good evening' or conversational filler), followed by {min_stories} to {max_stories} story headline scenes (one per selected shortlisted cluster), and outro (12-25 words).\n"
            "2. SINGLE-LINE HEADLINES ONLY: Every story scene narration MUST contain strictly ONE single spoken sentence (10 to 22 words, target ~15 words) summarizing the core event. Absolutely NO descriptions, background paragraphs, historical context, or secondary sentences.\n"
            "3. Total spoken words across all scenes MUST fall inside the allowed range in Section 1.\n"
            "4. Narration MUST contain ZERO digits (0-9), ZERO %, $, &, /, (), [], or non-ASCII characters. Spell all numbers out.\n"
            "5. PERMISSIBLE NUMBERS & ANTI-HALLUCINATION: Every number/quantity in narration must exist in that story's source cluster (and use latest non-superseded update). DO NOT INVENT NUMBERS. If exact numbers are not present in the cluster text, use qualitative language instead (e.g. 'several', 'multiple', 'substantially').\n"
            "6. Headlines: max 10 words, sentence case, NO ending period.\n"
            "7. visual_keywords: 3 to 5 generic Nepal-appropriate stock phrases per scene.\n"
            "8. Story scenes: source_urls must come from the chosen cluster; evidence must map sentence_index 0 to a member article source_url; never copy 8+ consecutive words from source text; set sensitive: true if crime/death/fatal/accident/minor trigger applies.\n"
            "9. CATEGORY SEQUENCE: Follow the sequential category order across available shortlisted clusters:\n"
            "   - national_politics -> society_local -> culture_entertainment -> business_economics -> science_technology -> sports.\n"
            "   - Group all scenes of a category together before moving to the next category.\n"
            "   - If the shortlist has few or zero clusters for a category, include only the available clusters and proceed to the next available category. Never invent stories or duplicate clusters.\n"
            "   - intro and outro categories MUST be null.\n"
            "10. MULTI-SOURCE SYNTHESIS: When a chosen cluster includes multiple member outlets, synthesize key facts into the single summary line. Cite the primary supporting source_url in evidence.\n"
            "11. TRANSLATION: Member articles marked NEPALI must be translated to English first. Narration stays ASCII-only (rule 4). Numbers must be transliterated from Devanagari (०-९) and must still trace to the Nepali source. Never paraphrase a translation into a different claim."
        )

    initial_user_message = {"role": "user", "content": f"{system_prompt}\n\n---\n\n{brief_text}"}
    full_messages: list[dict[str, str]] = [initial_user_message]

    last_errors: list[str] = []
    mode = "full"  # "full" or "surgical"
    repair_messages: list[dict[str, str]] = []
    failing_indices: list[int] = []
    current_draft_obj: dict[str, Any] = {}
    structured_errors: list[dict[str, Any]] = []
    surgical_rounds = 0

    draft_script_path = script_dir / "draft_script.json"
    val_report_path = script_dir / "validation_report.json"

    # Resumption logic: if not fresh, check if existing draft can be repaired or pre-patched
    if not fresh and draft_script_path.exists() and val_report_path.exists():
        try:
            prior_report = json.loads(val_report_path.read_text(encoding="utf-8"))
            if not prior_report.get("is_valid", False):
                loaded_draft = json.loads(draft_script_path.read_text(encoding="utf-8"))
                if isinstance(loaded_draft, dict) and loaded_draft.get("scenes"):
                    current_draft_obj = loaded_draft
                    patched = _apply_deterministic_pre_patches(
                        current_draft_obj,
                        prior_report,
                        intro_info=intro_info,
                        shortlist=shortlist,
                    )
                    if patched:
                        _enforce_canonical_intro_scene(current_draft_obj, intro_info)
                        draft_script_path.write_text(
                            json.dumps(current_draft_obj, indent=2, ensure_ascii=False),
                            encoding="utf-8",
                        )
                        manifest = load_manifest(manifest_path) if manifest_path.exists() else {"stages": {}}
                        editor_agent.validate_draft(manifest)
                        re_rep = json.loads(val_report_path.read_text(encoding="utf-8"))
                        if re_rep.get("is_valid"):
                            return {
                                "ok": True,
                                "provider": chosen_provider,
                                "model": chosen_model,
                                "rounds": 0,
                                "surgical_rounds": 0,
                                "warnings": re_rep.get("warnings", []),
                                "metrics": re_rep.get("metrics", {}),
                            }
                        prior_report = re_rep

                    # Check if surgical repair can be initialized directly
                    can_surg, surg_indices, surg_errors, surg_msgs = _assess_surgical_repair(
                        current_draft_obj,
                        prior_report,
                        shortlist=shortlist,
                        budget=budget,
                        intro_info=intro_info,
                    )
                    if can_surg:
                        mode = "surgical"
                        failing_indices = surg_indices
                        structured_errors = surg_errors
                        repair_messages = surg_msgs
        except Exception as exc:
            logger.warning(f"Failed to resume from existing draft: {exc}; starting full draft.")
            mode = "full"

    for round_idx in range(1, max_rounds + 1):
        emit_office_event(
            rdir,
            "substage_progress",
            stage="editor",
            current=round_idx,
            total=max_rounds,
            message=f"AI Writer ({chosen_provider}:{chosen_model}) round {round_idx}/{max_rounds} ({mode})...",
        )

        try:
            if mode == "surgical" and repair_messages and current_draft_obj.get("scenes"):
                surgical_rounds += 1
                raw_reply = _call_llm(chosen_provider, chosen_model, repair_messages)
                parsed = _extract_json_object(raw_reply)
                repaired_scenes = _extract_repaired_scenes(parsed)
                scenes_list = list(current_draft_obj["scenes"])
                id_to_f_idx = {
                    scenes_list[idx].get("id"): idx
                    for idx in failing_indices
                    if 0 <= idx < len(scenes_list) and scenes_list[idx].get("id")
                }
                for pos, rep_sc in enumerate(repaired_scenes):
                    rep_id = rep_sc.get("id")
                    target_idx: int | None = None
                    if rep_id in id_to_f_idx:
                        target_idx = id_to_f_idx[rep_id]
                    elif len(repaired_scenes) == len(failing_indices):
                        target_idx = failing_indices[pos]
                    if target_idx is not None and 0 <= target_idx < len(scenes_list):
                        orig_sc = scenes_list[target_idx]
                        merged_sc = dict(rep_sc)
                        merged_sc.setdefault("id", orig_sc.get("id"))
                        merged_sc.setdefault("type", orig_sc.get("type"))
                        target_errs = [
                            e.get("message", "")
                            for e in structured_errors
                            if e.get("scene_index") == target_idx
                        ]
                        if any("sensitive is false" in e.lower() for e in target_errs):
                            merged_sc["sensitive"] = True
                        scenes_list[target_idx] = merged_sc

                current_draft_obj["scenes"] = scenes_list
                _enforce_canonical_intro_scene(current_draft_obj, intro_info)
                (script_dir / "draft_script.json").write_text(
                    json.dumps(current_draft_obj, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
            else:
                if not focused_bulletin:
                    current_draft_obj, selection_obj = _generate_batched_headlines_draft(
                        shortlist=shortlist,
                        manifest=manifest,
                        rdir=rdir,
                        intro_info=intro_info,
                        editor_cfg=editor_agent.editor_cfg,
                        chosen_provider=chosen_provider,
                        chosen_model=chosen_model,
                        min_stories=min_stories,
                        max_stories=max_stories,
                    )
                    _enforce_canonical_intro_scene(current_draft_obj, intro_info)
                    (script_dir / "draft_script.json").write_text(
                        json.dumps(current_draft_obj, indent=2, ensure_ascii=False),
                        encoding="utf-8",
                    )
                    (script_dir / "selection.json").write_text(
                        json.dumps(selection_obj, indent=2, ensure_ascii=False),
                        encoding="utf-8",
                    )
                else:
                    raw_reply = _call_llm(chosen_provider, chosen_model, full_messages)
                    parsed = _extract_json_object(raw_reply)
                    current_draft_obj = parsed.get("draft_script") or parsed
                    selection_obj = parsed.get("selection") or {"selected_clusters": [], "skipped_clusters": []}

                    _enforce_canonical_intro_scene(current_draft_obj, intro_info)
                    (script_dir / "draft_script.json").write_text(
                        json.dumps(current_draft_obj, indent=2, ensure_ascii=False),
                        encoding="utf-8",
                    )
                    (script_dir / "selection.json").write_text(
                        json.dumps(selection_obj, indent=2, ensure_ascii=False),
                        encoding="utf-8",
                    )
        except Exception as e:
            logger.warning(f"Round {round_idx} LLM call or JSON extraction failed: {e}")
            if round_idx < max_rounds:
                retry_msg = f"Your previous response caused an error: {e}. Please respond strictly with a SINGLE valid JSON object."
                if mode == "surgical":
                    repair_messages.append({"role": "user", "content": retry_msg})
                else:
                    full_messages.append({"role": "user", "content": retry_msg})
                continue
            raise

        # Reload manifest before validate
        manifest = load_manifest(manifest_path) if manifest_path.exists() else {"stages": {}}
        editor_agent.validate_draft(manifest)

        rep_path = script_dir / "validation_report.json"
        rep = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.exists() else {}
        if rep.get("is_valid"):
            return {
                "ok": True,
                "provider": chosen_provider,
                "model": chosen_model,
                "rounds": round_idx,
                "surgical_rounds": surgical_rounds,
                "warnings": rep.get("warnings", []),
                "metrics": rep.get("metrics", {}),
            }

        # Deterministic zero-latency pre-patches (sensitive flags, intro greetings, trailing periods, category hygiene, multi-sentence headline trimming)
        structured_errors = rep.get("structured_errors") or []
        if _apply_deterministic_pre_patches(current_draft_obj, rep, intro_info=intro_info, shortlist=shortlist):
            (script_dir / "draft_script.json").write_text(
                json.dumps(current_draft_obj, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            manifest = load_manifest(manifest_path) if manifest_path.exists() else {"stages": {}}
            editor_agent.validate_draft(manifest)
            rep = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.exists() else {}
            if rep.get("is_valid"):
                return {
                    "ok": True,
                    "provider": chosen_provider,
                    "model": chosen_model,
                    "rounds": round_idx,
                    "surgical_rounds": surgical_rounds,
                    "warnings": rep.get("warnings", []),
                    "metrics": rep.get("metrics", {}),
                }
            structured_errors = rep.get("structured_errors") or []

        last_errors = rep.get("errors", ["Unknown validation failure"])
        round_diag = {
            "round": round_idx,
            "mode": mode,
            "provider": chosen_provider,
            "model": chosen_model,
            "is_valid": rep.get("is_valid", False),
            "errors": rep.get("errors", []),
            "structured_errors": rep.get("structured_errors", []),
            "warnings": rep.get("warnings", []),
            "metrics": rep.get("metrics", {}),
        }
        (script_dir / f"retry_round_{round_idx}.json").write_text(
            json.dumps(round_diag, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        if round_idx == max_rounds:
            break

        # Determine whether errors are isolated to specific scene(s) or global
        can_surg, surg_indices, surg_errors, surg_msgs = _assess_surgical_repair(
            current_draft_obj,
            rep,
            shortlist=shortlist,
            budget=budget,
            intro_info=intro_info,
        )
        if can_surg:
            mode = "surgical"
            failing_indices = surg_indices
            structured_errors = surg_errors
            repair_messages = surg_msgs
        else:
            mode = "full"
            scenes_list = current_draft_obj.get("scenes") or []
            scene_summary = []
            for sid, sres in (rep.get("scene_results") or {}).items():
                wc = sres.get("word_count")
                serrs = sres.get("errors") or []
                if serrs or (wc is not None):
                    scene_summary.append(f"- {sid}: {wc} words; errors={serrs}")
            metrics_info = rep.get("metrics") or {}
            g_min = int(budget.get("min_total_words", 250))
            g_max = int(budget.get("max_total_words", 380))
            per_scene_hint = (
                "keep each story scene strictly ONE sentence, 10-22 words"
                if len(scenes_list) >= 14 or len(shortlist) >= 12
                else "keep each scene strictly within its allowed word range"
            )
            feedback_parts = [
                "Validation failed with these exact errors. Fix ALL of them and return ONLY the full corrected JSON object with 'draft_script' and 'selection':",
                *[f"- {e}" for e in last_errors],
                "",
                f"Total words: {metrics_info.get('total_words')} (allowed range: {g_min}-{g_max}; {per_scene_hint}).",
                "Per-scene breakdown:",
                *scene_summary,
                "",
                "For any 'Verbatim 8-word overlap' error, rewrite that entire sentence using completely different phrasing and word order.",
            ]
            diversity_ok = _check_cluster_diversity(scenes_list, shortlist)
            if not diversity_ok:
                feedback_parts.append("IMPORTANT: Ensure all story scenes come from DISTINCT shortlisted clusters.")
            if any("sensitive is false" in e.lower() for e in last_errors):
                feedback_parts.append(
                    "CRITICAL: If an error states 'Cluster text contains sensitive trigger word ..., but sensitive is false', you MUST set \"sensitive\": true on that scene object."
                )
            # Keep only initial brief + latest draft + latest feedback to prevent token snowballing across retries
            prev_content = raw_reply if "raw_reply" in locals() else json.dumps(current_draft_obj, indent=2)
            full_messages = [
                initial_user_message,
                {"role": "assistant", "content": prev_content},
                {"role": "user", "content": "\n".join(feedback_parts)},
            ]

    return {
        "ok": False,
        "provider": chosen_provider,
        "model": chosen_model,
        "rounds": max_rounds,
        "surgical_rounds": surgical_rounds,
        "error": f"Draft failed validation after {max_rounds} attempts.",
        "validation_errors": last_errors,
    }
