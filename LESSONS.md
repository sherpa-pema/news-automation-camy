# Engineering Lessons Learned

## 2026-11-25 — Downstream VoiceAgent Contract Preservation
- **Context**: Resolving mathematical deadlocks in EditorAgent on low-yield runs (e.g. 2 stories).
- **Rule**: Never lower Editor word budgets below the duration floor of downstream audio stages. VoiceAgent strictly enforces `min_duration_sec: 60.0` in `VoiceAgent.validate()`. At 2.15 words/second with natural punctuation pauses, a broadcast requires at least ~150 spoken words to guarantee audio duration `>= 60.0s`.
- **Solution**: For runs with low cluster yield or targeted category focus, switch to `"focused"` format where stories have 2-4 broadcast sentences (30-55 words each) rather than 1-sentence headlines. This guarantees both editorial depth and VoiceAgent duration compliance.

## 2026-11-25 — Circuit Breaker vs Topic Filtering Separation
- **Context**: Feed cooldowns in `data/state/source_health.json`.
- **Rule**: Zero returned articles is NOT a source failure if the HTTP response succeeded and articles were found in the feed. When runs filter by specific categories, off-topic drops (`category_filtered`) are normal business logic. The circuit breaker must inspect `stats["found"]` and `stats["drop_reasons"]` before incrementing `consecutive_failures`.

## 2026-11-25 — Unified Configuration Propagation
- **Context**: Divergence between `EditorAgent.prepare()`, `editor_brief.py`, and `editor_validator.py`.
- **Rule**: Whenever format or mode rules dictate validation constraints, the mode must be authoritatively written to `budget.json` (`format: headlines | focused`) during `prepare()`. Brief generation, writer system prompts, and validator must all consume `budget["format"]` so prompt instructions and validation checks never contradict each other.

## 2026-11-29 — Editor Agent AI Drafting Convergence & Batched Per-Category Drafting
- **Date**: 2026-11-29
- **Decision**: Lock structural, category sequencing, evidence, and sensitive trigger fields in Python, and draft headlines in small per-category batches rather than a single monolithic LLM prompt.
- **Why**: Monolithic LLM calls attempting to generate 20-26 scenes simultaneously suffered high compound error rates (malformed category orders, dropped evidence mappings, unhandled sensitive flags, and estimated duration boundary misses). In addition, retry clicks previously discarded existing drafts and started from scratch, and duration boundary errors disabled surgical repair.
- **Trade-offs**: Multiple compact LLM calls concurrently executed via `ThreadPoolExecutor(max_workers=3)` increase HTTP request count slightly, but drastically reduce latency per batch, prompt token count, and failure surface. Surgical resumption and deterministic pre-patches allow drafts to converge reliably to `awaiting_approval` on the very first click without requiring full rewrites.

### 2026-11-29: Web Office Auto-Approve Auto-Chaining & Soft-Lock Prevention
- **Date**: 2026-11-29
- **Decision**: Added `on_complete` lifecycle hook to `OfficeJobManager` to seamlessly auto-chain `--prepare-media` upon successful auto-approval of `draft-ai`. Fixed Card 4 UI soft-lock by conditioning the preparation spinner on actual running state (`prepActive`) and rendering an explicit `▶ Start Voice & Visual Prep` recovery button when idle. Replaced disabled "Approve Script" button with a green `✅ Script Approved` badge and added confirmation prompts when re-drafting over approved scripts.
- **Why**: Prevent UI deadlocks where users were left with a fake spinner and zero buttons after automated approvals, and clarify that the script is already approved rather than presenting an ambiguous disabled action.
- **Trade-offs**: Decoupled process chaining through `on_complete` preserves single-stage pipeline isolation while guaranteeing smooth end-to-end automation. Explicit recovery buttons ensure the Web Office UI can always recover from CLI or mid-run interruptions.

## 2026-11-29 — Phase 1 Pipeline Architecture Guardrails & Approval Gate Decoupling
- **Date**: 2026-11-29
- **Decision**: Extracted script-approval fingerprint verification into `src/utils/approval_gate.py` with 100% backwards-compatible re-exports in `src/utils/editor_validator.py`. Introduced AST-based architecture checker `tools/check_architecture.py` and guardrail rules in `.agents/rules/pipeline-architecture.md`. Fixed Python 3.11 f-string syntax in `web_office/server.py`.
- **Why**: 8 downstream agents and modules were importing `editor_validator.py` solely for approval fingerprinting, creating tight coupling across the entire pipeline. Furthermore, regex substitution with backslashes directly embedded inside f-string interpolation broke AST parsing in Python 3.11.
- **Trade-offs**: Retaining re-exports in `editor_validator.py` guarantees zero breakage for existing callers and external test suites. The architecture checker codifies stage isolation with an explicit temporary legacy allowlist, preventing architectural drift while paving the way for clean module extractions in Phases 2 and 3.

## 2026-11-30 — Phase 2 Scraper & QA Monolith Deconstruction + Publish Pack Extraction
- **Date**: 2026-11-30
- **Decision**: Deconstructed `src/agents/scraper.py` (3,105 LOC down to 388 LOC) into `scraper_http.py`, `scraper_parsers.py`, and `scraper_enrich.py`. Eliminated the `editor -> scraper` cross-agent import by moving `CATEGORY_ALIAS_MAP` to `scraper_enrich.py` and updating `tools/check_architecture.py`. Deconstructed `src/agents/qa.py` (1,116 LOC with an 809-line `run()` down to 264 LOC, max complexity 5) into a modular QA Check Registry `src/utils/qa_checks.py`. Extracted thumbnail candidate, contact sheet, and YouTube description generation into `src/utils/publish_pack.py`. Introduced a typed error hierarchy in `src/utils/pipeline_errors.py`.
- **Why**: Monolithic agent files contained massive cyclomatic complexity (>200) and mixed HTTP networking, DOM scraping, audio/video signal checks, and publishing metadata synthesis into single bloated functions. This made unit testing fragile, impeded maintainability, and violated stage isolation ceilings.
- **Trade-offs**: 100% backwards compatibility was maintained through complete re-exports and thin delegation methods on `ScraperAgent`, `QAAgent`, and `RenderAgent`. Existing tests, mocks (such as `unittest.mock.patch.object` on `scraper`), and CLI entry points continue working without modification. All 397 unit and integration tests passed cleanly.

## 2026-11-30 — Phase 3 Agent Splits (Editor, Media, Voice), Zero Cross-Agent Imports & Web Office Media Picker Extraction
- **Date**: 2026-11-30
- **Decision**:
  1. Eliminated the final 2 cross-agent imports (`media -> motion` and `render -> motion`) by extracting `sync_render_plan_data` and `sync_render_plan_with_media_manifest` into `src/utils/render_plan_sync.py`. The legacy cross-agent allowlist in `tools/check_architecture.py` is now strictly `set()` (strictly zero cross-agent imports across the repository).
  2. Split `EditorAgent` into `CuratorAgent` (`src/agents/curator.py`, 261 LOC) for story clustering, deduplication, word budgeting, and brief generation, and `ScriptwriterAgent` (`src/agents/scriptwriter.py`, 280 LOC) for AI drafting, surgical repair, and cryptographic approval gating. Retained `EditorAgent` as a 173-line backwards-compatible facade.
  3. Extracted the 1,009-line HTML/JS picker generator out of `src/utils/media_review.py` into `web_office/media_picker_ui.py` to enforce strict pipeline-versus-UI separation. Split `MediaAgent` (1,818 LOC) into `MediaScoutAgent` (`src/agents/media_scout.py`, 237 LOC) for shot planning and multi-source API discovery, and `MediaConformAgent` (`src/agents/media_conform.py`, 323 LOC) with `src/utils/media_conform_ops.py` (249 LOC) for asset downloading, normalization, and review picks application. Retained `MediaAgent` as a 242-line facade delegating transparently and synchronizing mocked `cache_mgr` and `selector` instances.
  4. Deconstructed `VoiceAgent` (1,328 LOC with a 742-line `run()`) down to 258 LOC (run method 78 LOC, max complexity 13) by extracting audio synthesis, caching, loudness mastering, VQI computation, and acoustic validation into `src/utils/voice_pipeline.py`. Updated `src/utils/shot_planner.py` to import `split_into_sentences` from `src.utils.voice_pipeline`.
- **Why**: Breaking massive monolithic agents into decoupled single-responsibility components satisfies architecture guardrails (< 400 LOC per agent, < 80 LOC per function, cyclomatic complexity <= 20) and eliminates mutual coupling between agents, paving the way for parallel DAG orchestration in Phase 4.
- **Trade-offs**: Backwards-compatible facades and re-exports preserve all external imports, test monkeypatches (such as `cache_mgr.download_file`, `get_tts_engine`, and `save_candidate_thumbnail`), and CLI entry points without breaking a single pipeline stage or contract. All 390 unit and integration tests passed cleanly.

## 2026-11-30 — Phase 4 PublishPackAgent & Parallel Hybrid DAG Orchestrator
- **Date**: 2026-11-30
- **Decision**:
  1. Created `PublishPackAgent` (`src/agents/publish_pack.py`, 194 LOC, max fn LOC 39, max complexity 9) dedicated to producing distribution deliverables (`render/description.md`, `qa/contact_sheet.jpg`, `qa/thumb_01.jpg`..`thumb_03.jpg`) from final rendered video, script, and visual manifests. Added `skip_publish_pack: bool = False` to `QAAgent` and `RenderAgent` for backwards compatibility.
  2. Implemented Parallel Hybrid DAG Runner (`src/utils/dag_runner.py`, 126 LOC) providing thread-safe parallel fan-outs with deterministic error propagation:
     - **Fan-Out #1 (Prepare-Media Checkpoint)**: GPU Lane (`voice` -> `timeline`) runs concurrently with Network I/O Lane (`MediaScoutAgent.run_candidates`), saving 10-15s per run.
     - **Fan-Out #2 (Post-Render Checkpoint)**: Verification Lane (`QAAgent.run(skip_publish_pack=True)`) runs concurrently with Distribution Assembly Lane (`PublishPackAgent.run`), eliminating Check 9 race conditions via a fast pre-generation hook.
  3. Added `parallel_dag: true` under `execution:` in `config/pipeline.yaml` with clean sequential fallback when set to `false`. Manifest writes and status updates across threads are strictly protected under `self._manifest_lock`.
- **Why**: Eliminates pipeline bottlenecks by running independent GPU audio synthesis in parallel with network media candidate scouting, and post-render video/audio QA in parallel with YouTube chapter/description/thumbnail packaging, while maintaining complete thread safety and sequential fallback capability.
- **Trade-offs**: Defensive fallbacks in `PublishPackAgent` gracefully handle synthetic unit tests where mock renderers don't write MP4 bytes or timeline scenes. Full backwards compatibility was preserved: all 397 unit and integration tests across the repository pass cleanly, schemas and configs validate with zero errors, and architecture guardrails pass with zero cross-agent imports.

## 2026-11-30 — Resolution of Web Office AI Script Repair Deadlock & Format Synchronization
- **Date**: 2026-11-30
- **Decision**:
  1. Reconciled category format detection in `src/agents/curator.py` (`_resolve_word_budget`) so that `"headlines"` in `selected_categories` is never misclassified as `"focused"`, and added auto-reconciliation of existing `budget.json` when cluster yield is >= 10.
  2. Synchronized `llm_writer.py` mode checks (`is_headlines_mode`, `is_headlines`, `focused_bulletin`) directly with `budget.get("format")`.
  3. Fixed fatal `NameError: name 'diversity_ok' is not defined` in `src/utils/llm_writer.py` by extracting and binding `_check_cluster_diversity(...)` during full repair feedback generation.
  4. Added defensive stage existence check in `src/agents/publish_pack.py` (`if manifest and "stages" in manifest and "publish_pack" in manifest["stages"]:`) before calling `update_stage_status`.
- **Why**: When the user clicked "Repair Failing Scenes with AI", the script stage remained stuck in `needs_revision`. The scraper had produced 24 clusters under the "headlines" category, but `curator.py` evaluated `"all" not in selected_cats` as true and froze a 5-story "focused" budget. Concurrently, `llm_writer.py` evaluated `len(shortlist) >= 8` and drafted a 17-story headlines bulletin. This format contradiction caused 36 validation errors. When the system attempted a full repair, an unbound `diversity_ok` variable crashed round 2 with a `NameError`, silently aborting the repair process on round 1.
- **Trade-offs**: Aligning both drafting and budget validation strictly on the authoritative `budget.json` format enables surgical repair to isolate and fix specific scene flaws (such as acronym expansions or source overlaps) in seconds without triggering cascading structural failures or infinite retries.

## 2026-11-30 — MediaAgent and Split Agents Signature Compatibility (orientation parameter)
- **Date**: 2026-11-30
- **Decision**: Restored and standardized `orientation: str | None = None`, `media_config_path: Path | str = "config/media.yaml"`, and `**kwargs: Any` support on `MediaAgent`, `MediaScoutAgent`, and `MediaConformAgent`. Automatically resolve video orientation (`landscape` vs `vertical` / 1080x1920) across `media_config["settings"]` and propagate to both scout and conform sub-agents.
- **Why**: The orchestrator forwards `orientation=self.orientation` to `media_cls(...)` at several execution checkpoints (including `run_prepare_media` and `apply_picks`). During the Phase 3 agent split, `MediaAgent.__init__` omitted `orientation`, raising an immediate `TypeError: MediaAgent.__init__() got an unexpected keyword argument 'orientation'` during visual candidate discovery, which flipped the Command Pod and Archive Studio in Web Office to RED "FAILED".
- **Trade-offs**: Preserves full backwards compatibility with orchestrator CLI flags (`--orientation vertical`), Web Office API parameters, and test suites while ensuring both visual search queries and asset normalization respect the targeted aspect ratio.

## 2026-11-30 — Vertical Broadcast Frame Template Integration & 5-Layer FFmpeg Compositing
- **Date**: 2026-11-30
- **Decision**:
  1. Built `src/utils/vertical_template.py` with `prepare_vertical_frame_overlay()`, `format_badge_date()`, `draw_date_badge()`, and `build_vertical_scene_stage()`. Created permanent 1080x1920 broadcast overlay `config/templates/vertical_frame_overlay.png` punching out Box 1 (upper widescreen slot: x=100, y=411, w=884, h=485) and Box 2 (anchor slot: x=351, y=989, w=380, h=373) to transparent alpha and blanking the hardcoded date strip to white.
  2. Updated `config/style.yaml` with a red/white/dark palette (`#850205` deep red, `#AD0208` crimson, `#FFFFFF` white, `#111111` dark panel) and responsive `layout_rectangles_vertical`: lower-third positioned below Box 2 (y=1400..1530), caption band positioned at y=1560..1690 with >= 24px clearance (`caption_margin_v: 320`), and all featured cards (`stat_callout`, `quote_card`, `headline_split`, `title_card`, `outro_card`) fitted cleanly inside Box 1 (884x485).
  3. Wired `MotionAgent` (`src/agents/motion.py`, `src/utils/overlay_plan.py`, `src/utils/motion_graphics.py`) to generate dynamic date badge overlays with script dates (e.g. "Dec 1") and populate `render_plan.json` with `vertical_template` metadata.
  4. Switched vertical FFmpeg rendering in `RenderAgent` to a deterministic 5-layer compositing model:
     - Layer 1: Base 1080x1920 dark canvas (`#111111`)
     - Layer 2: Primary story shot(s) scaled-to-fill and cropped into Box 1 (884x485) with zoom camera motion
     - Layer 3: Secondary content in Box 2 (380x373 anchor placeholder)
     - Layer 4: Broadcast frame overlay composited on top masking both viewports with crisp white borders and red corner accents
     - Layer 5: Dynamic date badge, headline lower-third, tags, and burned-in ASS subtitles on top
  5. Added `template_hash` to `compute_scene_cache_key()` so any change to the template image file automatically invalidates and re-renders cached scene segments without manual intervention.
- **Why**: Replaces generic vertical canvas rendering with a signature, branded broadcast news layout featuring dedicated widescreen story and anchor slots, dynamic date branding, and zero overlap or safe-zone clipping.
- **Trade-offs**: Extracting `build_vertical_scene_stage` into `src/utils/vertical_template.py` preserved strict stage isolation, kept function complexity low, and avoided code duplication between preview (540x960) and full-res (1080x1920) rendering.

## 2026-11-30 — System-Wide Default Orientation Propagation & Broadcaster Integration
- **Date**: 2026-11-30
- **Decision**:
  1. Wired `nepali_broadcaster.png` into Box 2 (`x=351, y=989, w=380, h=373`) via `build_vertical_scene_stage()` in `src/utils/vertical_template.py`, scaling and cropping it to fit underneath the broadcast frame overlay. Included the broadcaster asset hash in `compute_template_hash()` for cache invalidation.
  2. Established `default_orientation: "vertical"` under `execution:` in `config/pipeline.yaml`. Updated `run_daily.py`, `src/orchestrator.py`, and `web_office/server.py` (`_resolve_job_orientation`) so that when `--orientation` is omitted, the pipeline defaults to vertical 1080x1920 across both CLI and Web Office triggers.
  3. Added `force_downstream` in `Orchestrator.run_finish()` when orientation has switched from landscape to vertical (or vice versa), guaranteeing that downstream visual stages (`motion`, `render`, `qa`) re-execute and re-render without manual cache purging.
  4. Hardened Windows file/directory replacement in `src/utils/manifest.py` (retry loop with fallback) and `src/utils/daily_ops.py` (avoiding fragile `os.replace` on active directories in OneDrive).
- **Why**: Prevented runs launched from Web Office or shortcuts from silently falling back to the legacy 16:9 landscape format, and rendered the authentic broadcaster image inside the designated anchor viewport.
- **Trade-offs**: Retaining explicit `--orientation landscape` support preserves full backwards compatibility for landscape runs when explicitly requested.




