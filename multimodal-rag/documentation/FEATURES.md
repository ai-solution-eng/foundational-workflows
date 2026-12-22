# Multimodal RAG — features, and the reasoning behind them

## What this system is

This is the deep reference for the package. Every capability is described twice: **what it does**, and **why it is shaped that way** — because the second half is what lets you predict how it will behave on a corpus that is not the one it was designed on. Deployment mechanics live in [DEPLOYMENT.md](DEPLOYMENT.md); the knob-by-knob reference is [CONFIGURATION.md](CONFIGURATION.md).

<div align="center"><img src="./images/rag_system_flow-1.png" width="700" alt="Data pipeline: dataset building (top) feeding a shared vector store, queried at query time (bottom, left to right)"></div>

<div align="center"><img src="./images/deployment_flow-1.png" width="900" alt="Deployment architecture: clients, edge, release pods, data, and MLIS model endpoints"></div>


This system ingests documents in **17+ file formats**, processes each with a format-specific chunking strategy, embeds them into a joint multimodal vector space (text, image, video, audio) via **Qwen3-VL-Embedding-8B**, and retrieves them at query time with optional cross-encoder reranking via **Qwen3-VL-Reranker-8B**.

Modalities the embedder doesn't support natively (audio) are converted to text via ASR **before** embedding (Preprocessor). Modalities the downstream LLM doesn't support are converted **after** retrieval (Postprocessor).

Chunk sizes are **dynamic** — sourced from the embedder model config, with a dual-budget system: general text uses `chunk_size=2048` / `chunk_overlap=256`, while structured types (code/json/xml/yaml) use `code_chunk_size=8192` / `code_chunk_overlap=512`. When a HuggingFace tokenizer is available, chunking is **token-aware** rather than character-based.

---

## Design principles

Six decisions explain almost every behaviour in this package. When a feature below surprises you, one of these is why.

1. **Fail closed where a mistake is unrecoverable, fail open where it costs only quality.** A late-interaction index that cannot score honestly refuses to be created; a judge that times out returns the results already found. The dividing line is whether a degraded result can be *detected later*. A wrong vector cannot; a missing rerank can.
2. **Never fake a signal.** There is no hashed-token projection standing in for token embeddings, no "success" outcome self-assessed by the model that produced it, and no faithfulness score that ignores numbers. Where the honest answer is "unavailable", the system says so in the response metadata rather than substituting something plausible.
3. **The embedding model is the contract.** Chunk sizes come from the model's config, not from constants; every dataset records an embedder fingerprint so a mismatch warns instead of silently mixing spaces; an alias keeps old dataset ids resolvable across an FP8 swap. Change the embedder and you change the unit everything else is measured in.
4. **Expensive things are opt-in and previewable.** Contextual retrieval, agentic retrieval, late interaction, watched sources, backups, the SSO stack — all default off, all render nothing when off (so an untouched deployment is byte-identical to one that never had the feature), and the ones that cost LLM calls expose a cost estimate before you flip them.
5. **One identity path.** Every credential — API key, per-user registry key, OIDC JWT, SSO session cookie, trusted proxy header — is an *envelope* that resolves through the same fail-closed registry lookup. No credential type creates a second path to a dataset, and none can escalate by presenting itself.
6. **The deployment is a values file.** Nothing site-specific is compiled in, patched in, or edited after render. If a decision cannot be expressed as a value, it is documented as a prerequisite instead (see [DEPLOYMENT.md § 2](DEPLOYMENT.md#2-prerequisites)).

| Theme | Where it is explained |
|---|---|
| Formats, chunking, media tiers | [Format-by-Format Processing](#format-by-format-processing), [Token-Based Chunking](#token-based-chunking), [Three-Tier Media Schema](#three-tier-media-schema) |
| Retrieval: hybrid, filters, contextual, agentic, late interaction | [Retrieval](#retrieval) |
| Models: embedding, reranking, generation | [Embedding](#embedding), [Reranker](#reranker-separate-model-class), [LLM Generation](#llm-generation) |
| Memory: long-term, procedural, lifecycle, short-term | [Long-term memory and the memory lifecycle](#long-term-memory-procedural-memory-and-the-memory-lifecycle), [Short-Term Memory](#short-term-memory-session-scoped-ephemeral-datasets-opt-in) |
| Identity and access | [Security](#security) |
| Grounding measurement | [Faithfulness evaluation](#faithfulness-evaluation) |
| Surfaces: REST, MCP, UI, metrics | [API Server](#api-server), [MCP Server](#mcp-server), [Observability](#observability-prometheus-metrics), [Upload UX](#upload-ux) |

---

## Archive Formats

| Format | Backend |
|--------|---------|
| `.zip` | `zipfile` (stdlib) |
| `.tar`, `.tar.gz`/`.tgz`, `.tar.bz2`/`.tbz2`, `.tar.xz`/`.txz` | `tarfile` (stdlib) |
| `.rar` | `rarfile` or `unrar` CLI fallback |

**Flow:**
1. Extract to a temp directory using the appropriate backend.
2. Walk the extracted tree and dispatch each contained file to its dedicated processor (PDF → PDFProcessor, image → ImageProcessor, etc.).
3. Nested archives are extracted recursively up to `max_depth=3`.
4. Unknown file types are skipped; all `source` fields reference the original archive path.
5. Each file type follows its own processing pipeline below.
6. **URL archives**: when ingested via URL, archives are extracted from the temp download without copying to PVC; the original URL is the canonical source.

---

## Three-Tier Media Schema

Media files are stored at three quality tiers to balance fidelity, storage, and processing cost:

| Tier | Key in Qdrant | Image limit | Video limit | Format | Consumer |
|------|---------------|-------------|-------------|--------|----------|
| 1 — Full quality | `original_image` / `original_video` | None (raw upload) | None (raw upload) | `file://` PVC path | Available on demand |
| 2 — Preprocessed | `preprocessed_image` / `preprocessed_video` | `1920×1080` px | `1280×720` @ 24 fps | `file://` PVC path | Base LLM (display links), frontend |
| 3 — Model-ready | `image` / `video` | `720×720` px | `720×720` segments @ 1 fps, ≤5×720² total px | Base64 data URL in Qdrant | Reranker, VLM, embedder |

**Tier 1** is the original file copied to PVC by `_store_file()`. It is referenced by `original_*` keys only when it differs from tier 2 (i.e. the file was large enough to require preprocessing). Previously this file was orphaned; it is now linked so users can request full quality on demand.

**Tier 2** is produced by `_preprocess_image_file()` / `_preprocess_video_file()` which create a `*_preprocessed` sibling on PVC. Images are downscaled (LANCZOS, aspect-preserving) via PIL; videos are transcoded via ffmpeg (libx264 CRF 28, AAC 128k, `+faststart`). Files within the limits are returned unchanged (tier 1 = tier 2).

**Tier 3** is produced by `ImageProcessor` / `VideoProcessor` at ingest time and stored directly as a base64 data URL in the Qdrant payload. The reranker and VLM consume these data URLs directly — no file I/O, no client-side re-resizing. The embedding endpoint's server-side `mm_processor_kwargs` (max_pixels=720×720) is a no-op on data that is already at tier 3 — which is why the client stops sending the field at all unless `MODEL_SEND_MM_PROCESSOR_KWARGS` opts in, and even then sends only the keys it did not already enforce (`min_pixels`; the pixel and frame budgets are dropped — see [CONFIGURATION.md](CONFIGURATION.md)).

`_strip_media_payloads()` intentionally **does not** strip tier-3 `image`/`video` keys — the data URLs stay in Qdrant. Only `audio` and tier-1/2 `preprocessed_*`/`original_*` keys are stripped (as a safety net, since they should already be `file://` refs).

### Migration

Existing Qdrant points (ingested before the three-tier schema) can be migrated via:

```
POST /api/admin/datasets/{name}/migrate-tier-schema
```

The migration is idempotent and:
- Renames `original_video` → `preprocessed_video` (old tier-2 key name)
- Derives `preprocessed_image` from `source` when missing
- Reverse-engineers tier-1 `original_*` paths by stripping the `_preprocessed` suffix
- Converts `image`/`video` `file://` refs to tier-3 base64 data URLs (images are resized; videos > 8 MB are skipped to avoid bloating Qdrant)

---

## Format-by-Format Processing

### PDF — Page-by-Page Text + Chart/Figure Extraction + Noise Filtering

**Library:** PyMuPDF (`pymupdf`)

**Three extraction levels:**

| Level | Output | Use |
|-------|--------|-----|
| `extract_pages()` | Per-page text + all embedded images as data URLs | Simple page-by-page |
| `extract_text_blocks()` | Block-level text with bounding boxes + nearby image detection | Spatial layout analysis |
| `extract_chunks()` | Chunked text with attached images (full list) | Backward-compatible ingestion |
| `extract_chunks_iter()` | **Generator** — yields chunks page-by-page | **Primary ingestion method** |

**Chunking flow:**
1. Each page is extracted via `page.get_text()` for text and `page.get_images()` with `doc.extract_image()` for embedded images.
2. Text blocks are grouped up to `chunk_size` tokens (default 2048) per chunk.
3. The last `chunk_overlap` tokens (default 256) of the previous chunk are carried forward into the next (across pages).
4. **Image proximity**: images within `_HORIZONTAL_PROXIMITY_PX=60` or `_VERTICAL_PROXIMITY_PX=120` of a text block are attached to that chunk as `image` entries (data URLs).
5. Standalone image blocks (no nearby text) are emitted as separate documents with `[Image on page N]` as text.
6. Images are deduplicated across chunks on the same page.
7. **Noise filtering**: reference lists, author lists, and tables of contents are auto-detected via heuristics and skipped.
8. Output: `{"text": "...", "image": ["data:image/...;base64,..."], "source": "...", "page": N}`
9. **OCR fallback (scanned pages)**: pages carrying images but an empty text layer are rasterized at `OCR_DPI` (default 150) and OCR'd through the **tesseract CLI** (no python binding — same subprocess pattern as ffmpeg/unrar); the recognised text becomes the page's text blocks tagged `[OCR page N]`, so scanned archives become text-searchable and feed the BM25 lane. Opt-in per dataset (`ocr: true`
   on create/PATCH, default off — OCR on a big scan is expensive); when the binary is absent the fallback silently skips (VLM caption twins remain the no-tesseract path). Env: `OCR_LANG` (eng), `OCR_DPI`, `OCR_TIMEOUT_S`. New datasets default to the server-wide `RAG_OCR_DEFAULT` (chart values `rag.ocr`, default false); an explicit `ocr` in the create/PATCH body always wins.

**Incremental extraction**: `extract_chunks_iter()` is a generator that opens the PDF once and yields chunks page-by-page. Overlap state carries between pages so cross-page chunking is identical to the list version. The batch ingestion pipeline uses this generator to hand off sub-batches to the embedding consumer **while later pages are still being extracted**, enabling concurrent extraction +
embedding for large PDFs (e.g. 8k+ pages).

---

### Image — Resize → Data URL

**Library:** PIL (Pillow)

**Flow:**
1. Read local file bytes; guess MIME type via `mimetypes`.
2. Resize with PIL LANCZOS downscale so `width × height ≤ max_pixels` (default 720×720), preserving aspect ratio.
3. Encode as `data:{mime};base64,{b64}` data URL.
4. Text default: `[Image: {filename}]`.
5. HTTP(S) URLs are downloaded to temp files and processed through full resizing (remote URLs are not passed through untouched).
6. Output: `{"text": "[Image: photo.jpg]", "image": "data:image/jpeg;base64,...", "source": "/path/to/photo.jpg"}`
7. **Media persistence**: tier-3 data URLs are kept in Qdrant (consumed directly by reranker/VLM). Tier-2 `preprocessed_image` `file://` refs are produced for PDF-extracted images via `_save_doc_media()`. Tier-1 `original_image` refs are set when the file was preprocessed.

---

### Video — Overlapping Segments, Transcode

**Dependencies:** `ffmpeg` (system binary), `ffprobe`

**Parameters:** `fps=1.0, max_pixels=720×720, segment_seconds=32, overlap_seconds=4`

**Flow:**
1. Segment the video into overlapping windows: stride = `segment_seconds - overlap_seconds` = 28s (32s window, 4s overlap).
2. Segments shorter than `overlap_seconds` are skipped.
3. Each segment is transcoded **in memory** (no temp files) via ffmpeg pipe:
   ```
   ffmpeg -v error -ss {start} -t {duration} -i {input}
          -vf fps={fps},scale={new_w}:{new_h}
          -f mp4 -movflags frag_keyframe+empty_moov
          -vcodec libx264 -preset fast -crf 28 -
   ```
4. **Pixel budget**: If `total_pixels > 0`, the effective per-frame max is `min(max_pixels, total_pixels / num_frames)` to stay within the VLM's total pixel limit.
5. Scale is computed dynamically from the source aspect ratio.
6. Text format: `[Video: {name}] [{start}s – {end}s]`
7. Output: `{"text": "[Video: game.mkv] [0s – 32s]", "video": "data:video/mp4;base64,...", "source": "...", "timestamp_start": 0.0, "timestamp_end": 32.0}`

---

### Audio — Segmentation, Base64 Data URL

No dedicated processor file; handled inline in `dataset_manager.py`.

**Flow:**
1. Read raw file bytes.
2. Guess MIME type via `mimetypes`.
3. Base64 encode to `data:{mime};base64,{b64}`.
4. **Segmentation**: files larger than 5 MiB are split via ffmpeg's segment muxer into byte-budgeted segments; each segment becomes a separate document with `segment_index` and a label like `"foo.mp3 — segment 1/3"`.
5. Text: `[Audio: {filename}]`
6. Output: `{"text": "[Audio: recording.mp3]", "audio": "data:audio/mpeg;base64,...", "source": "/path/to/audio.mp3"}`

---

### Text / Markdown — Markdown-Aware Chunking

**Parameters:** `chunk_size` (dynamic, default 2048), `chunk_overlap` (default 256), `strip_markdown=False`

**Flow:**
1. **Heading detection**: splits on `^#{1,6}\s+(.+)$` to find section boundaries.
2. Small sections under the same parent heading are merged; oversized sections are split further.
3. **`_split_oversized()`**: tries paragraph boundaries first, falls back to character-level with word-boundary awareness.
4. **`_split_by_chars()`**: character-level split with overlap, breaking at word boundaries when possible.
5. **`_strip_md_formatting()`**: optionally removes `**bold**`, `__italic__`, `[links](url)`, `![images]`, `> blockquotes`, `- lists`, `| tables`, etc.
6. Output: `{"text": "...", "source": "...", "chunk_index": N}`

---

### JSON — Flatten → Key:Value Lines, Chunk by Top-Level Keys

**Parameters:** `code_chunk_size` (dynamic, default 8192), `code_chunk_overlap` (default 512), `flatten=True`, `separator="."`

**Flow:**
1. **Flatten**: `_flatten_json()` recursively converts nested JSON to `key.path: value` lines. Arrays are indexed numerically (`items.0.name`, `items.1.name`).
2. Top-level arrays: each array element becomes a separate document.
3. Large objects: chunked by top-level keys, grouping keys until `code_chunk_size` is reached.
4. Single oversized entries (e.g., a very long string value): split via `TextProcessor._split_text()`.
5. Metadata: `json_path` tracks the JSONPath expression (`$.records[0]`).
6. Output: `{"text": "name: Aurora\nlocation: Norway\n...", "source": "...", "json_path": "$.records[0]"}`

---

### Tables — Each Row → JSON String

| Format | Reader |
|--------|--------|
| `.csv`, `.tsv` | `csv.DictReader` (stdlib), UTF-8-BOM aware |
| `.xlsx`, `.xls` | `pandas.read_excel(engine='openpyxl')` |
| `.ods` | `pandas.read_excel(engine='odf')` |

**Parameters:** `chunk_size=8192, chunk_overlap=0, rows_per_doc=0`

**Flow:**
1. Each row is serialized as a compact JSON string: `json.dumps(row, ensure_ascii=False, default=str)`.
2. **Row grouping**:
   - `rows_per_doc > 0`: fixed-size row groups (e.g., 50 rows per document).
   - Default: character-budget grouping up to `chunk_size`, with optional `chunk_overlap` measured in rows.
3. Header row is repeated at the top of each group for context.
4. Output: `{"text": '{"Name": "Alice", "Age": "30"}\n\n{"Name": "Bob", "Age": "25"}', "source": "...", "row_index": N}`

---

### Code — Syntax-Aware Chunking, Function Boundaries

**Supported languages (16):** Python, JavaScript, TypeScript, Java, C++, C, C#, Go, Rust, Ruby, Swift, PHP, Kotlin, Scala, Shell, R (plus fallback patterns for unlisted extensions like `.pyw`, `.jsx`, `.mjs`, `.cjs`, `.tsx`, `.h`, `.hpp`).

**Parameters:** `code_chunk_size` (dynamic, default 8192), `code_chunk_overlap` (default 512), `add_language_annotation=True`

**Flow:**
1. **Language detection**: mapped from file extension; defines per-language regex patterns for top-level definitions:
   - **Python**: `def`, `class`, `@decorator`
   - **JS/TS**: `function`, `class`, `const/let/var = =>`, `export function`
   - **Java**: `class`, `interface`, `enum`, `record`, method signatures
   - etc.
2. **`_split_by_definitions()`**: splits code at definition boundaries. Each section is tagged with the definition name. False matches inside comments (`#`, `//`, `/*`) are skipped.
3. **`_build_chunks()`**: adjacent sections are merged up to `code_chunk_size`. Oversized single definitions (e.g., a 5000-line class) are split by line.
4. Optional `[Language: python]` annotation is prepended to each chunk.
5. Output: `{"text": "[Language: python]\ndef foo():\n    return 42\n", "source": "/path/to/file.py"}`

---

### Office Documents — Text + Inline Images

| Format | Library |
|--------|---------|
| `.docx` | `python-docx` |
| `.pptx` | `python-pptx` |
| `.odt`, `.odp` | `odfpy` |

**Parameters:** `chunk_size` (dynamic, default 2048), `chunk_overlap` (default 256)

**Flow:**

**DOCX:**
1. Extract inline images from relationships (`reltype == RT.IMAGE`).
2. Iterate paragraphs, traversing XML for `w:drawing` → `a:blip` to find inline images.
3. Tables are extracted as `cell1 | cell2 | ...` lines.
4. Paragraphs are grouped into chunks up to `chunk_size`; images are deduplicated.

**PPTX:**
1. Per-slide: collect all text frames and picture shapes (`MSO_SHAPE_TYPE.PICTURE`).
2. Each slide becomes one document with optional `image` list (data URLs).
3. Images are extracted via `shape.image.blob` → `data:{mime};base64,{b64}`.

**ODT/ODP:**
1. Text-only (no image extraction for ODF format).
2. Paragraphs and tables are extracted per-document / per-slide.

4. Output: `{"text": "...", "source": "...", "image": ["data:...", ...], "slide": N}`

---

### HTML — Tag Stripping, Heading-Aware Chunking

**Library:** BeautifulSoup (`html.parser`)

**Parameters:** `chunk_size` (dynamic, default 2048), `chunk_overlap` (default 256), `include_links=True`, `include_images=True`

**Flow:**
1. Parsed with BeautifulSoup; elements are converted to plain text:
   - `<p>` → plain text
   - `<ul>/<ol>` → `- item` list format
   - `<blockquote>` → `> text`
   - `<pre>` → verbatim
   - `<table>` → `| cell1 | cell2 |` format
   - `<img>` → `[Image: alt](src)` (when `include_images=True`)
   - `<a>` → `text (url)` (when `include_links=True`)
2. **Stripped**: `<script>`, `<style>`, `<nav>`, `<footer>`, `<header>`, `<noscript>`.
3. **Heading-aware splitting**: splits at `<h1>`–`<h6>` boundaries; page title is prepended.
4. Chunking is delegated to `TextProcessor` (markdown-aware mode).
5. Output: `{"text": "Title: My Page\n\nHeading 1\n...", "source": "..."}`

---

### XML / YAML — Parse → Flatten → Key:Value Lines

**XMLProcessor:**
1. Parse via `xml.etree.ElementTree.fromstring()`.
2. Recursive `_xml_to_dict()` converts to nested dicts/lists:
   - Attributes prefixed with `@` (e.g., `@id="42"`).
   - Text content stored under `#text`.
   - Repeated tags become lists.
3. `_flatten_xml()` (reuses JSONProcessor's `_flatten_json()`) renders as `key: value` lines.
4. Large XMLs chunked by top-level children; oversized children split via `TextProcessor`.

**YAMLProcessor:**
1. `yaml.safe_load()` → parsed dict/list.
2. Delegates to `JSONProcessor.process_data()` with the same flatten/chunk logic.

3. Output: `{"text": "@id: 42\n#text: Hello\nchild.name: World\n", "source": "..."}`

---

### Jupyter Notebooks — Per-Cell Extraction

**Parameters:** `chunk_size` (dynamic, default 2048), `chunk_overlap` (default 256), `strip_markdown=False`, `include_code=True`, `include_outputs=True`

**Flow:**
1. **Markdown cells**: raw text (optionally strip markdown formatting).
2. **Code cells**:
   - Source wrapped in ` ```{lang}\n...\n``` `.
   - Outputs captured:
     - `stream` → stdout/stderr text
     - `execute_result` / `display_data` → text/plain/html/markdown + images (PNG/JPEG/GIF as data URLs)
     - `error` → `[Error: {ename}: {evalue}]`
3. **Raw cells**: source text as-is.
4. Consecutive cells of the same type are merged up to `chunk_size`; images accumulated.
5. Metadata: `cell_type` (`markdown`, `code`, `raw`).
6. Output: `{"text": "```python\nprint('hello')\n```\n\nhello", "source": "...", "image": ["data:image/png;base64,..."], "cell_type": "code", "chunk_index": N}`

---

### EPUB E-Books — Chapter Extraction, Inline Images

**Parameters:** `chunk_size` (dynamic, default 2048), `chunk_overlap` (default 256), `extract_images=True`

**Flow:**
1. Open EPUB as a zipfile; parse `META-INF/container.xml` to find the OPF manifest.
2. Read spine (reading order) from `<spine>` + `<itemref>`; map `id` → `href` from `<manifest>`.
3. For each spine item:
   - Read HTML content; strip HTML tags via regex (`<[^>]+>` → space).
   - Extract images: find `<img src="...">`, read from zip, convert to `data:{mime};base64,{b64}`.
   - Supported image MIME types: PNG, JPEG, GIF, WebP, SVG.
4. Chapters are merged up to `chunk_size`; images deduplicated.
5. Output: `{"text": "Chapter 1 text...", "source": "...", "image": ["data:image/png;base64,..."], "chunk_index": N}`

---

### Log Files — Timestamp/Severity Parsing, JSON-Lines Support

**Parameters:** `chunk_size=8192, chunk_overlap=0, max_entries_per_chunk=0`

**Flow:**
1. **Format detection**: auto-detects JSON-lines if >50% of the first 50 lines start with `{`.
2. **Structured log parsing** with regex patterns:
   - **Syslog**: `^(\w{3}\s+\d+\s+\d{2}:\d{2}:\d{2})\s+(\S+)\s+(\S+)\s*(\S*)?\s*:?\s*(.*)`
   - **ISO-8601 timestamps**: `^\d{4}[-/]\d{2}[-/]\d{2}[T ]\d{2}:\d{2}:\d{2}`
   - **Severity levels**: `TRACE`, `DEBUG`, `INFO`, `WARN(ING)`, `ERROR`, `FATAL`, `CRITICAL`
3. **JSON-lines**: each line parsed as JSON; extracts `message`/`msg`/`event` as primary text; `timestamp`/`time`/`ts`/`@timestamp` and `severity`/`level`/`loglevel` as metadata.
4. **Entry grouping**: new entry detection by timestamp/severity pattern matching; continuation lines merged.
5. **Chunking**: entries grouped by character budget or `max_entries_per_chunk`; overlapping supported.
6. Metadata: `timestamp_start`, `timestamp_end`, `severities` (set of observed severity levels).
7. Output: `{"text": "2024-01-01 12:00:00 ERROR Server crash\n...", "source": "...", "timestamp_start": "2024-01-01 12:00:00", "timestamp_end": "2024-01-01 12:00:05", "severities": ["ERROR"], "chunk_index": N}`

---

## Token-Based Chunking

When a HuggingFace tokenizer is bundled (`tokenizer_type="HuggingFace"`), all text/structured processors use **token counts** instead of character counts for chunk-size budgeting.

**`TokenTextSplitter`** (`utils/token_text_splitter.py`):
- Uses standalone HuggingFace `tokenizers` library (Rust, CPU-only — no PyTorch needed).
- `from_bundled()`: locates `tokenizer.json` via the `RAG_TOKENIZER_PATH` env var (override) or an upward search from `utils/` through the package, `src/` root, and application root (covers the Docker layout where the file lives at `/app/tokenizer.json`); returns `None` and logs a warning if missing (callers fall back to character-based chunking).
- `count_tokens()`: `len(tokenizer.encode(text).ids)`.
- `split_text()`: token-boundary splitting with a 10% net-new tail merge (tiny final chunks fold into the previous) and a `chunk_size // 4` minimum-tail backfill (512 tokens for text, 2048 for code) so no standalone final chunk is smaller than the floor.
- `merge_until_budget()`: merges fragments into groups fitting `chunk_size` tokens; carries overlap from the last fragment of the previous group.
- `overlap_text()`: returns last `chunk_overlap` tokens decoded back.

**Dual-budget system:**
- `EmbeddingModel.text_splitter` — uses `chunk_size`/`chunk_overlap` (defaults 2048/256).
- `EmbeddingModel.code_text_splitter` — uses `code_chunk_size`/`code_chunk_overlap` (defaults 8192/512).
- Structured types (code, json, xml, yaml) use the `code_*` splitter; everything else uses the general splitter.

**Bundled tokenizer**: The Dockerfile pre-downloads `tokenizer.json` from `huggingface.co/Qwen/Qwen3-VL-Embedding-8B` into `/app/tokenizer.json` at build time, enabling token-count chunking without runtime download.

---

## Embedding

**Model:** Qwen3-VL-Embedding-8B (4096-dimensional) — class `EmbeddingModel`

**Native modalities:** text, image, video

**Audio handling:** Audio is not natively supported by the embedder. The **Preprocessor** converts audio → text via ASR (Cohere Transcribe 2.0) before embedding.

**Image/video handling:** Images and videos in retrieved documents can be passed through to the LLM natively (if the LLM supports them) or converted to text descriptions via a VLM (Gemma 4 31B) by the **Postprocessor**.

**Input conversion** (`InputConversion` in `model_adapters.py`):
- Accepts plain strings, bare media URLs (auto-detected), data URIs, local file paths, and dicts with `text`/`image`/`video`/`audio` keys.
- Bare-URL auto-detection supports `data:` URIs, local files (magic-byte sniffing via `_detect_media_type`), and remote URLs (via `mimetypes`).
- Media-only docs get an auto-inserted label like `[Image & Video media]` to avoid degenerate duplicate embeddings.
- Media fetched in parallel; video frames extracted client-side (PyAV-first, ffmpeg-subprocess fallback) when `max_video_frames > 0`.
- Images resized via PIL LANCZOS to `width × height ≤ max_pixels`.
- Conversational wrapper added (system/user/assistant) with instruction `"Represent the user's input."`.

**Text-only batch embedding**: Text-only documents (no media keys or unsupported modalities) are batched into a single `POST /v1/embeddings` request using the `input: [str1, str2, ...]` format. Each text is pre-formatted with the Qwen3-VL chat template on the client side (`_fmt_chat_template`), producing the same token sequence the server would generate from the `messages` format. This reduces N
HTTP requests to 1 for text-only docs (typically ~60 of 64 docs per sub-batch). Multimodal docs still use individual `messages` requests, concurrent via `asyncio.gather`. Both paths run concurrently. Embeddings are >0.996 cosine similar to the per-doc `messages` format — within embedding noise.

**Embedding count guard**: After `aembed_documents`, the returned embedding count is checked against the document count. If they differ (e.g. API returned fewer vectors), a warning is logged and both lists are truncated to the shorter length to prevent silent data loss from `zip()`.

**Media processor kwargs** (shared with reranker): `fps=1.0, max_frames=64, min_pixels=4096, max_pixels=720×720, total_pixels=5×720×720`.

**Deduplication:**
- **File-level**: SHA-256 hash of input files; duplicates are skipped before copying to PVC. Tracked in `.hashes.json` per dataset.
- **Vector-level**: cosine similarity > 0.995 against existing vectors — skipped before insertion. Uses a **single batched `query_batch_points` call** per sub-batch (1 HTTP request instead of 64 individual queries). The `score_threshold` is enforced server-side by Qdrant, so only matches above the threshold are returned. The InMemoryVectorStore path uses vectorised numpy cosine similarity (N×M
  matrix in one shot). The threshold is tunable via the `RAG_DEDUP_THRESHOLD` env var.

**Dual-embedding ("twin") ingest:** A multimodal doc gets a *second* embedding ("twin") at ingest time so both visual and text queries can retrieve it. Every twin is tagged `_twin=True` and shares its parent's `(source, page, chunk_index, time-window)` identity so the retrieval dedup can collapse it when the parent also appears in the results (the parent always carries the media); a twin that
matches alone is kept. The time-window component (`timestamp_start`/`timestamp_end`) keeps different segments of the same video from collapsing with each other.

| Doc kind | Base embedding (primary) | Twin embedding |
|----------|--------------------------|----------------|
| Real extracted text + media (e.g. a PDF page) | text + media + caption | **Text-only twin** — same text, media stripped from the embedding input (media kept in the stored payload) |
| Pure media + caption (image/video/audio) | **Media only** — caption lines stripped from the embedding input so the vector keys off the raw media | **Caption twin** — the same media embedded together with the VLM/ASR caption text, so caption wording is searchable |
| Pure media, no caption | Media only | none — nothing for a twin to add |
| Media the embedder doesn't support (e.g. audio) but a VLM/ASR exists | Caption text only — the Preprocessor converts the media to caption text (the media stays in the stored payload as a viewable `file://` ref) | none (the caption text embedding is the caption-only path) |
| Media **neither** the embedder nor VLM/ASR can handle | **Dropped** — the media key is removed and the whole sample is **omitted** (logged + surfaced as an ingest warning) | — |

**Unified "skip entirely" rule** (applies uniformly to audio, image and video): any media the embedder can't ingest and that no VLM/ASR can convert to text is removed; if nothing embeddable remains (no supported media, no caption text, no real extracted text) the document is omitted entirely — a bare `[Video: x.mp4] [0s–32s]` placeholder does not count as content. A doc that also carries
embeddable content keeps it (e.g. real text with an unconvertible image → the image is dropped, the text is embedded).

**On-disk cleanup:** when every document a file produced is dropped, the stored copy in `files/` (and its `*_preprocessed` tier-2 sibling) is deleted and its content-hash entry forgotten, so a file that can never be used does not sit on the PVC forever. Deleting is guarded: it only happens when no Qdrant point references the file's `source`, so nothing already retrievable is orphaned. The warning
"Removed unreferenced file (…)" is surfaced to the UI alongside the drop warnings.

Caption twins are created only when the embedder supports the doc's media modality **and** a caption line is present (`[Image description]`, `[Video description]`, `[Audio transcription]`, `[Video audio transcription]`). Gating lives in `_media_caption_twin_needed()` and the embedding-input splitting in `_strip_embed_caption()` (both in `rag_system.py`); see `tests/full_pipeline/test_twins.py` for
the offline ingest tests that assert base vs twin embedding inputs.

**Media payload stripping:** After embedding and storage, base64 data URLs in Qdrant payloads are replaced with lightweight `file://` PVC paths to reduce storage size. Existing valid `file://` refs are left alone; remote URLs (`http://`/`https://`/`s3://`) are kept as-is.

**Batch ingestion**:
- Producer-consumer pipeline with background daemon thread.
- **Consumer crash resilience**: the consumer thread is wrapped in a top-level try/except. If it crashes unexpectedly, the error is propagated back to the caller as `{"status": "error", "error": ...}` instead of silently returning success with incomplete results.
- `batch_score=128.0` (2.56 MB ≈ 1.0 score) bounds embedding API payload size.
- **Generalized retry** (`retry_call` / `retry_async_call` in `general_tools.py`): 3 attempts with linear backoff; longer delays for connection errors. Used by S3 downloads, S3 prefix listing, and the embedding consumer.
- Progress callback events: `preprocessing`, `preprocessed` (includes `total` estimated chunk count), `embedding` (includes `chunks` sub-batch size), `complete`, `error` — collected into the batch job's event list and polled by the frontend via `GET /api/datasets/{name}/upload-status/{job_id}`.
- **Ingest warnings surface to the UI**: whenever media is dropped (neither the embedder nor a VLM/ASR supports it), ASR/VLM is unavailable, or a caption is skipped, a per-request warning is collected and returned as `warnings` — in the single-file / `POST /documents` response bodies and in the batch job result the frontend polls (rendered as "⚠ N caption(s) skipped: …"). The collector
  (`_ingest_warnings`) is a contextvar that `api_server._submit_with_context` propagates into the worker threads and background loop (plain `run_in_executor` would drop it).

**Sub-batched embed → dedup → upsert**:
- Documents are processed in sub-batches of ~64 (the embedder's `chunk_size`).
- Each sub-batch: embed → dedup → upsert → release. Embeddings and Document objects are freed after each upsert rather than accumulating for the full set.
- Media resize, audio splitting, and audio payload replacement happen **per sub-batch** (not upfront), bounding peak memory for large ingests.
- Data lands in Qdrant incrementally — queryable mid-ingest.

**Incremental PDF extraction**:
- `extract_chunks_iter()` generator yields chunks page-by-page.
- The batch producer hands sub-batches to the embedding consumer as soon as they're extracted, enabling concurrent extraction + embedding.
- For large PDFs (8k+ pages), embeddings start within seconds rather than waiting for full extraction.

---

## Retrieval

1. Query is embedded using the same Qwen3-VL-Embedding-8B model.
2. Similarity search in Qdrant returns `top_k` (default 10) results — **hybrid dense + BM25 with server-side RRF fusion** on hybrid-capable collections (see below), flat dense cosine on legacy ones.
3. Optional **Qwen3-VL-Reranker-8B** cross-encoder reranks the results; final count truncated to `reranker_top_k`.
4. **Score breakdown**: each result exposes a rounded `score` plus `score_kind` (`reranker` | `rrf` | `cosine`) labelling what it is, and — on a reranked hit — the components separately: `reranker_score`, and the pre-rerank score as `embedding_score` (dense lane) or `retrieval_score` (hybrid lane).

### Metadata-filtered search

Search results can be narrowed server-side (AND-combined `Filter` applied in Qdrant *before* ranking) via an optional filter dict on every search surface — REST `GET/POST /api/datasets/{name}/search`, MCP `search_dataset`, and federated `search_datasets` / `POST /api/search`:

| Key | Matches | Payload field |
|-----|---------|---------------|
| `file_types` | one of the `_classify_file` labels (`pdf`, `image`, `video`, `audio`, `text`, `json`, `table`, `code`, `office`, `html`, `xml`, `yaml`, `notebook`, `ebook`, `log`, `unknown`) | `metadata.file_type` (stamped from the document source at ingest; backfilled onto older datasets by the admin endpoint below) |
| `severities` | any observed severity (`ERROR`, `WARN`, ...) | `metadata.severities` |
| `source_prefix` | stored source path startswith (Qdrant `MatchPrefix`) | `metadata.source` |
| `date_from` / `date_to` | `timestamp_start` within an ISO-8601 datetime range (log entries and timestamped documents; media segments carry float seconds and never match) | `metadata.timestamp_start` |

Payload indexes (`file_type`/`severities`/`source` keyword, `timestamp_start` datetime) are created for new collections automatically; existing collections get them (plus the `file_type` backfill) via the idempotent `POST /api/admin/datasets/{name}/backfill-search-metadata` endpoint. The builder (`build_payload_filter` / `filters_to_predicate` in `vector_store.py`) validates dates (→
400/ToolError) and ignores unknown keys.

### Hybrid dense + BM25 (RRF fusion)

Dense cosine retrieval is weakest exactly where this corpus is strongest — code identifiers, log error codes, JSON/YAML keys. New collections therefore carry a **second, sparse `bm25` vector** alongside the named `dense` vector (schema `schema_version: 2` in `meta.json`):

- **Ingest**: every document with real text — or caption text for media docs; bare `[Image: x]` placeholders are skipped — gets a BM25-weighted sparse vector (`SparseVector`) stored next to the dense one. Document frequencies live in a per-dataset `files/.bm25_stats.json` sidecar (same cross-process-lock pattern as `.hashes.json`), persisted once per ingest; delete paths (`delete_document(s)`,
  session-history replacement, S3 pruning) decrement it best-effort so session churn cannot inflate df forever. Tokenization uses the bundled Qwen `tokenizer.json` (`utils/bm25.py`; stdlib-regex fallback in dev checkouts).
- **Query**: text queries run `prefetch=[dense, sparse]` + `FusionQuery(RRF)` in Qdrant — one round-trip, batcher semantics unchanged (per-request fusion). Multimodal queries stay dense-only (no lexical lane for pixels). The filter dict is pushed into both prefetches.
- **Weighted RRF (per-dataset defaults)**: each lane's rank positions can be tilted with per-dataset weights — `meta.json` gains `rrf: {dense_weight, sparse_weight, k}` (settable at create time via `POST /api/datasets {"rrf": …}`, later via `PATCH /api/datasets/{name}`, and from the home page's dataset form). Rank-space tilt, NOT a score multiplier: qdrant scores each lane `1/((pos+1)/w + k − 1)` — trust the order, not the magnitude. Resolution order per search: explicit caller override (`dense_weight`/`sparse_weight`/`k` on the REST/MCP search surfaces) **>** dataset default **>** global default (1.0/1.0, unpinned k). A dataset default equal to the global default is stored as *absent* and behaves byte-identically to before (the request keeps the unpinned `FusionQuery` form — pinning k would silently change rank arithmetic). The response's `rrf` block (`{dense, sparse, k, applied}`) reports the EFFECTIVE parameters; `applied=false` on dense-degraded searches. Multimodal (vector-only) queries ignore weights (no fusion to weight). **Federated search ignores per-dataset defaults by ruling** — one merged pool cannot honour differing per-dataset weights; only an explicit caller override may apply there (the federated surfaces deliberately take no weight parameters in this slice). Deployment-level create-time default: `rag.rrfDefault` chart values (`RAG_RRF_DEFAULT` env, `dense,sparse[,k]`) stamp NEW datasets when enabled — disabled by default, existing datasets untouched.
- **Knobs/behaviour**: `RAG_HYBRID_SEARCH` (default on) gates the lane's *behaviour*, not the schema; `RAG_BM25_K1` (1.5), `RAG_BM25_B` (0.75). Local/embedded Qdrant supports RRF (verified); if a server rejects fusion, the store degrades to dense-only once with a warning (strict exception classifier — unrelated errors propagate). `SEARCH_HYBRID` in `/metrics` counts what actually ran.
- **Legacy collections** (unnamed default vector) keep flat dense search; their first touch logs a one-time "recreate to enable hybrid" nudge — rebuild via the Recreate button / `POST /api/admin/datasets/{name}/recreate`.

### Contextual retrieval (ingest-time document context)

Dense and lexical retrieval both degrade on isolated chunks — a mid-document page carries no hint of *which* document it belongs to. Contextual retrieval (DECISIONS.md 2026-09) fixes that at INGEST time: for every chunk that carries real extracted text, one small LLM call (`rag.vlm` — the same text-capable ChatModel the caption path uses; there is deliberately **no new model role**) writes 1–2 sentences of document-level context, and the sentence is prepended to the chunk text as a `[Document context]: …` line **before embedding**. The line travels with the chunk everywhere the text does: the dense vector, the BM25 sparse lane (`_bm25_indexable_text` keeps it — only bare media placeholders are stripped), and the stored payload where the retrieval-time LLM can quote it (visibly labeled, so answers can attribute).

- **Gating (three levels, disabled by default everywhere)**: the chart knob `rag.contextual` (`RAG_CONTEXTUAL_DEFAULT` env) only pre-checks the create form / stamps NEW datasets at create time — a disabled deployment renders no config key and behaves byte-identically; the per-dataset `meta["contextual"]` flag (`create_dataset(contextual=…)` / `PATCH /api/datasets/{name} {"contextual": …}` — rides the caption-flag RAG-cache invalidation) is what actually gates the pipeline; and the module is a no-op without a VLM. An explicit `contextual` in the create body always wins over the env.
- **The honest enable story**: the flag affects NEW ingests only. Re-uploading existing files after enabling hits `.ingested_hashes.json` content dedup — the context changes the embedding, not the file hash — so stored content is NOT re-contextualized by re-upload. **Run Recreate** (`POST /api/admin/datasets/{name}/recreate`) to re-contextualize existing files; mixed context modes inside one dataset are allowed by design.
- **Cost**: one small LLM call per real-text chunk (on 8k-page PDFs at 2048-token chunks that is thousands of calls). `POST /api/admin/datasets/{name}/contextual-preview` returns a LABELED ESTIMATE before the flag flips: live Qdrant point count (×2 for hybrid-capable collections — real-text chunks get text-only twins carrying the same line) × (shared preamble + chunk input + ~80 output tokens) + the configured VLM name; the dashboard shows it as the confirm line next to the checkbox.
- **Prefix caching**: the prompt is `system (constant) + user (doc preamble + chunk)`, and the preamble (filename + first-N-chars excerpt, `RAG_CONTEXTUAL_DIGEST_CHARS`, default 512) is byte-identical for every chunk of one document. Chunks are contextualized per document in producer order (wave-4 sequencer order — never gathered across files), and each document's first call completes before its siblings fan out, so vLLM/SGLang prefix caching absorbs the shared prefix. In-flight calls are bounded by `RAG_CONTEXTUAL_CONCURRENCY` (default 8, `<= 0` unbounded — the `MODEL_EMBED_MAX_CONCURRENCY` semaphore pattern).
- **Skips** (verified interplay gotchas): pure-media docs (no `_has_real_text` — a context line would newly count as real text and flip the text-only-twin gating; media docs already have the caption-twin path), `memory_kind`-tagged docs (memories stay verbatim), and pre-made twins. Raw-document chunks longer than ~6k chars get a prompt-capped excerpt but store the full text.
- **Fail-open**: any LLM error stores the plain chunk, stamps `contextualized: false`, and records a non-fatal ingest warning (the Preprocessor caption-skip discipline) — a VLM outage degrades ingest to un-contextualized, never fails it.
- **Introspectability**: every stored point carries `metadata.contextualized: bool`; `meta.json` records `contextual` next to the embedder fingerprint (`_write_embedder_fingerprint`), and a later mode mismatch WARNS (never errors — mixed-embedding datasets are explicitly permitted; Recreate is the way to make a dataset uniform). **`DATASET_SCHEMA_VERSION` is intentionally NOT bumped** — no collection-shape change; a bump would fire schema-upgrade recreates for every dataset.

---

### Agentic iterative retrieval (opt-in)

One search with one query is the default and stays the default. Agentic retrieval wraps an OPT-IN loop around it: **retrieve → judge → rewrite → retrieve**, bounded three ways so it cannot run away.

- **Bounding**: `max_rounds` (default 2, hard cap `MAX_AGENTIC_ROUNDS = 8`), `max_total_searches` (default 4, cap 16), and a repeated-rewrite guard — a judge that proposes the same rewrite twice ends the loop. A round that adds no NEW document id also ends it.
- **FAIL-OPEN is the contract**: a judge that raises, times out (`judge_timeout_s`, default 10 s), returns None, returns a string, or returns a dict with the wrong keys **stops the loop and returns the results already collected**, with a `stop_reason` naming what happened. The loop never raises into retrieval and never spins. A judge failure can therefore cost latency, never availability.
- **Injectable judge**: `run_agentic_retrieval(query, search_fn, judge_fn, config)` takes plain callables (sync or async), so the whole loop is testable offline with fakes. `build_chat_judge` is the only place that touches a model.
- **Trace**: every response carries `metadata["_agentic"]` — rounds, queries, new doc ids, judge verdicts, stop_reason, elapsed. MCP/REST responses expose the same block next to the existing `rrf` block.
- **Surfaces**: MCP `search_dataset(..., agentic=True, agentic_max_rounds=2)`; REST body fields `agentic` / `agentic_max_rounds` on `POST /api/datasets/{name}/search` and `POST /api/search`. A non-boolean `agentic` is REJECTED (400) rather than truthy-coerced — a client sending the string "false" must not silently switch on an LLM-driven loop. The round count is clamped to [1, 8].
- **Cost note**: an agentic request performs up to `max_rounds` searches plus one judge call per round. It is for hard, low-volume queries — not for bulk search.

### Multi-vector late interaction (opt-in, per dataset)

Late interaction (ColBERT-style) keeps one vector per TOKEN instead of one pooled vector per document, and scores a pair as `maxsim(q, d) = (1/|Q|) · Σ_i max_j (q_i · d_j)`. It preserves term-level alignment at a storage cost that is easy to underestimate: one pooled vector per document becomes one vector per token.

- **Storage is computed, not asserted**: 512 tokens at dim 4096 is 512 × 4096 × 4 B = 8,388,608 B per document versus 16,384 B for the pooled vector — 512×. The module exports the arithmetic (`STORAGE_MULTIPLIER_NOTE`) and a test pins that it stays computed.
- **Storage layout**: a SIDECAR collection `<dataset>__late` holding the token matrices, not a new named vector on the dataset collection. The main collection's schema is untouched, so enabling late interaction never requires recreating a dataset.
- **Honest gating — nothing is faked**: the deployment's document embedder is a single-vector OpenAI-style endpoint and cannot produce token embeddings, and this feature refuses to pretend otherwise. There is no hashed-token projection and no splitting of a pooled vector into pseudo-tokens. Enabling requires a token-level embedder (`RAG_TOKEN_EMBEDDER_URL`, `_MODEL`, optional `_API_KEY`, `_TIMEOUT_S`); without one, **enabling fails closed** with a message naming the keys, and an ingest into an enabled dataset fails rather than storing points the late lane could never score. A SEARCH on a late-enabled dataset whose embedder has gone away degrades to dense+BM25 and stamps `metadata["_late"] = "unavailable"` — never silently wrong, never a crash.
- **Scoring**: exact in-process MaxSim over the candidate set (token matrices fetched by candidate id from the sidecar), not an ANN approximation. Bounded by the candidate count, deterministic, and unit-testable with a fake client.
- **Enabling**: MCP `set_late_interaction(dataset_name, enabled, token_dim=None)` or `POST /api/datasets/{name}/late-interaction`. The opt-in is persisted in `meta.json` under `features.late_interaction` (so it survives export/backup/restore) and mirrored to a per-dataset state file the retrieval layer reads. Enabling on a dataset that already has documents reports the **re-ingest requirement** and the document count — the flag cannot retro-fit token matrices onto documents that were never tokenized. The endpoint is a write surface and joined the D26 read-only grant gate; sidecar points are dropped on document delete, dataset delete and recreate.

## Reranker (Separate Model Class)

The reranker is now a **first-class model role** (`RerankerModel`) cleanly separated from `EmbeddingModel`. It no longer carries embedding-specific fields (`embedding_dim`, `chunk_size`, `tokenizer_name`).

**Model:** Qwen3-VL-Reranker-8B — class `RerankerModel` → `MultiModalReranker`

**Two API endpoints** (under a base URL with `/v1` stripped, since `/score` and `/rerank` are non-standard OpenAI endpoints):

| Endpoint | Method | Input | Output |
|----------|--------|-------|--------|
| `/score` | POST `text_1` (query) + `text_2` (documents) | `list[list[float]]` (Q>1) or `list[float]` (Q=1) → raw relevance scores |
| `/rerank` | POST `query` + `documents` | `list[list[dict]]` → ranked dicts with `index` + `relevance_score` |

**RAG integration:** `_arerank_results` attaches `_reranker_score` to each doc dict — plus the doc's incoming score as `_embedding_score` on a dense lane or `_retrieval_score` on a hybrid RRF lane — sorts by reranker score, truncates to `reranker_top_k`.

**Base URL handling:** `MultiModalReranker.__init__` strips `/v1` from the embedder's `base_url` to avoid OpenAI client warnings on the non-standard endpoints.

---

## LLM Generation

Two modes:

- **Text-only LLM (DeepSeek-V4-Flash):** All retrieved modalities are converted to text by the Postprocessor (image/video → VLM description, audio → ASR transcription) before being passed to the model.
- **Multimodal LLM (Gemma 4 31B):** Image and video are passed through natively. Only audio is converted to text.

A routing step can optionally skip RAG entirely if the LLM determines it can answer from its training data.

**RAG generation flow** (`MultiModalRAGSystem.agenerate`):
1. **Routing** (optional): asks the LLM "YES or NO" — if NO, answers directly without retrieval.
2. **Retrieval**: embeds query, similarity search, optional rerank.
3. **Postprocessing decision**: if `use_vlm=True` and retrieved docs contain media unsupported by the LLM → run `Postprocessor`.
4. **Multimodal content building**: assembles OpenAI-compatible content parts (text/image_url/video_url/audio_url); collapses to plain string when all text-only. `file://` paths are converted to inline `data:` URLs for LLM consumption.
5. **Generation**: builds messages (system prompt + user content), calls the LLM.

**Postprocessor fallback links**: When the LLM doesn't support a modality and the conversion model (ASR/VLM) is unavailable, the Postprocessor includes clickable HTTP links in the text so the LLM can share references with the user:
- `[Audio file]: {url}` when ASR is None
- `[Image file]: {url}` when VLM is None
- `[Video file]: {url}` when VLM is None

**Clickable source references**: All source references in context text and multimodal content use `_pvc_to_http_url()` to convert `file://` PVC paths to HTTP URLs via `MEDIA_BASE_URL`, so the LLM always sees clickable links rather than internal storage paths.

**Local vs remote models:** `model_usage` flag (`.remote()` / `.local()`) switches between in-cluster service DNS (`.svc.cluster.local`) and external URLs. Remote model clients **verify TLS by default** against the system trust store (pin `REMOTE_CA_BUNDLE` to a platform CA bundle — a missing bundle path fails closed unless the explicit insecure opt-in is set; `REMOTE_TLS_INSECURE` / chart `rag.remoteInsecureTls: true` is the explicit opt-out for self-signed endpoints) and use connection-pooled HTTP clients.

**Chat/agent library helpers (not the server's MCP tool surface):** the classes and methods below are building blocks for custom clients; the server itself exposes only the 26 MCP tools in [MCP.md](MCP.md) § 2, and `agent()` / `aagent()` / `to_mcp_tools()` currently have no callers in `src/` or `scripts/`. Any `ChatModel` can build an openai-agents SDK agent via `agent()` / `aagent()`. `tool_json` is a `{name: {url, headers, transport?, timeout?}}` dict — each entry is connected as an `MCPServerStreamableHttp`, with an optional per-server `timeout` (seconds, default 30) applied to both the SDK session read timeout and the underlying httpx request so slow tool calls (SQL
queries, k8s ops) aren't cancelled at the SDK's 5s default. The underlying OpenAI client defaults to the **Chat Completions API** (`/chat/completions`) because PCAI's SGLang/vLLM endpoints can't round-trip tool results over the Responses API (`/v1/responses` returns a 400 on tool-result follow-ups); set `transport: "responses"` on the source to use `OpenAIResponsesModel` (e.g. against real
OpenAI). A model can also be exposed as a single `respond` tool via `to_mcp_tools()`, which uses Chat Completions and strips agent-token artifacts (`<|tool_call|>` wrappers, internal `input_file_*.png` refs) from the output with `strip_tool_markers()`.

**Speech flow:** `SpeechFlowModel` (`pcai_model_classes.py`) composes an ASR `VoiceModel`, a `ChatModel`, and a TTS `VoiceModel` (by source slug) into one `audio_chat` tool that runs the whole ASR → LLM → TTS pipeline in a single call (a library helper — see the note above; it is not one of the server's MCP tools). By default the synthesized reply is written to the artifact store and returned as an `artifact://` URI + transcript/reply; pass `return_audio_base64=true` to
get the audio inline as base64 instead. Step failures return structured `{"error": ...}` results rather than raising.

---

## API Server

**Core REST endpoints** — a 40-row overview of the main dataset, ingest, search and admin paths (`api_server.py`). The **complete** inventory (79 method-routes over 70 distinct path templates — GET 37 / POST 34 / DELETE 5 / PATCH 2 / PUT 1 — including the memory-consolidation/synthesis suite, late interaction, public toggles, admin-client PATCH/DELETE, repair-preprocessed and `/oauth/logged-out`) is in [API.md](API.md) § 9; `/oauth/*`, whoami, `/api/access/*` and the consolidation routes are documented there too:

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/healthz` | Liveness |
| GET | `/readyz` | Readiness |
| GET | `/api/admin/health` | Full health (model endpoints, Qdrant status + per-replica shard placement, PVC) |
| GET | `/api/admin/models` | Discovered model list (model_name per role) |
| GET | `/api/admin/connections` | Live-check every configured model endpoint (`/v1/models`) → per-role `healthy` / `not_provided` / `unhealthy` |
| POST | `/api/datasets` | Create (name, description, caption_with_asr, caption_with_vlm, keep_originals, ocr, password, rrf, contextual, chunk) |
| POST | `/api/datasets/{name}/verify-password` | Verify password → 200/401/403 |
| POST | `/api/datasets/{name}/unlock` | Unlock (cached; Redis across REST pods on the scale charts, MCP sidecar cache stays per-process) |
| POST | `/api/datasets/{name}/lock` | Revoke unlock |
| POST | `/api/datasets/{name}/media-token` | Mint a short-lived dataset-scoped HMAC token for media URLs |
| GET | `/api/datasets` | List all (`cursor`/`limit` pagination, `next_cursor`; `catalog` access view) |
| GET | `/api/datasets/{name}` | Get one (uses `X-Dataset-Password` header) |
| PATCH | `/api/datasets/{name}` | Update metadata/caption flags/`ocr`/`contextual`/`rrf`/`chunk`/`features` (see [API.md](API.md) § 2) |
| DELETE | `/api/datasets/{name}` | Delete dataset + Qdrant collection |
| POST | `/api/admin/datasets/{name}/recreate` | Rebuild a dataset from its on-disk files with the current embedder (drops the old collection, re-embeds) |
| POST | `/api/datasets/{name}/documents` | Add raw text/dict docs |
| POST | `/api/datasets/{name}/files` | Single file upload (multipart) |
| POST | `/api/datasets/{name}/batch-files` | Multi-file upload — returns a `job_id` immediately; poll `GET /api/datasets/{name}/upload-status/{job_id}` for per-file progress |
| POST | `/api/datasets/{name}/batch-urls` | S3/HTTP URL ingestion — returns a `job_id` immediately (poll `upload-status/{job_id}`); `sync: true` reconciles an S3 prefix (prunes sources deleted upstream; unchanged objects skipped via the `.watched_state.json` ETag/Size state), `sync_dry_run: true` reports the diff (`would_ingest`/`would_prune`/`would_download`/`unchanged`) without touching anything |
| GET | `/api/datasets/{name}/upload-status/{job_id}` | Batch job status |
| GET | `/api/datasets/{name}/search` | Text search (`q`, `top_k`, `use_reranker`, `reranker_top_k`, metadata-filter params) |
| POST | `/api/search` | **Federated search** across datasets (`datasets` list or `"all"`, `q`, per-dataset `top_k`, `use_reranker`, `filters`) — password-protected datasets are skipped with a note, never unlocked by the call |
| POST | `/api/admin/datasets/import` | Restore a dataset from an export `.tar.gz` (multipart `file`) or `{"s3_uri": ...}` — re-embeds (exports carry no vectors); optional `new_name`, `overwrite`, `password`; returns a `job_id` |
| POST | `/api/admin/datasets/{name}/backfill-search-metadata` | Idempotent `metadata.file_type` backfill + filtered-search payload indexes (password-gated) |
| POST | `/api/datasets/{name}/search` | Multimodal search (body: text + image/video/audio) |
| GET | `/api/datasets/{name}/documents` | List stored docs (`limit`, default 50, max 1000; optional `cursor` → `next_cursor`) |
| DELETE | `/api/datasets/{name}/documents/{doc_id}` | Delete single doc |
| GET | `/api/datasets/{name}/export` | Download full dataset backup as `.tar.gz` (meta.json + documents.jsonl + files/) |
| GET | `/api/datasets/{name}/files/{filepath:path}` | Serve stored file (`X-Dataset-Password` header, `?password=`, or `?token=`) |
| POST | `/api/staging` | Stage an upload for the MCP tools (returns `file://`/`http://` URLs) |
| GET | `/api/staging/{staging_id}` | Download a staged file by id |
| GET | `/api/admin/upload-history` | List recent upload/batch jobs (status, counts, errors) |
| DELETE | `/api/admin/upload-history` | Prune completed/failed upload jobs |
| POST | `/api/admin/datasets/{name}/migrate-tier-schema` | Migrate a dataset to the three-tier storage schema |
| GET | `/api/admin/storage` | PVC disk usage + per-dataset stats |
| GET | `/` | HTML frontend |
| GET | `/favicon.png` | Frontend icon |
| GET | `/manage` | HTML storage management view |
| GET | `/api/inspector/tools` | **D27 Inspector tab** — MCP `tools/list` through the session credential (`endpoint`, `session_credential` label, `tools[]`) |
| POST | `/api/inspector/call` | **D27 Inspector tab** — invoke ONE MCP tool as the session (`{name, arguments}` → `{ok, tool, duration_ms, result, error}`) |

**Search parameters:** `q` (required), `top_k` (1–100, default 10), `use_reranker` (bool, default false), `reranker_top_k` (1–50, default 3), plus the metadata-filter params (`file_types`, `severities`, `source_prefix`, `date_from`, `date_to` — see Metadata-filtered search). The POST variant accepts the same as a `filters` object.

---

## MCP Server

Exposes **26 MCP tools** (`mcp_server.py`):

| Tool | Purpose |
|------|---------|
| `list_datasets()` | Returns formatted text of the caller's datasets (with `[asr]` / `[vlm]` / `[password]` / `[unlocked]` markers) — ACL-filtered to the key's EFFECTIVE datasets (D15/D16: operator grants ∪ selections; a listing never surfaces names the key cannot use) |
| `unlock_dataset()` | Verify a dataset password and cache the unlock per-process (default TTL 30 min, bounded by `RAG_UNLOCK_MAX_TTL`; the MCP cache is not Redis-backed — pass `password=` per call on multi-replica deployments, or `select_dataset` once instead) |
| `select_dataset()` | **D16** (opt-in, access store on): add a dataset to YOUR key's set — protected ones demand the correct password, saved server-side so no later tool call needs `password=` |
| `deselect_dataset()` | **D16 (2026-10 revision)**: remove a dataset from YOUR world — a self-selection is deleted (saved password dropped); an operator-granted or public dataset is EXCLUDED (hidden until re-selected). Your checked set is authoritative |
| `create_short_term_memory(session_id, ttl_seconds?, name?)` | **Short-term memory** (opt-in): mint an ephemeral session dataset — non-guessable name `stm-<base32(hmac_sha256(salt, session_id))[:16]>`, `kind=short_term`, a dataset lifetime (default `shortTermMemory.defaultTtlHours`=6h, capped at `maxTtlHours`=24h; above-cap refused), granted to the CREATING identity only. NO password (passwordless by design — that is what keeps them reapable). HIDDEN from `list_datasets` — KEEP the returned name, it is the only handle. Requires `RAG_STM_NAME_SALT` (refuses loudly rather than mint guessable names) |
| `end_short_term_memory(dataset_name)` | **Short-term memory**: explicit teardown of one STM dataset. Owner-or-admin (D23) and REFUSES any dataset whose `kind != "short_term"` — never a general dataset-deletion backdoor. Ownership is resolved BEFORE existence (deliberate, audit 2026-11-10 P1-5) so a non-owner gets ONE nameless denial — never a not-found-vs-forbidden existence oracle |
| `memory_status()` | **Report-only probe**: the CURRENT caller's memory-write capability (`{memory_available, dataset, writable, unlocked, detail}`) — the cheap pre-flight for automated memory writers (gateway distiller, harness shims). No arguments, no cross-identity oracle, no side effects (no unlock-cache write, no password-throttle consumption, no dataset mutation). `memory_available && writable && unlocked` predicts `add_memory` success. **Shared playbooks (Feature A)**: also reports `playbooks_enabled` and the effective `playbook_dataset` (or null) — informational; the memory fields keep their meaning |
| `set_memory_dataset()` | **D16**: bind the key's ★ memory dataset server-side — `add_memory` / `search_memory` then need neither `dataset_name` nor `password` |
| `set_playbook_dataset()` | **Shared playbooks (Feature A)**: bind — or clear, with no argument — the per-key explicit playbook dataset server-side; mirrors `set_memory_dataset`. Setting a name needs accessible + writable, EXCEPT the deployment default (`RAG_PLAYBOOK_DEFAULT`), which any caller who can read it may bind; clearing returns the caller to the deployment default. Per-user keys only; refused while the feature is off |
| `search_dataset()` | Multimodal search (`dataset_name`, `query`, `image`/`video`/`audio`, `top_k`, `use_reranker`, `reranker_top_k`, `password`, `media_base_url`, plus the metadata-filter params `file_types`/`severities`/`source_prefix`/`date_from`/`date_to`). Instantiates a `Postprocessor` for modality conversion based on `base_llm_modalities`. |
| `search_datasets()` | **Federated search** across datasets (`datasets` list or `"all"`) — per-dataset `top_k`, concurrent fan-out, dataset-labelled merged results, single optional rerank over the pool, dataset-qualified dedup. Password-protected datasets that are not unlocked are skipped with a note; there is deliberately **no `password` parameter** (passwords stay out of tool signatures). |
| `set_late_interaction()` | **Feature D** (per dataset, opt-in): turn on multi-vector late interaction — MaxSim rerank over token-level vectors kept in a `<dataset>__late` sidecar collection (enabling on a dataset that already has documents reports `reingest_required`; disabling keeps the sidecar). FAILS CLOSED without a token-level embedder (`RAG_TOKEN_EMBEDDER_URL`) — token vectors are never faked from pooled vectors. D26: an `ro` grant refuses the flip |
| `get_dataset_files()` | List or retrieve files from a dataset (text inline; binary returns metadata + an absolute, HMAC-signed `download_url` (`{MEDIA_BASE_URL}/api/datasets/{ds}/files/{name}?token=…`, the per-file `{32-hex}_` uuid prefix stripped) + `expires_in_seconds` and, for images, a ready-to-paste `markdown` field — when `MEDIA_BASE_URL` is unset it falls back to the relative REST path with a `note` saying the URL is not browser-renderable; `return_bytes=True` + `file_path` returns the raw bytes as base64 under `MCP_FILE_BYTES_MAX`) |
| `get_dataset_info()` | Returns dataset metadata |
| `dataset_add_documents(dataset_name, paths?, texts?, password?)` | Ingests local file paths (must sit inside `MEDIA_ALLOW_PATH_PREFIXES`), `http(s)://`/`s3://` URLs (S3 prefixes expanded per object) and/or raw `texts` into an existing dataset — the REST-ingest twin (same pipeline and download policy) |
| `dataset_delete_documents(dataset_name, doc_ids?, filter?, limit?, password?)` | Deletes by point-ID list (from `search_dataset` / `dataset_add_documents`) or by `{"source_prefix": …}` filter (server-side `MatchPrefix` scroll, `limit`-capped) — exactly one of `doc_ids` / `filter`, the REST-delete twin |
| `dataset_replace_document(dataset_name, doc_id, path, password?)` | Ingests the replacement FIRST (a failed ingest leaves the old document untouched — no data loss), then deletes the old point; a failed final delete returns an honest `{"status": "partial"}` with both versions present. The old point ID must exist (no silent degrade into a plain add) |
| `inspect_media()` | Standalone media understanding of ONE file (no dataset needed): image/video → VLM description, audio → ASR transcript. Modality is sniffed from the URL/path; ambiguous refs ask for `media_type`; `query` is image/video-only, `max_seconds` audio-only |
| `add_memory()` | Store an LLM-curated memory into a personal memory dataset. `dataset_name`/`password` optional — resolved server-side: the `X-Memory-Dataset` / `X-Dataset-Password` request headers, the caller's ★ binding and the saved selection password, then the `MEMORY_DATASET` env — so the model does not pass them. Merges provenance metadata (`source`, `memory_kind`, `memory_ts`, `memory_tags`, `session_id`) into the Qdrant payload. Long memories are split into docs of at most `MEMORY_MAX_TOKENS` (default 8192) — the header/provenance block is prepended to **every** chunk (`memory_chunks`/`chunk_index`/`chunk_total`/`memory_truncated` payload fields). A re-written memory of the same kind is **superseded in place** (prior chunks for that `session_id` + kind are deleted first) — covering BOTH `session_history` (a re-flushed transcript keeps one current history) and `project-summary` (the gateway distiller's re-distilled summaries used to APPEND one copy per resume — fixed 2026-10-14, ~87 duplicate pairs found in a curation pass). Only the SAME kind supersedes; memories without a `session_id` are never touched. A `metadata.kind == "playbook"` record is routed to the resolved playbook dataset instead of the personal memory dataset (Feature A — *Shared playbooks* below). |
| `search_memory()` | Recall from the personal memory dataset; same resolution + retrieval/postproc as `search_dataset` (via the shared retrieval core). **Each result carries `memory_id`** (the Qdrant point id; the private `_point_id` transport key is stripped) so `delete_memory` accepts exactly what `search_memory` returns; `search_dataset` / `search_datasets` emit no `memory_id`. |
| `recall_playbooks()` | **Procedural memory**: recall stored playbooks for a task class by **hybrid relevance** (stopword-filtered content-token IDF coverage + best-effort semantic neighbours) and rank by `relevance × (0.6 + 0.4 × Wilson confidence)` — records are labelled `proven` (≥1 success), `failed` (`0 ok / M failed`) or `unproven` (`0/0`); a relevant untried procedure can outrank an irrelevant proven one, at equal relevance proven > unproven > failed, and conflicting variants for the same task signature are returned side by side with their counts, never collapsed. `project` is optional provenance, not a filter. **Shared playbooks (Feature A)**: reads BOTH the personal memory dataset and the resolved playbook dataset (paginated 500-row scan up to `RAG_PLAYBOOK_SCAN_MAX`, default 2000 rows each), annotates every record with `scope` (`personal`/`shared`) and `dataset`, dedupes identical procedures preferring the shared copy, and reports conflicts across the merged set; the response adds `playbook_dataset` and `scopes` |
| `record_playbook_outcome()` | **Procedural memory**: increment a playbook's success/fail counter and stamp `last_validated` (optional short `note` → `last_note`; also records `last_scored_by`) — the write half of the evidence loop; without it a recalled playbook stays `unproven` (confidence 0.0) and is ranked on relevance alone. The gateway calls it automatically at turn completion for rendered ids (failure verdicts → fail; clean → success only when the turn carried a gateway tool call; a clean final-answer-only turn is skipped) — do not also score those manually; score once yourself only an applied playbook the gateway did not score. **Shared playbooks (Feature A)**: finds the id in whichever scope owns it (shared first) and returns `scope`/`dataset`; any reader of the deployment playbook default may score an existing playbook there (narrow read-to-score allowance), custom playbook datasets need write access, and emitting/superseding a playbook always requires write access; counter updates hold an in-process and a cross-process lock |
| `consolidate_memories()` | **Memory lifecycle pass**: plan (and only on request apply) the three actions — decay scores, the archive set (below the floor AND a **present** server-written access counter that reads zero AND not a protected kind) and contradiction pairs (report-only, always). No server path writes access counters today, so the archive half is **report-only in practice** (`stats.archive_report_only` / `archive_suppressed_no_counter`; `dry_run=False` only patches decay scores). Dry run by default: writes nothing, and there is deliberately no scheduled consolidation job. Personal-memory only — never archives or edits shared playbooks |
| `delete_memory()` | Delete memories **by explicit point ID** (ids come from `search_memory`/`list_memories` results) — no query/similarity-directed deletion, so an LLM can only remove what it has seen listed. Reports a preview of each deleted memory and unknown ids. **Shared playbooks (Feature A)**: locates each id across the personal and playbook scopes (shared first) and requires the normal write gate on the owning scope — the narrow scoring allowance does not permit emitting, superseding or deleting a shared playbook |
| `list_memories()` | List stored memories newest-first (`limit`, optional `kind`/`tags` filter; `session_history` hidden unless requested) — each row carries its `memory_id`, kind, timestamp, tags and a text preview. **Shared playbooks (Feature A)**: `scope="playbooks"` lists the resolved playbook dataset instead (playbooks only, no session histories); the default `scope="memory"` is unchanged. |
| `forget_session()` | Delete the `session_history` memory for one `session_id` (only ever touches session histories, never curated memories). Personal-memory only — never touches the shared playbook store. |

**Long-term memory:** the memory tools back a per-user store whose dataset is resolved from the caller's identity — the `X-Memory-Dataset` header, then the caller's ★ binding, then the `MEMORY_DATASET` env (an explicit `dataset_name` argument applies only when nothing above resolved) — so one MCP connection serves both the memory and the dataset tools with no secret in a header ([MEMORY.md](MEMORY.md) § 2.3). Shared playbooks add a second, optional resolution chain for `kind: "playbook"` records — explicit playbook binding → the deployment default (`RAG_PLAYBOOK_DEFAULT`) → no shared store ([MEMORY.md](MEMORY.md) § 3.7). The main writer is the gateway's session distiller ([MEMORY.md](MEMORY.md) § 2); a harness-side plugin can write instead ([MEMORY.md](MEMORY.md) § 4). Those headers are read by EVERY memory tool (`add_memory`, `search_memory`, `recall_playbooks`, `record_playbook_outcome`, `consolidate_memories`, `delete_memory`, `list_memories`, `forget_session`) and only there — they never reach the dataset tools, so a memory password can never silently unlock another dataset. The legacy two-connection pattern (`rag-memory` for the memory tools, `rag-knowledge` for the rest, each with its own headers) still works on key-unconfigured single-user deployments — see [MCP.md](MCP.md) § 3.2, `harness_mods/opencode.jsonc` and [AGENTS.md](AGENTS.md).

**Transport:** Default `streamable-http` (port 9090 in helm). Also supports `stdio` and `sse`. A `_MemoryHeaderMiddleware` (wired in `main()`) captures the memory-identity headers into `contextvars.ContextVar`s for the memory tools.

**Query-vector caching:** `search_dataset`/`search_memory` reuse a stored Qdrant vector when the query media is already in the dataset, else a hash-keyed in-process LRU cache, avoiding re-embedding the same media twice.

**PVC→HTTP URL conversion:** When `media_base_url` is set (via `MEDIA_BASE_URL` env), `file://` PVC paths in results are rewritten to signed HTTP URLs — `{media_base_url}/api/datasets/{name}/files/{path}?token=…`, each carrying a short-lived HMAC (an `<img>`/`<video>` tag cannot send the dataset password) with the per-file `{32-hex}_` uuid prefix stripped so the URL is the human-readable filename.

**DNS-rebinding protection (Host allowlist).** The HTTP transports no longer hardcode DNS-rebinding protection off: `MCP_HOSTNAME` (pinned public FQDN) and/or `MCP_EXTRA_ALLOWED_HOSTS` (comma-separated hosts; the SDK matches Host verbatim or `host:*` — Host includes the port) turn protection ON with an explicit allowlist (pinned FQDN + extra hosts + `localhost:*` / `127.0.0.1:*`), and `allowed_origins = https://<MCP_HOSTNAME>` when set. **The charts wire both whenever `mcp.enabled`** (all three charts): `MCP_EXTRA_ALLOWED_HOSTS` always carries the four in-cluster service-DNS spellings `<deployment.name>-mcp:*`, `<deployment.name>-mcp.<ns>:*`, `<deployment.name>-mcp.<ns>.svc:*`, `<deployment.name>-mcp.<ns>.svc.cluster.local:*` plus `mcp.extraAllowedHosts`; `MCP_HOSTNAME` is `mcp.hostname` if set, else `ezua.virtualService.endpoint` while `ezua.enabled` + the VirtualService render (the public FQDN only). Protection is therefore active in-cluster by default; without `mcp.hostname`/a rendered VirtualService the public FQDN is not allowlisted. With both envs empty (standalone/loopback run), `transport_security_from_env()` returns `None`: the MCP SDK loopback-only default applies on a loopback bind, while a non-loopback `0.0.0.0` bind keeps open-Host behaviour.

**MCP Inspector tab (D27, 2026-10):** the unified frontend grows a fifth tab — **Inspector** (Datasets / Access / Admin / Stats / **Inspector**) — a browser playground for the MCP tool calls. Pick a tool from the live `tools/list` catalog (searchable), edit JSON arguments seeded from the tool's `inputSchema` defaults (`dataset_name` prefilled from your first visible dataset), run it, and the result's text content blocks render inline with the raw MCP result in a collapsible view. The browser never talks to the MCP sidecar itself (off the ingress path; page scripts never see an SSO-derived key): calls are proxied through `GET /api/inspector/tools` + `POST /api/inspector/call` on the API server, which forwards EXACTLY the session's credential envelope re-expressed for the MCP surface (`X-RAG-Api-Key`/`X-API-Key` → `X-API-Key`; `Authorization: Bearer` → unchanged; `X-Auth-Request-Access-Token` → unchanged; SSO cookie JWT → `Authorization: Bearer`; trusted-proxy identity headers → nothing forwardable, the sidecar's own 401 is surfaced). The sidecar re-resolves identity from the forwarded credential against the same registry store, so D15 ACLs ∪ D16 selections, passwords/unlocks and ★ memory binding apply exactly as for a native MCP client. Env: `RAG_INSPECTOR_MCP_URL` (default `http://127.0.0.1:9090/mcp`, the chart's sidecar topology) and `RAG_INSPECTOR_TIMEOUT_S` (default 300). Covered by tests in `tests/security/test_inspector.py` (loopback MCP-stub header-recording harness).

---

## Observability (Prometheus /metrics)

`GET /metrics` exposes process-local Prometheus counters/histograms (`utils/metrics.py`, import-optional — minimal installs degrade to no-ops):

- **HTTP**: `rag_http_requests_total` + `rag_http_request_seconds` by route template/method/status (outermost ASGI middleware — timings include auth; unmatched paths are labelled `unmatched`).
- **Ingest**: `rag_ingest_files_total` by outcome (stored/deduplicated/error), `rag_ingest_chunks_total` per dataset, `rag_ingest_jobs_total` by source/terminal state.
- **Qdrant**: `rag_qdrant_ops_total` + `rag_qdrant_op_seconds` for the batched search ops (the saturation bottleneck the performance audits measured manually — now continuous).
- **Caches/search**: `rag_cache_events_total` (query-embedding hit/miss, RAG-cache evictions), `rag_search_hybrid_total` (hybrid vs dense).

Labels are strictly bounded (route templates, op names, outcome sets) — never raw paths or query text. The endpoint is unauthenticated like `/healthz` (in-cluster scraper surface); charts ship an opt-in ServiceMonitor (`metrics.serviceMonitor`, default false).

---

## Long-term memory, procedural memory, and the memory lifecycle

The package is also the memory backend for agents (the PCAI LLM gateway's distiller,
opencode, Open WebUI, DSH). Three mechanisms share one substrate — a dataset whose
documents are memories — and each exists because the previous one was not enough.
How they are configured and operated is in [MEMORY.md](MEMORY.md); this section is the
design reasoning behind their shapes.

### Long-term memory — facts, per user

A memory is a document in a **per-user memory dataset**, written through
`add_memory` and read through `search_memory`, so recall uses the same
hybrid retrieval, reranking and postprocessing as any other search. The dataset and
its password are resolved **server-side from the caller's identity** (the
`X-Memory-Dataset` request header → the caller's ★ binding → the `MEMORY_DATASET`
env → an explicit `dataset_name` argument, honoured only when nothing above
resolved and refused when it disagrees), which is why an agent never passes them
and why one user's memory cannot be reached with another user's credential.
(`RAG_MEMORY_DEFAULT` is rendered by the chart but never read by the resolver.)

- **Provenance is part of the record.** Every memory carries `source`,
  `memory_kind`, `memory_ts`, `memory_tags` and `session_id` in its
  payload, so a later curation pass can answer "where did this come from" without
  re-reading the transcript.
- **Supersede in place, not append.** A re-written memory of the **same kind for the
  same session** deletes the prior chunks first. This is not cosmetic: the gateway
  distiller re-distils a session on every resume, and appending produced ~87
  duplicate pairs before the 2026-10-14 fix. Only the same kind supersedes;
  memories without a `session_id` are never touched.
- **Long memories are chunked, and the header rides every chunk.** Text is split at
  `MEMORY_MAX_TOKENS` (default 8192) with the provenance block prepended to
  **every** chunk, so any retrieved fragment is attributable
  (`memory_chunks` / `chunk_index` / `chunk_total` / `memory_truncated`).
- **Deletion is explicit.** `delete_memory` takes point ids from a prior listing —
  there is no query-directed deletion, so an agent can only remove what it has seen.
  `forget_session` touches only one session's history, never curated memories.
- **A write-capability probe exists for automated writers.** `memory_status()`
  reports `{memory_available, dataset, writable, unlocked}` for the current
  caller with no side effects — no unlock-cache write, no throttle consumption, no
  dataset mutation — so a distiller can decide whether to attempt a write without
  burning a password attempt to find out.

### Procedural memory — procedures, with an evidence counter

Facts do not tell an agent *how* a class of task was solved. A **playbook** is the
distiller's optional fifth section: a task signature, an "applies when", ordered
steps, failure modes, and an outcome — stored as a second memory document of kind
`playbook`, with the human-readable summary body byte-identical to before. A playbook can
stay personal or be shared team-wide: with shared playbooks enabled it is written to the team
playbook dataset — see *Shared playbooks* below.

The design decisions are the feature:

- **The outcome is inferred from trace signals, never self-assessed.** The model's
  own `outcome` field is overridden from the tool-call trace (a denied-tool
  storm, a budget marker, a repeated identical call). Where the trace is structurally
  absent — the conversation-store distill sites carry no tool rows — the record is
  stamped `outcome_source: "unverified"` rather than guessed. A model grading its
  own session is exactly the failure mode this prevents.
- **The emission gate is server-side.** A playbook is written only for sessions with
  at least 4 tool calls, no budget marker, no denied-tool storm and no repeated
  identical call — the shape of a session that actually did something.
- **Ranking uses relevance and evidence, not the prose.** `recall_playbooks(task, k=3)`
  matches by hybrid relevance — stopword-filtered content-token coverage plus best-effort
  semantic neighbours — and sorts by `relevance × (0.6 + 0.4 × Wilson confidence)`, so a
  relevant untried procedure can outrank an irrelevant proven one. Records are labelled
  `proven` (≥1 success), `failed` (`0 ok / M failed`) or `unproven` (`0/0`), carry
  `relevance`, `confidence`, `score` and optional `project`, and **conflicting playbooks side
  by side with their counts** are returned instead of collapsed. The gateway also injects up
  to 3 matched playbooks into the preamble per turn; on-demand recall is for everything else.
- **The decay loop needs a write half.** Gateway auto-scoring (since 2026-12-12; tool-evidence
  rule 2026-12-18) calls `record_playbook_outcome(memory_id, "success"|"fail")` for every id
  rendered into a turn's block at turn completion: failure verdicts → `fail`; `clean` →
  `success` only when the turn carried a gateway tool call; a clean final-answer-only turn is
  skipped. A playbook that is never scored stays `unproven` (confidence 0.0); the counter is
  what separates a procedure that has worked from one that has not. This is why the store
  gained `DatasetManager.update_memory_payload` — before it, nothing could mutate a memory
  after write, so counters could be read and never incremented.
- **Supersession is by `playbook_key` + `steps_fingerprint`, plus a same-session rule (7.2.0).**
  Counter inheritance and `max()` merging ensure a replayed supersession cannot
  inflate evidence. The key + `steps_fingerprint` rule restricts key-based
  supersession to the **same** procedure, so genuinely divergent variants survive
  and recall reports the conflict. Since 7.2.0 a gateway-distiller record
  (`source == "gateway:distiller"` or a `dsh-` `prompt_version`) that carries a
  real `session_id` (falling back to `evidence_thread`; `"-"`/absent opts out)
  also supersedes the existing gateway playbooks of that **same session** in the
  target dataset, even when the reworded procedure changed the signature or
  steps — a gateway re-distill leaves one record per session. Curation/manual
  records are never touched by the same-session rule.
- **Snapshot before destructive supersession.** Delete-then-write is not atomic; a
  failed write after the delete would destroy the prior playbook's text and counters,
  so the store snapshots first and restores on failure before re-raising.

**Emission quality floor (2026-12-17, prompt `dsh-2026-12-17`).** The prompt now asks for
a reusable task class — an imperative class of task with a domain object, concrete
`applies_when` preconditions, 3–15 executable steps, named failure modes, and no personal/
host/session identifiers or secrets — and the gateway applies a **deterministic
`playbook_quality_errors` gate** on the emission path (after `parse_playbook` and
`emission_eligible`, before `add_memory`): too-short/generic signatures, placeholders,
first-person/session/date references, credential patterns and personal home paths
(`/home/<user>/`, `/Users/<user>/`, `C:\Users\<user>`) cause the playbook to be omitted
while the summary is still written (not a write failure). Shape validation is unchanged, so
weak historical records still parse for recall. Calibrated against the 348 existing team
playbooks: **339 pass**; the 9 failures are personal home paths, a curation hint for the
shared seed (use repo-relative paths or `~`). Emission also carries the summary's project
slug into `project` metadata when the `[MEMORY INDEX | project: <slug> | …]` header names
one.

The gateway half is in the PCAI_LLM tree (gateway 4.9.3 working tree, 2026-12-18; prompt
version `dsh-2026-12-17`); this repo keeps `integrations/pcai_llm_playbook/` — the pure
contract module (resynced 2026-12-18 and byte-identical to the gateway's
`src/pcai_llm/core/playbook.py`), an idempotent patcher for older checkouts (it upgrades both
the stock `dsh-2026-10-09` gateway and a prior overlay bump `dsh-2026-11-10` to
`dsh-2026-12-17`; unknown versions report broken), and its tests. The patcher's embedded `_overlay_emit_playbook` block was resynced
2026-12-18 (it now includes the project extraction), so
`apply_playbook_patch.py --check --root <gateway>` on the current tree reports
`already applied - nothing to do` and exits 0; `--apply` is the upgrade path for older
checkouts only. Keep `integrations/pcai_llm_playbook/playbook.py` byte-identical to the
gateway's `src/pcai_llm/core/playbook.py`.
End-to-end reference: [MEMORY.md](MEMORY.md) § 3.

### Shared playbooks — team-wide procedural memory (optional, on by default)

A playbook's value is evidence, and evidence accumulates faster across a team than in one
person's store. But personal memory must stay private and not every procedure is shareable,
so sharing is a **second, optional binding** rather than a change to the memory dataset:

- **Routing by kind.** With shared playbooks on (`security.playbooksEnabled`, chart default
  `true`), `add_memory` sends a `metadata.kind == "playbook"` record to the resolved
  **playbook dataset** — the caller's explicit playbook binding, else the deployment default
  (`security.playbookDefault` / `RAG_PLAYBOOK_DEFAULT`; G2: `team-playbooks`) when the caller
  can read it — and routes every other kind to the personal memory dataset unchanged. No
  playbook dataset resolving (feature off, no default, or the default is missing/unreadable)
  fails soft to the personal memory dataset, so a missing team store never blocks an agent.
- **Opt-out is a binding, not a switch.** Binding your own memory dataset as your playbook
  dataset keeps new playbooks personal. There is no per-identity on/off knob; the deployment
  flag is the only switch.
- **Merged recall.** `recall_playbooks` reads both scopes, annotates each record with
  `scope`/`dataset`, dedupes identical procedures preferring the shared copy, keeps distinct
  variants (which recall reports as a conflict), and ranks the merged set by hybrid relevance
  × evidence confidence. `matched`, `relevance`, `confidence` and the optional `project`
  provenance are merged over the union; nothing about conflict reporting changes.
- **Inherited evidence stays visible.** When supersession transfers counters onto a rewritten
  procedure, the record carries `evidence_inherited` / `inherited_text_changed`; recall's
  `format_recall` text says `evidence inherited from a superseded record (text changed)` and
  the gateway's injected TASK line shows `[inherited evidence]` / `[inherited evidence; text
  changed]` — a team store cannot launder old evidence onto new prose silently.
- **Score without write access; emit and supersede need write.** Any caller who can READ
  the deployment default playbook dataset may record outcomes on an EXISTING playbook there —
  the narrow read-to-score allowance. This is deliberate: the counter is the only ranking
  signal, and a store only a few writers can score stays unproven. **Emitting or superseding**
  a playbook is a mutation of the shared store (and supersession deletes prior records), so
  it requires normal write access (rw grant / owner / admin); a custom playbook dataset needs
  normal rw for every write, and deletion always needs rw/admin. The allowance is never a
  write or delete permission.
- **Concurrency.** Counter updates are serialized by an in-process lock plus a cross-process
  `fcntl` lock on a lock file under the dataset directory, so concurrent scoring across
  replicas does not lose increments. Supersession keeps the snapshot/journal guard from
  [MEMORY.md](MEMORY.md) § 3.3 but is not cross-process serialized (last writer wins).
- **Personal-only lifecycle.** `forget_session`, `consolidate_memories`, and the ★ binding
  never touch the shared store; only `kind: "playbook"` records in a shared dataset and the
  counters on them are team-wide. The shared store is an ordinary RAG dataset — its ACLs and
  selection govern visibility.
- **Seeding and limits.** The G2 team store is created public and seeded from curated team
  playbooks (a copy; personal stores are untouched); seeding keeps reusable procedures and
  drops personal/session-specific, trivial, stale, secret-bearing and duplicate records. G2
  seed (2026-12-17): **130 curated playbooks** from 348 team-memory playbooks across 5
  contributors (218 dropped or merged), imported via `POST /api/admin/datasets/import`
  (text-replay). The live store held **170 docs** on 2026-12-18 (130 seed + 40 post-seed;
  24 of the 40 are one cluster-info / pod-log security-review family from 22 sessions, all
  0/0). A draft 2026-12-18 curation plan keeps 136, merges 24 into 2 canonicals and drops 10
  (delete 34, add 2 → 138); it is for independent review and was not applied as of
  2026-12-18T19:25Z. Recall now scans each scope up to `RAG_PLAYBOOK_SCAN_MAX` (default 2000)
  rows instead of the newest 500, but a bloated store still dilutes relevance — curate it
  (§ *Curation and reset*, MEMORY.md § 3.8).

Configuration, resolution order, the `/access` 📘 control and the REST/MCP surfaces are in
[MEMORY.md](MEMORY.md) § 3.7, [API.md](API.md) § 1 and [DEPLOYMENT.md](DEPLOYMENT.md) § 3.6.

### Consolidation — the lifecycle pass

Memory that only grows degrades recall: stale facts compete with current ones and
every listing costs more. `consolidate_memories(dry_run=True)` plans (and, only
on request, applies) three things:

- **Decay** — a half-life of 30 days against a floor of 0.15.
- **Importance** — from access count, kind and recency.
- **An archive set** — gated on *below the floor* **AND** a *present access counter
  that reads zero* **AND** *not a protected kind*. All three, because any one alone
  archives something valuable; a missing counter is treated as unknown, never as zero
  (`archive_blocked: "no-access-counter"`). `playbook` is a protected kind and is
  never auto-archived. **In practice the archive half is report-only:** no server path
  currently increments the access counters, so the plan reports
  `stats.archive_report_only: true` (and `archive_suppressed_no_counter`), and
  applying archives nothing (`skipped_no_access_counter`) until a recall/write path
  stamps an explicit counter.
- **Contradictions** — near-duplicates at cosine ≥ 0.92 carrying opposing advice
  markers. These are **report-only, always**: a wrong automatic merge is
  unrecoverable, so the tool reports the pair and leaves the decision to a human.

Dry run is the default and writes nothing. There is deliberately **no scheduled
consolidation job** — it is an operator action, not a background mutation.

### Memory synthesis — the LLM rewrite pass (REST + UI)

Dedupe and decay cannot fix a store that is 890 one-per-session summaries of the same
project — only rewriting many memories into fewer prose cards reduces it. The second
half of consolidation is `memory_synthesis.py` (pure planner / prompt / card builder)
plus `memory_synthesis_runner.py` (the chat-model driver):

- **Two stages, bounded per call.** Stage 1 clusters by the cheap
  `[MEMORY INDEX | project: …]` header; stage 2 rewrites each cluster's full text in
  its own model call (bounded by `cluster_timeout_s`). A failed or unparseable cluster
  contributes nothing — the pass degrades to fewer merges, never lost memories.
- **Plan-bound, admin-applied.** A plan job returns `additions` and `deletions`; an
  admin previews sampled cards and applies the job **by id**. A source is deleted only
  when a new card names it in `metadata.merged_from_ids`; protections are re-read from
  the live store at apply time; `playbook` records are never deleted. A generated
  procedure enters as `playbook-candidate` with 0/0 counters and
  `outcome_source: "inferred"`. A durable `applied_at` marker on the PVC prevents a
  double-apply after a Redis wipe.
- **Cost is gated.** Non-admin consolidation is off by default
  (`RAG_MEMORY_CONSOLIDATION_ALLOWED`; a per-user `allow_consolidation` overlay override
  wins), the plan reserves a per-identity daily slot
  (`RAG_MEMORY_CONSOLIDATION_COOLDOWN_SECONDS`, default 86400) before any model call,
  and only one plan may run per identity at a time. Admins are exempt from the cooldown
  and can clear a user's slot.
- **Deployment-level model override** — a URL / model / write-only-API-key override
  stored at `{DATA_PATH}/access/memory-consolidator.json` (unset = the RAG system's
  configured LLM), managed from the Admin **Consolidation model** card or
  `/api/admin/memory/consolidator*`, with a Test probe before saving.

Routes and payloads: [API.md](API.md) § 8. Operating semantics and the files table:
[MEMORY.md](MEMORY.md) § 3.5.1 and § 6.

### Short-term memory — the scratchpad

Session-scoped, auto-expiring, passwordless, hidden from listings: see
[Short-Term Memory](#short-term-memory-session-scoped-ephemeral-datasets-opt-in)
below. It exists so a multi-agent run has a shared working set that cannot leak into
the catalog and cannot outlive the run.

---

## Short-Term Memory (session-scoped ephemeral datasets, opt-in)

An agent session (or any short-lived writer) can rent a **private, auto-expiring working dataset** without touching the shared catalog. Opt-in: `shortTermMemory.enabled: true`, shipped by `helm-scale-large` ONLY — it alone carries the `shortTermMemory` values, the `RAG_STM_*` env and the `stm-reaper` CronJob template; `helm/` and `helm-scale-medium/` have none, so create returns 503 there (no `RAG_STM_NAME_SALT`).

**Lifecycle:**

- **Create** — `POST /api/short-term-memory` or the MCP tool `create_short_term_memory(session_id, ttl_seconds?, name?)`. Mints the non-guessable name `stm-<base32(hmac_sha256(RAG_STM_NAME_SALT, session_id))[:16]>` (an explicit `name` overrides the mint), creates the dataset with `kind="short_term"` and a lifetime (`ttl_seconds`, capped at `shortTermMemory.maxTtlHours` = 24h; default `defaultTtlHours` = 6h; a configured default ABOVE the cap fails loud at config read), and grants it to the creating identity ONLY (a D16 self-selection). **No password** — STM datasets are passwordless by design, which is exactly what keeps them reapable. 409 on name collision WITHOUT echoing the minted name (the session→name map is a pure function of the salt, so echoing it would hand the handle to a non-owner). 503 when `RAG_STM_NAME_SALT` is unset — the server refuses to mint guessable names.
- **Hidden by design** — `kind=short_term` datasets are filtered out of `list_datasets` (MCP) and the REST catalog for EVERY viewer; the minted name is the only handle.
- **Write/read** — the normal tools work on it once named: `add_memory`, `search_dataset`, `dataset_add_documents`, …
- **End** — `DELETE /api/short-term-memory/{name}` or `end_short_term_memory(dataset_name)`: owner-or-admin (D23), refuses any dataset that is not `kind="short_term"` (never a general deletion backdoor), ownership resolved BEFORE existence (deliberate, audit 2026-11-10 P1-5), so a non-owner gets one nameless denial instead of a 404-existence oracle.
- **Reap** — the `stm-reaper` CronJob (`python -m multimodal_rag.stm_reaper`, schedule `shortTermMemory.reapSchedule`, default every 15 min, `concurrencyPolicy: Forbid`).

**Reaper safety (expired POINTS by default; Phase-2 dataset deletion is opt-in):**

- Runs in-process against DatasetManager (never the REST surface), so it needs no dataset password; a dataset that somehow carries one is SKIPPED and reported, never bypassed.
- Existing data is untouchable BY ARITHMETIC, not by a remembered filter: `stm_lifetime.effective_lifetime` treats `None` as infinity and the dataset gate skips anything without a stored `lifetime` — every pre-STM dataset has no key at all, so no sweep can ever select it.
- Never deletes without a provable, server-stamped expiry: points are stamped at ingest by the SERVER (`created_at` / `lifetime` / `expires_at` — a client-supplied value never survives; an `expires_at` beyond the signed 64-bit Qdrant Range bound is refused at write time), the Qdrant Range filter is the candidate selector only, and `stm_lifetime.reap_decision` re-checks every point before delete — anything unprovable is KEPT (a malformed stored value reads as immortal, fail-closed).
- Termination is triple-guarded: a repeating cursor stops the sweep, a per-dataset page cap (1000 batches × 100 points) bounds it, and a wall-clock budget defers the rest to the next tick. A failed delete never abandons the remaining batches.
- `--dry-run` proves the selection without deleting (the recommended first run against a live deployment); `--json` emits the machine-readable ReapReport.
- **Datasets are deleted only under the Phase-2 opt-in.** By default (Phase 1) the reaper expires POINTS and never removes a dataset — only `end_short_term_memory` / `DELETE /api/short-term-memory/{name}` do. Phase 2 exists as of 2026-12-21: set `shortTermMemory.deleteDatasetsOnExpiry: true` (large chart only; the CronJob then passes `--delete-expired-datasets`), or for manual/standalone reaper runs pass `--delete-expired-datasets` / set `RAG_STM_DELETE_DATASETS=true` (the charts do **not** render that env), and after the point sweep the reaper deletes expired, **empty** `short_term` datasets. With the opt-in off, an expired dataset is KEPT and the report notes it would have been deleted. Review `stmem/PLAN-short-term-memory.md` before enabling.

**Write-time lifetime validation** (`stm_lifetime.validate_lifetime`): a create/ingest carrying a malformed lifetime (0, negative, bool, non-integer, 64-bit overflow) RAISES loudly — a caller bug must never mint data whose lifetime nobody can reason about. Read-back of stored values uses the lenient `validate_stored_lifetime` (never raises; malformed ⇒ immortal) so the ingest stamper and the reaper can never disagree about the same field.

**Supersede-in-place for distilled sessions (2026-10-14):** `add_memory` replaces a session's previous memory of the SAME kind — covering both `session_history` (re-flushed transcripts) and `project-summary` (the gateway distiller's summaries, which previously APPENDED one copy per session resume; the 2026-10-14 curation pass found ~87 such duplicate pairs). Curated memories without a `session_id` are never touched.

---

## Faithfulness evaluation

Retrieval quality and answer quality are different problems, and only one of them is
visible in a latency graph. A retrieval change can look neutral while the generated
answer drifts away from its sources — the classic failure being a *plausible*
contradiction: right vocabulary, wrong number. This package therefore ships a
**deterministic, offline grounding scorer with a committed golden set**, wired into
the normal test suite so a regression fails a test rather than a customer.

**What the scorer measures.** Content-token coverage of the answer against the
retrieved contexts (0.7 threshold), plus two guards that exist because coverage
alone is not grounding:

- a **numeric-contradiction guard** — without it, an answer that swapped
  "euclidean distance" for "cosine" while keeping the context's vocabulary scored
  **1.0**, a green light that means nothing;
- a **negation guard** (two-token patterns, so "fails to" and "unable to" count) —
  an answer that inverts a claim reuses every content token of it.

**What it deliberately does not measure.** Fluency, completeness, usefulness, or
whether the answer is *right* about the world — only whether it is supported by the
contexts it was given. A lexical scorer cannot see paraphrase, so a faithful answer
phrased entirely in synonyms scores low; that limitation is stated in the reference
rather than papered over.

**The gate.** `scripts/ci_eval_gate.py` compares fresh results against the
committed baseline and fails on a per-case regression (default tolerance 0.02), a
faithful-set mean below 0.80, or **any** growth in the aggregate unsupported-claim
count (`--max-unsupported-growth`, default 0). Two properties make it a gate
rather than a report:

- the faithful/partial labels come from the **baseline**, not from the results file,
  so a producer cannot launder a bad case by relabelling it; an unknown case id is
  exit 2;
- malformed input is exit 2, not a pass — a gate that passes when it cannot read its
  input is worse than no gate.

The golden set is 30 hand-written cases including a "plausible-contradiction"
category that reuses the context vocabulary, and a negation-marker family. An
optional LLM judge exists for out-of-band analysis and is **never** used by the gate
(non-determinism in a gate is a bug). Commands, the baseline refresh procedure and
how to add cases: [FAITHFULNESS-EVAL.md](FAITHFULNESS-EVAL.md).

---

## Security

**Dataset password protection:**
- PBKDF2-SHA256, 600,000 iterations (OWASP 2023 minimum), random 16-byte hex salt.
- Stored in `meta.json` as `password_hash`.
- Verified via the `X-Dataset-Password` header (JSON endpoints) or — on the media file-serving route only — a `?password=` query parameter for header-less media tags. Other routes reject a `?password=` query string (audit 2026-12-21); a password string is only ever proof for a dataset that actually has a password.
- API responses strip the hash and add a `has_password` boolean.
- Methods: `create_dataset(password=)`, `has_password()`, `verify_password()`, `set_password()`.

**Brute-force throttling:** password failures are bucket-limited per client identity (`PW_MAX_FAILURES` within `PW_FAIL_WINDOW`, defaults 10 / 300 s). The throttle applies to the REST API *and* the MCP `unlock_dataset` tool. Client identity comes from auth-proxy headers (`X-Auth-Request-Email` / `X-Auth-Request-User`) or the socket peer IP. The `X-Forwarded-For` chain is honoured **only when `RAG_TRUST_PROXY_IDENTITY` is on** — it is **off** by default (bare `X-Forwarded-For` is client-supplied / spoofable, so an attacker can neither bypass the throttle nor read another identity's cached unlock password; all three charts default `trustProxyIdentity: false` — see [CONFIGURATION.md](CONFIGURATION.md)).

**Fail-closed default (D20, 2026-09-24):** a deployment with NO `RAG_API_KEY` and no key registry no longer runs open — unauthenticated requests bind an anonymous registry-client identity whose ONLY grant is the deployment's memory dataset (`MEMORY_DATASET` env, when set): dataset paths 403 (401 at the memory dataset's own password gate), `/api/admin/*` 403, dataset creation 403, while the memory tools keep working. Public surfaces (`/`, `/manage`, `/access`, `/healthz`, `/readyz`, `/metrics`, `/api/oidc-session`, `/api/stats`, staged media) are unchanged; dataset media serving is self-authorizing — the handler checks identity ACL, media token or the dataset’s password, and on a key-configured deployment an anonymous fetch is 403 unless it carries a valid media token or correct password (see [API.md](API.md) § 1). Any configured key (REST, MCP keyset, registry, overlay) restores the normal resolution.

**Multi-user registry keys (D15/D16/D17):** `RAG_API_KEY_CLIENTS` / `RAG_DATASET_ACLS` mint per-user keys with per-dataset ACLs (fail-closed; admin surfaces denied to registry keys; **D19**: through the PCAI LLM gateway the explicit `X-API-Key` delegated identity wins over the co-forwarded admin `Authorization: Bearer`, so per-user ACLs work behind the gateway). With the D16 access store on (`RAG_ACCESS_STORE=1`, chart default `security.accessStore: true`), keys self-select datasets (ACL ∪ selections) and bind a ★ memory dataset; an admin key can mint/grant/rotate/revoke per-user keys from the `/access` **User keys** panel (D17, file-backed overlay at `{DATA_PATH}/access/clients.json` merged with the env registry). **Since D26 (2026-10) every grant carries a mode — `rw` (default) or `ro`** (`RAG_DATASET_ACLS` token form `name:ds1:ro,ds2`, or overlay objects `{"name": "reports", "mode": "ro"}`; plain strings and the legacy ACL form mean rw — byte-compatible, no new env var): on an ro dataset the read surfaces (list/read/search/unlock/select/★-bind) are unchanged, but the write tools — `add_memory`, `delete_memory`, `forget_session`, `dataset_add_documents`, `dataset_delete_documents`, `dataset_replace_document` — and the REST document-ingest/delete plus dataset-manage endpoints refuse without an rw grant (admin identities and store-off/identity-less deployments exempt); 🌐 globals are included for every authenticated identity at mode ro by default, `set_memory_dataset` refuses an ro-only dataset (the one-writable-memory-dataset invariant is unchanged), and precedence across sources is strongest-restriction-wins (env rw ∪ overlay ro ⇒ ro; an explicit per-dataset ro in any source overrides a `*` rw). **Shared playbooks (Feature A)** add one deliberate exception to the rw rule for **scoring**: `record_playbook_outcome` on an existing playbook in the deployment default playbook dataset (`RAG_PLAYBOOK_DEFAULT`) is allowed for any caller who can READ it, so a read-only team member can still score team procedures. Emitting or superseding a playbook is not exempt — it requires write access (and a custom playbook dataset needs rw for any write, scoring included); `set_playbook_dataset` only binds names you can write unless it is the deployment default (bindable by any reader), and deleting a shared playbook needs rw/admin. Full semantics: this section (D26), [API.md § 1](API.md).

**OIDC JWT as a second credential (D21):** with `OIDC_ENABLED=true` (+ required `OIDC_ISSUER`), a verified `Authorization: Bearer <jwt>` (RS256 against the realm JWKS; `iss`/`aud`-as-`azp`/`exp` validated, no discovery — JWKS URL is `OIDC_JWKS_URL` or `<issuer>/protocol/openid-connect/certs`) resolves to the SAME per-user registry identity as the user's minted API key — join key = the `OIDC_IDENTITY_CLAIM` (default `preferred_username`, fallback `sub`) or an explicit `"oidc": "<alias>"` overlay field. API keys stay sufficient alone and valid indefinitely; JWT-only sign-in works (fail-closed zero-dataset identity, then self-select via D16 — chart default `RAG_ACCESS_STORE=1`); JWT identities are never admin (realm `groups` are UA roles, not RAG grants); operator ACL grants apply to key and JWT alike; key and JWT rotation/revocation are independent in both directions; a `"blocked": true` overlay entry kills the JWT path (401); D19 delegation precedence is unchanged (a JWT is honored as the delegated identity only when it arrives via `X-API-Key` behind the gateway); observed JWT-only users surface in `GET /api/admin/clients` as `{"source": "observed"}` entries. Chart wiring: `security.oidc.*` (all three charts, rendered only when enabled). Full semantics: this section (D21); deployment wiring in [DEPLOYMENT.md](DEPLOYMENT.md).

**Browser SSO (D22 — the app is an OIDC client, the Open WebUI pattern):** no gateway configuration needed — the app itself runs the authorization-code flow: `GET /oauth/login` redirects to the realm with a CSRF `state` cookie (constant-time compared at the callback), `GET /oauth/oidc/callback` exchanges the code (form POST to the token endpoint) and verifies the token through the EXACT D21 machinery (RS256/JWKS, iss/aud/exp — no new trust), then plants an HttpOnly `SameSite=Lax` session cookie (`Secure` on https; max-age capped by the token's own `exp`) that page scripts never see. The cookie is one more presented-credential envelope at the LOWEST priority — an explicit `X-API-Key` always wins, never delegation, never admin — so SSO sessions resolve through the identical fail-closed registry machinery (same identity as the user's minted key, zero datasets by default, never admin); `GET /oauth/logout` clears it and the whoami gains `source: "sso-cookie"`. Inert by default: without `security.oidc.sso.enabled` + the client secret + the redirect URI + the D21 issuer, every `/oauth/*` route 404s (a loud startup warning when the flag is set but the rest is missing); the `providerUrl` points at the IN-CLUSTER Keycloak over plain HTTP (sidestepping the platform-CA TLS gap — the external `issuer` stays claim-compared only), and `.well-known` discovery is TTL-cached with a negative cache (the D21 JWKS pattern). Setup is once per deployment: `scripts/configure-oidc-rag.sh` registers `https://<endpoint>/oauth/oidc/callback` in the `ua` client's redirect URIs (idempotent) and writes the ready-to-paste values block to a 0600 temp file under `${TMPDIR:-/tmp}` (stdout shows a masked-prefix block and the path goes to stderr — the full secret is never printed; `clientSecret` is KEY MATERIAL — prefer `clientExistingSecret`). Chart wiring: `security.oidc.sso.*` in all three charts, rendered ONLY when `sso.enabled: true` (default render byte-identical). Covered by tests in `tests/security/test_oidc_identity.py` (inert-by-default 404s, state-cookie CSRF rejection, cookie-lowest-priority envelope ordering, open-redirect guard). Full semantics: this section (D22); the ordered enablement in [DEPLOYMENT.md](DEPLOYMENT.md).

**Identity-gated unified frontend (D23):** `RAG_SSO_GATE=true` (chart `security.ssoGate`, read per request — no restart to flip) folds the three HTML pages into ONE identity-gated shell: the homepage re-glasses into a five-tab app — Datasets (identity-scoped upload/search workspace), Access (D15/D16 checkboxes + unlock/TTL + ★ memory binding + 📘 shared-playbook binding), Admin (the operator dashboard, only for `is_admin` identities), Stats (read-only for everyone) and the D27 MCP Inspector (direct tool calls as the session credential) — with `/manage` and `/access` redirecting into their tabs; anonymous visitors get a minimal 401 "Sign in required" page (a `/oauth/login` link when D22 SSO is configured; probes/health, `/oauth/*` and media bytes stay exempt; disabled = byte-identical public pages). Sign-in: SSO button first, key-paste fallback; the page never embeds an admin key — even in key-unconfigured legacy mode (audit 2026-12-21 Critical 2). The ratified semantics: the gate comes first (SSO + admin keys are the accepted credentials); the admin mints named keys (D17 panel, now in the Admin tab); users see only their datasets including globals (identity-filtered listings); a per-user homepage with memory ★ + shared-playbook binding + TTL unlocks; admin full power (all datasets, user management, delete anything); creator-owned delete (`created_by` stamped at create — identity name, `admin` for admin-key creators; DELETE is owner-or-admin on REST and MCP identically; pre-D23 datasets have no owner and are admin-delete-only, never backfilled); creator publish-global (a creator may toggle their own dataset public, non-creators denied, pre-D23 datasets admin-only); and the Stats tab is read-only for everyone (`GET /api/stats`: identity-filtered `datasets.total` / `visible_to_you` / `documents` / `storage_bytes` + `models[]` + `jobs` + `generated_at` — a user sees their own footprint, an admin the deployment). List rows gain `created_by` + `owned_by_me`; the whoami gains `is_admin` + `flags` (`can_create_datasets` / `sso_enabled` / `memory_dataset`). Chart wiring: `security.ssoGate` (all three charts, rendered only when `true` — default render byte-identical). Full semantics: this section (D23).

**SSO self-mint (D25):** with `RAG_ACCESS_SELF_MINT` truthy (chart `security.accessSelfMint`, read per request — no restart to flip), an SSO-authenticated identity — a verified D21 Bearer JWT, a D22 SSO session cookie, or a D24 trusted-proxy identity header — may mint, and deliberately rotate, a long-lived API key for its OWN registry identity from the Access page: the bridge between the D17 admin-mint panel and SSO sign-in (D21 made JWT-only sign-in work, but the long-lived key still required an admin round-trip — D25 closes the loop). The guarantees are the point: the minted key carries exactly the identity's existing access — self-mint never creates or widens dataset grants (the name comes from the verified identity, never user input); an API-key-authenticated caller is always 403 (a registry key can never mint — the D17 invariant survives); env-authoritative and `blocked` names are refused; the key is shown exactly once and rotation kills the old key immediately. Surface: `GET /api/access/key` (owner-safe masked view: `{enabled, source, identity, has_key, key_masked, datasets, created, oidc, blocked}`) and `POST /api/access/mint-key` (optional `{"rotate": true}`; the FULL key returned exactly once; 409 when a key exists without rotate); the whoami `flags` gains `self_mint` while the anonymous shape stays exactly `{"authenticated": false}`. Bare-env default unset = byte-identical behaviour (mint 409s, flag false); it only ever activates with `security.oidc.enabled` (or `trustProxyIdentity` on G2) and the access overlay on — no SSO identity / nowhere to write the minted entry otherwise. Chart wiring: `security.accessSelfMint` (all three charts, rendered only when `true` — opt-in since the 2026-10-16 audit remediation (`security.accessSelfMint: true`; default render is inert); `false` restores the inert render). Full semantics: this section (D25); wiring in [DEPLOYMENT.md](DEPLOYMENT.md).

**Media tokens (required):** both servers refuse to start without `MEDIA_TOKEN_SECRET` (helm: `security.mediaTokenSecret`). Media URLs emitted by the MCP server always carry a short-lived HMAC `?token=` (scoped to `{dataset}:{relpath}`, TTL `MEDIA_TOKEN_TTL`, default 1 h) — the legacy `?password=` suffix was removed so the dataset password never appears in MCP output, URLs, or logs. The HTML
frontend also uses tokens: it mints a dataset-scoped token (`POST /api/datasets/{name}/media-token`, wildcard `*` path) and appends it to media URLs, so the password only ever travels in the `X-Dataset-Password` request header, never in a URL. **Media-route auth (2026-12-21 Critical 1):** on a key-configured deployment (registry or `RAG_API_KEY`) a credential-less fetch of a passwordless dataset’s media is refused with 403 — a valid `?token=` or the dataset’s correct password is required, and the peer-keyed unlock cache is deliberately not consulted for anonymous callers; unconfigured deployments keep the legacy password/unlock behaviour. The legacy `?password=` on that route is accepted only for a dataset that freshly proves password-protected (and can still ride a legacy caller’s URL); all other routes take `X-Dataset-Password`/unlock only. Access logging is query-safe: the medium/large charts pin gunicorn `--access-logformat` to the path-only `%(U)s` form (no query string), and the base chart’s uvicorn path installs a query-redacting access filter.

**Model connectivity monitoring:** the embedder is the only *required* model, so it is probed automatically every `MODEL_HEALTH_INTERVAL` seconds (default
60) in the background. The result (`healthy` / `unhealthy`, last check time, error) is exposed via `/api/admin/health` under `models.embedder` and shown on the management page. After `MODEL_HEALTH_FAIL_THRESHOLD` (default 3) consecutive failures a warning is logged — **no probe gates on the embedder**: `/healthz` and `/readyz` (API and MCP sidecar) deliberately do not check model endpoints,
    because the embedder is always a remote vLLM/SGLang endpoint and a pod restart cannot bring it back (dropping the pod out of Service rotation would only reduce remaining capacity). The management page's "Test connections" button additionally runs an on-demand live check of **every** configured model (`GET /api/admin/connections`) with three states: healthy (green), not provided (yellow),
    unhealthy (red). Optional models (reranker, VLM, ASR) that are configured but unreachable only log a warning — the system degrades without them.

**Hot model-config reload (no rollout):** model URLs/names/keys are normally injected via env vars (`envFrom`), which are frozen at container start. The charts additionally mount the `-config` ConfigMap and `-model-keys` Secret as **file volumes** (`/etc/rag/config:/etc/rag/secrets`, one file per env key) and set `CONFIG_DIR`. A daemon watcher in both the API and MCP sidecar re-applies those files
into `os.environ` every `CONFIG_RELOAD_INTERVAL` seconds (default 15) and, on change, rebuilds the four model objects and invalidates the RAG cache — kubelet propagates a ConfigMap/Secret edit to the mounted files within ~1s, so a model swap takes effect **without a rollout restart**. The new embedder is verified against its `/v1/models` before being swapped; if unreachable the old configuration
is kept and the error logged. When `CONFIG_DIR` is unset (e.g. local runs) behaviour is unchanged — a rollout is required.

**Local-file allowlist (MCP media):** `inspect_media` / audio queries may only read `file://`/local paths under `MEDIA_ALLOW_PATH_PREFIXES` (default `DATA_PATH/datasets` + `DATA_PATH/staging`); disallowed paths are refused (fail-closed).

**Remote-URL ingest guards (SSRF):**
- `INGEST_BLOCK_PRIVATE_HOSTS` blocks private/loopback/link-local targets — **on by default**. `s3://` downloads are unaffected (only `http(s)://`). Query-time media exempts only this deployment's own media surface: an origin matching `MEDIA_BASE_URL` (scheme + host + effective port) whose path has the server's `/api/datasets/<dataset>/files/<file>` shape — with `MEDIA_BASE_URL` unset (local dev), a loopback host is allowed only on the API's default port `8000` with that shape. Any other loopback target (another pod/host port, another route, a traversal shape) is refused; ingest-time downloads block loopback entirely.
- `INGEST_ALLOW_HOSTS` is an authoritative allowlist: listed hosts bypass the private-block (how in-cluster MinIO/internal ingestions are permitted); when set, hosts not listed are rejected.
- `MAX_URL_REDIRECTS` (default 5) — every redirect hop is re-checked against the policy, so a public URL can't bounce into an internal address.
- `MAX_REMOTE_DOWNLOAD_BYTES` (default 1 GiB) — streams are aborted past this.

**Upload caps:** multipart uploads (dataset files + staging) abort past `MAX_UPLOAD_BYTES` (default 1 GiB). Non-media staged/dataset files are served with `Content-Disposition: attachment` so crafted HTML/SVG can't execute in the origin. The `RAG_API_KEY` gate exempts only health/probes, `/metrics`, the HTML pages, and media/staging serving, matched by explicit route (not prefix matching) -
everything else, including all `/api/admin/*` routes (recreate, import, backfill), requires the key; the value is present in the pod env (`RAG_API_KEY`), so in-cluster automation can kubectl exec + curl with it, no secret lookup needed.

**TLS:** remote model clients **verify certificates by default** against the system trust store. Set `REMOTE_CA_BUNDLE` to a `.crt`/`.pem` bundle (charts: `security.oidc.platformCa.*` mounts the bundle and sets `REMOTE_CA_BUNDLE`) to pin PCAI's private CA — a bundle path that does not exist **fails closed** (raises `RuntimeError`, no silent fallback to unverified) unless `REMOTE_TLS_INSECURE` is explicitly set. For self-signed endpoints with no pinnable CA, opt out explicitly with `REMOTE_TLS_INSECURE=true` (chart: `rag.remoteInsecureTls: true`, default `false`); disabling verification exposes bearer model keys to MITM, so prefer pinning a CA.

---

## Ingestion Sources

Beyond local file uploads, the system ingests from:

- **S3 URLs** (`s3://bucket/key`): uses boto3 for download via `_get_s3_client()`.
- **S3 directory prefixes** (`s3://bucket/prefix/`): lists all supported-type objects under the prefix and ingests them as a batch.
  - **Sync mode** (`sync: true` on `/batch-urls`): after the ingest, stored documents whose `metadata.source` sits under a synced prefix but is absent from the bucket listing are **pruned** (points deleted, counter decremented) — objects deleted upstream disappear from the dataset instead of lingering. URLs with no stored points are force-re-ingested even when their content hash was recorded
    (heals a pruned-and-reappeared file). `sync_dry_run: true` returns the `would_ingest`/`would_prune` diff without touching anything. Known limitation: an object whose *content* changed under the same key is re-ingested (its hash changes) but the old version's points remain — source-keyed pruning cannot see versions.
  - **Watched-source skip state** (`files/.watched_state.json`, opt-in feature): on sync paths the batch consults a per-dataset sidecar recording, per object key, the ETag+Size of the last successfully ingested version. A listed object whose ETag+Size still matches is dropped from the download set *before* any bytes move (no re-download, no re-embed attempt); the state is written after the batch for every object that demonstrably ingested (stored chunks or a content-hash dedup skip), so a failed/zero-output object is re-attempted next tick instead of silently skipped. Content changed under the same key flips the ETag and re-ingests. Sync's prune forgets the fingerprints of upstream-deleted sources (a pruned-and-reappeared object re-ingests). The dry-run reports the split as `would_download` vs `unchanged`. The state is an optimisation, never a correctness gate: a corrupt/missing file degrades to re-downloading everything, and once state exists, deleting a source's documents out-of-band sticks (the reconciler no longer resurrects them). Dataset delete/Recreate clears it. Consumed automatically by the watched-sources CronJob (chart values `watchedSources.*`).
- **HTTP(S) URLs**: downloaded to temp files and processed through the full pipeline (including resizing).

All remote sources are handled via `add_urls_batch()`, which returns a `job_id` immediately and reports progress through the same polled `upload-status/{job_id}` job as file uploads, with the same retry/batch-score logic.

**S3/MinIO configuration**: The S3 client reads connection details from environment variables, supporting both AWS S3 and on-cluster MinIO:
- `S3_ENDPOINT_URL` — custom endpoint (e.g. `http://minio.minio.svc.cluster.local:9000`), stored in ConfigMap
- `S3_ACCESS_KEY_ID` — access key, stored in Kubernetes Secret
- `S3_SECRET_ACCESS_KEY` — secret key, stored in Kubernetes Secret

When `S3_ENDPOINT_URL` is unset, the default boto3 credential chain (IAM roles, `~/.aws/credentials`) is used. The Helm `s3` section is optional — excluding it leaves the env vars empty and falls back to default credentials.

**Retry logic**: S3 downloads (`_download_s3`) and prefix listings (`_list_s3_prefix`) use `retry_call` with 3 attempts and linear backoff (longer for connection errors), matching the embedding consumer's retry behavior.

---

## Storage & Metadata

**Per-dataset metadata** (`meta.json`): `name`, `description`, `caption_with_asr`, `caption_with_vlm`, `created`, `document_count`, `password_hash`, `file_type_counts` (dict of per-type doc counts), `ocr` (scanned-page fallback), `rrf` (per-dataset weighted-RRF defaults, when set), `contextual` (ingest-time contextual retrieval), and the embedder fingerprint (`embedder_model`, `embedder_dim`, `contextual` mode, `embedder_updated_at`) — plus the short-term-memory fields on post-STM datasets: `lifetime` (stored for EVERY create, `null` included: the explicit null IS the "immortal" stamp; an ABSENT key = a pre-STM dataset, read as immortal) and `kind` (omitted for normal datasets; the exact string `"short_term"` is the only value any reaper path acts on).

**Dataset management:**
- Each dataset = one Qdrant collection named after the dataset.
- Document counts are maintained incrementally on ingest/delete; the per-read Qdrant count sync is deferred by default (`RAG_DEFER_COUNT_SYNC=true`; set `false` for exact counts on every read at the cost of N Qdrant round-trips — see [CONFIGURATION.md](CONFIGURATION.md) and [SCALE.md](SCALE.md) § 5).
- `file_type_counts` tracks per-type document counts (e.g., `{"pdf": 42, "image": 13}`).
- `original_source` field preserves the original basename alongside the stored `source` PVC path.
- Document deletion by Qdrant point ID (`PointIdsList` selector with `wait=True`).

**Scheduled backups (opt-in CronJob, `backups.*`):** exports EVERY dataset on a
schedule via `GET /api/datasets/{name}/export` and uploads the `.tar.gz` archives to
the configured S3/MinIO bucket (dedicated bucket — never a watched-sources prefix, or
the exports re-ingest as documents). Password-protected datasets are covered too when
`backups.protectedPasswords.existingSecret` names a Secret whose keys are dataset names
and values their passwords (mounted read-only into the backup pod; a protected dataset
without a matching key is skipped with a loud `SKIP-PROTECTED` log line). Exports carry
`meta.json` (password hash stripped — restoring a protected dataset needs `password` on
the import call), `documents.jsonl` (payloads only, **no vectors**) and `files/`.
Restore: `POST /api/admin/datasets/import` (multipart upload or `{"s3_uri": ...}` —
pulls straight from the backup bucket), which re-embeds on the way in; poll
`upload-status/{job_id}`. `backups.retentionDays` > 0 prunes exports older than N days.

**Endpoint verification** (at startup): the embedder is pinged via OpenAI-compatible `GET /v1/models` and raises `RuntimeError` if unreachable (it is the one required model); reranker/vlm/asr are optional — if unreachable, a warning is logged and startup proceeds without them.

**Admin storage stats:** `/api/admin/storage` returns PVC disk usage (total/used/free/utilization) and per-dataset breakdowns with file-type sub-items (docs + bytes per type). Runs in a thread pool (via `run_in_executor`) so health/readiness probes stay responsive during large collection scans. File-type backfill uses paginated Qdrant scroll (256 points at a time, capped at 50k) with
`PayloadSelectorInclude` to fetch only `metadata.source` instead of full payloads — preventing memory spikes and event-loop blocking that previously caused pod crashes on the management page.

**Qdrant cluster storage view:** `/api/admin/health` additionally reports `qdrant.cluster` — per-replica shard placement from Qdrant's `/cluster` API plus the configured per-replica PVC size (chart sets `QDRANT_PVC_SIZE` from `persistence.qdrant.size`). For a sharded cluster (scale charts, one RWO PVC per replica, none mounted on the API pod) the management page's Qdrant card shows shard counts
per replica and total shards instead of "disk usage unavailable"; the single-replica chart keeps showing exact PVC usage via the read-only mount. Exact on-disk bytes per replica are not exposed by Qdrant's API, so this view is for storage-spread awareness, not byte accounting (use `kubectl exec ... df -h /qdrant/storage` or kubelet volume metrics for exact bytes).

**Embedder fingerprint + recreate guard:** each dataset records the embedder model + vector dimension in `meta.json` (`embedder_model`, `embedder_dim`) the first time it is touched. After an embedder change the guard compares the configured embedder against the stored fingerprint and fails loudly (HTTP 409 / `EmbedderMismatchError`) on ingest/search instead of silently mixing vectors — dimension
mismatch (collection can't accept the vectors) or same-dimension-different-model (semantically incompatible) both raise. There is **no automatic re-embedding**; rebuild via the "Recreate" button on the management page or `POST /api/admin/datasets/{name}/recreate`, which drops the old collection and re-ingests the dataset's on-disk originals with the current embedder (async; poll `GET
/api/datasets/{name}/upload-status/{job_id}`). The dataset's contextual-retrieval mode rides the same fingerprint (`contextual`): a later mode flip is **warned about, never an error** — mixed context modes inside one dataset are permitted by design, and per-point `metadata.contextualized` records which points are which. **Alias groups** (`models.embedder.extra.alias` — a model id, list, or comma-separated string) declare ids that must be treated as THE SAME embedder (e.g. a quantized FP8 redeploy of the same base model): datasets indexed under an aliased id keep working after the swap without a recreate; aliases excuse the model name only — a dimension mismatch still fails loudly.

---

## Batched HTTP Calls

The ingestion pipeline minimises HTTP round-trips to external services by batching at every layer:

| Call | Batch method | HTTP requests per sub-batch (~64 docs) |
|------|-------------|---------------------------------------|
| **Embedding API (text-only)** | `input: [chat_template_text1, ...]` — 1 POST with all text-only docs | 1 (was 64) |
| **Embedding API (multimodal)** | Individual `messages` POSTs, concurrent via `asyncio.gather` | N (N = # of multimodal docs, typically ~4) |
| **Qdrant dedup** | `query_batch_points` with server-side `score_threshold` — 1 POST for all embeddings | 1 (was 64) |
| **Qdrant upsert** | `client.upsert(points=[...])` — all points in one call | 1 |
| **Reranker** | `/rerank` POST with all documents per query; multiple queries concurrent via `asyncio.gather` | 1 per query |
| **Qdrant payload stripping** | `client.retrieve(ids=[...])` + grouped `client.set_payload` by unique payload | 1 retrieve + N set_payload (N = unique payload groups) |

Text-only and multimodal embedding paths run **concurrently** via `asyncio.gather(text_task, mm_task)` — while the text batch is processed by the GPU, the multimodal path fetches media and fires off individual requests in parallel.

For a typical PDF sub-batch (~60 text + ~4 image docs): **~5 HTTP requests** instead of 64. For the Stacks project (~8k chunks, mostly text): ~625 requests instead of ~8,000.

---

## Edge Case Fixes (v0.4.0)

### PDF Processor (`pdf_processor.py`)

| Fix | Impact |
|-----|--------|
| **All-image page flush** | Pages with only images (no text blocks) now flush `current_text`/`current_images` before `continue` — cross-page overlap was silently dropped |
| **`_MAX_IMAGES_PER_CHUNK` cap fix** | Images beyond the 20-per-chunk cap are now re-emitted as standalone chunks instead of silently lost |
| **CMYK → RGB conversion** | `n==4` (CMYK) images now converted to RGB via `pymupdf.Pixmap(pymupdf.csRGB, pix)` — was producing unreadable CMYK PNGs |
| **`_extract_page_blocks` exception logging** | Image extraction failures now log a warning with image index and page number instead of silent `pass` |
| **Bbox float comparison** | Image block matching uses `_bbox_close()` with 1.0pt tolerance instead of exact float equality |
| **Degenerate image filtering** | Images <10×10px or <1000 total pixels filtered out; max 20 images per chunk — fixes 400 errors from hundreds of 541×1 horizontal-rule images |

### General Processors

| Fix | File | Impact |
|-----|------|--------|
| **`<hr>` element** | `html_processor.py` | `text == "\n---\n"` (comparison) → `text = "\n---\n"` (assignment) — horizontal rules were silently dropped |
| **JSON arrays in logs** | `log_processor.py` | JSON-lines parser checks `isinstance(obj, dict)` before `.items()` — arrays/scalars crash fixed |

### API / Pipeline

| Fix | File | Impact |
|-----|------|--------|
| **Temp file leak** | `api_server.py` | Batch-files temp files cleaned up in `finally` block on success path (was only cleaned on error) |
| **Consumer thread crash** | `dataset_manager.py` | Consumer thread wrapped in top-level try/except; errors propagated as `{"status": "error"}` instead of silent data loss |
| **Embedding count mismatch** | `rag_system.py` | After `aembed_documents`, checks `len(embs) != len(docs)` — logs warning and truncates to prevent `zip()` silently dropping docs |
| **Qdrant outage** | `rag_system.py` | `get_collections()` wrapped with `retry_call(max_attempts=3)` — retries instead of crashing on transient Qdrant unavailability |
| **Single-file upload crash** | `api_server.py` | Catches `FileNotFoundError` (404) and broad `Exception` (500) in addition to `ValueError` (400) |

---

## Upload UX

**Batched upload with progress**: Files go out in batches of 5 (a same-named file gets a solo batch) — ONE multipart `fetch` POST to `/api/datasets/{name}/batch-files` per batch → ONE job → ONE status poller (3 batches in flight), not one request + poller per file. Progress state (`📤` → `📦` → `⚙` → `◐` → spinner → `✓`) is driven by the job's event stream.

**Folder uploads**: the drop zone accepts a FOLDER as well as files, and the
**📂 Upload Folder** button opens a directory picker (`webkitdirectory`). The
folder is expanded into its files client-side — dropped directories are walked
with the entries API (`readEntries` answers one bounded batch per call and is
drained to EOF), picked ones read `webkitRelativePath` — and the files then
enter the SAME batched pipeline described above, so the per-file
`MAX_UPLOAD_BYTES` cap, the per-file progress lines and Retry-Failed are
unchanged. Dot entries (`.git`, `.venv`, `.DS_Store`), Office lock files
(`~$…`) and `Thumbs.db`/`desktop.ini` are skipped (an explicitly dropped root
is taken as-is); one unreadable member never discards the rest of the folder;
and a pick above 1000 files asks for confirmation before queueing. Folders are
FLATTENED: the stored `files/` name stays the per-file
`uuid_<stem><suffix>` the single-file path already produces, so a subfolder
path is not carried into a citation `source`.

**Chunk count accumulation**: Per-file chunk counts are accumulated across sub-batches via `_fileChunkTotal` map. A file split across multiple sub-batches shows its total chunk count (e.g., `✓ 2,048 chunk(s)`) instead of just the last sub-batch's count.

**Estimated chunk totals**: The "preprocessed" progress event includes `total` (estimated total chunks for the file). During embedding, the line shows `128 / (est.) 1,024 chunks embedded…` once the total is known. The estimate arrives after the generator finishes extracting the file — the frontend updates from `128 chunks embedded…` to `128 / (est.) 1,024 chunks embedded…` when it arrives.

**Failure resilience**: a transient status-poll error just keeps the poller running; a failed file goes red and stays retryable from the Retry-Failed button; at job completion the client reconciles terminal state and chunk counts against `job.result.files` (the server keeps only the last 500 events per job, so the event stream alone is not authoritative at the end).

---

**Environment variables** (`model_config.py`):
```
MODEL_<ROLE>_NAME       — model name
MODEL_<ROLE>_URL        — full remote URL
MODEL_<ROLE>_API_KEY    — API key / service-account token
MODEL_<ROLE>_CLASS      — "MultiModalEmbeddings" | "MultiModalReranker" | model-class name
MODEL_<ROLE>_EXTRA      — JSON of additional constructor kwargs
```

**Four roles:** `EMBEDDER`, `RERANKER`, `VLM`, `ASR`.

**S3 / MinIO** (optional):
```
S3_ENDPOINT_URL       — custom endpoint (e.g. http://minio.minio.svc.cluster.local:9000)
S3_ACCESS_KEY_ID      — access key
S3_SECRET_ACCESS_KEY  — secret key
```

Factory functions `build_embedder()`, `build_reranker()`, `build_vlm()`, `build_asr()`, `build_all()` construct model instances from env vars, falling back to `None` for any missing role.

**Model catalog note:** the historical `pcai_models.py` catalog is **not shipped** in the image — it is docker-ignored because it hardcoded PCAI-internal credentials, and `src/multimodal_rag/utils/__init__.py` lazy-loads it only for the catalog slugs it knows, raising a clear error when the module is absent. In the deployed image, models are selected purely through the `MODEL_<ROLE>_*` env vars above (`EMBEDDER`, `RERANKER`, `VLM`, `ASR`). The lazy loader recognises these catalog slugs when a local checkout supplies the module: `qwen38_27B`, `deepseek_v41_flash_552B`, `glm_53_flash_331B`, `glm_53_flash_331B_sproket`, `vllmsr_d3_turbo_27b`, `qwen3_vl_8B`, `qwen3_vl_reranker_8B`, `whisper_large_v3_turbo`, `cohere_transcribe_2_0`, `cohere_transcribe_3_2b`, `qwen3_tts_1_7B`, `fish_s2_pro_4B`. Their classes and deployment status live in that out-of-image file, not in this server.

`pcai_model_classes.py` also defines the composable `SpeechFlowModel` (ASR → LLM → TTS) and helpers such as `strip_tool_markers()`. These are library building blocks for custom chat/agent code — **not** MCP tools or REST routes exposed by this server: the 26 MCP tools in [MCP.md](MCP.md) § 2 are the entire MCP tool surface, and `SpeechFlowModel` has no callers in `src/` or `scripts/`.

**Deployment** (Helm chart): 2-container pod (API server port 8000 + MCP sidecar port 9090), Qdrant StatefulSet with dedicated PVC, PCAI VirtualService on `istio-system/ezaf-gateway` (timeout 660s), AuthorizationPolicy via `oauth2-proxy`, Kyverno pod security policy.
