# AEGIS scan `scan_ef9e3e877cc1` — review and remediation

**Date** 2026-12-09 · **Repo** `/home/andrew/Code/HPE/MultimodalRAG` · **Bundle** `.scratch/bundle/`
**Evidence bundle** `.scratch/security-remediation-20261209/` — ledger, per-zone reports, both cross-validation reviews, per-finding verdict tables.

## Bottom line

| verdict | findings | what happened |
|---|---|---|
| **fixed in code/config** | **12** | 8 dependency CVEs (floors raised to the newest releases), 2 shell-execution sinks, 1 unconditional TLS-verification bypass, 1 duplicate of a shell sink |
| **false positive** | **19** | env-var NAME constants, test fixtures and heuristic misfires — annotated in place, no behaviour change |
| **accepted risk** | **53** | live credentials in six files that are untracked, gitignored, never committed, excluded from the image, from chart packaging and from the hardlink mirror — **operator action: rotate** |

Test suite: **2413 passed, 2 skipped, 1 xpassed, 0 failed** (baseline before this work: 2395 passed,
**1 failed**, 2 skipped, 1 xpassed). 17 regression tests added; all three fixes mutation-verified.

## 1. How the bundle was reviewed

Every finding was re-derived from the repository rather than taken at face value:

1. Each (engine, rule, file) group was located in the working tree and read (37 groups over 84 findings).
2. Per file: tracked? ignored? ever committed (`git log --all -- <path>`)?
3. Packaging exposure: `.dockerignore`, `helm*/.helmignore`, `hardlink_config.json`, and the mirror tree
   itself on disk.
4. JWTs decoded (header + claims, no verification, no network) to separate live from stale credentials.
5. Dependency work: PyPI metadata for the four packages (release date, `requires_python`, wheel matrix)
   fetched in-cluster; API-usage grep for the APIs those major bumps remove.
6. Four zone implementers wrote the fixes (disjoint scopes recorded on shared tasks task-1..4); two
   cross-validation reviewers checked the result at different angles; every claim was then re-checked
   against the tree by the lead.

## 2. Fixed (12 findings)

### 2.1 Dependency CVEs — 8 findings, 4 packages

Floors were older than the CVE fixes. Raised to the **newest release** (not merely to the fixed
version, which is what AEGIS's own remediation agent proposed — Pillow 10.0.1 / cryptography 42.0.4),
keeping the documented PIN POLICY (floor resolves fresh at build; only `openai` is an exact pin).

| package | was | now | newest release | CVEs closed | wheel for the image (python 3.14.10) |
|---|---|---|---|---|---|
| Pillow | `>=10.0.0` | `>=13.0.0` | 13.0.0 (2026-10-16) | CVE-2023-4863 (libwebp, CISA KEV, EPSS 0.72), CVE-2023-44271 | cp314 manylinux wheels published |
| cryptography | `>=42.0.0` | `>=51.0.1` | 51.0.1 (2026-12-04) | CVE-2024-26130 | `cp39-abi3` wheel (stable ABI, covers 3.14) |
| gunicorn | `>=21.2.0` | `>=27.0.1` | 27.0.1 (2026-11-12) | CVE-2024-1135 | pure python |
| jinja2 | `>=3.1.0` | `>=3.1.6` | 3.1.6 | CVE-2024-22195 | pure python |

`docker/requirements.txt` (gunicorn, jinja2, Pillow, cryptography) and `pyproject.toml` (the three that
are also local-dev dependencies; Pillow stays image-only). Each floor carries a comment naming the CVE,
the fixed version and the release date. Compatibility checked against the APIs those majors removed —
the repo uses only `Image.open/resize/Image.Resampling.LANCZOS`, `hashes/padding/rsa` and a stock
gunicorn CLI.

### 2.2 Command execution through a shell — 3 findings (2 sinks)

- `hardlinker.py::secret_scan_gate` — `os.system(f'bash "{scanner}" "{dest}"')`. Replaced with
  `subprocess.run(["bash", scanner, dest], …700)` + output passthrough + the identical fail-closed
  `_gate_failure_exit()`. A quote or space in either path can no longer be re-parsed by a shell — the
  mutation test reproduces the old `unexpected EOF while looking for matching "` failure.
- `openwebui_extension/sql_lessons/eval/replay.py::run_executor` — `subprocess.run(executor, shell=True, …)`.
  Now `shlex.split(executor)` + `shell=False`; the question still travels on **stdin**. Every exec
  failure (`OSError`: missing binary, EACCES, ENOEXEC, directory), an unparsable string and an empty
  argv return the function's existing `"<executor error> …"` string instead of killing the eval loop.
  `openwebui_extension/sql_lessons/README.md` updated: `--executor` is an argv command, not a shell command.

### 2.3 TLS verification disabled — 1 finding

`src/multimodal_rag/dataset_manager.py::DatasetManager._verify_endpoint` built its `/v1/models` probe
with an unconditional `verify=False` while sending `Authorization: Bearer <api_key>` — a MITM could
read the model key. It now uses the fleet's single policy helper
`utils.pcai_model_classes._client_verify(remote=True)` (lazily imported): **`REMOTE_CA_BUNDLE` set →
verification ON against the pinned platform CA**; unset → the documented legacy self-signed fallback
with its one-time warning, so existing deployments are unchanged.

## 3. False positives (19 findings) — annotated, no behaviour change

| rule | n | what the scanner matched | why it is not a defect |
|---|---|---|---|
| AEGIS-SAST-015 | 9 | `TOKEN_EMBEDDER_URL_ENV = "RAG_TOKEN_EMBEDDER_URL"`, `RAG_API_KEYS_ENV = "RAG_API_KEYS"`, `REST_API_KEY_ENV = "RAG_API_KEY"`, `UNIVERSAL_API_KEYS_ENV = "MCP_API_KEYS"`, `WEBHOOK_SECRET_ENV = "RAG_WEBHOOK_SECRET"` | each value is the **name** of an environment variable, not a credential <!-- secret-scan:allow: the quoted values are env-var NAMEs, not credentials --> |
| AEGIS-LLM-001 | 3 | a `Path.write_text(...)` fixture and two `_has_real_text` / `_bm25_indexable_text` assertion arguments | no SQL anywhere in those lines |
| AEGIS-LLM-002 | 2 | `exec(compile(...))` in two tests | one test **executes the gate script it rendered from the chart** — that is the test; the other compiles only poll helpers of a script that cannot be imported |
| AEGIS-LLM-005 | 1 | `assert "verify=False" in values` | a documentation assertion about the chart's comment, not a TLS client |
| AEGIS-LLM-010 | 3 | `password="correct-pw"`, `password="saved-pw"`, a fake media-token fixture | stub values in offline unit tests |
| AEGIS-SECRET-010 | 1 | `scripts/pcai-token:164` `TOKEN="$(fetch_token_from_ns "$ns")"` | assignment from command substitution; no literal |

Each got a `# nosemgrep: <RULE-ID> — <reason>` comment on the preceding line (opengrep is a semgrep
fork, so that is its native suppression form) so the next scan is clean and the intent lives in the
code. The env-var constants were **not** renamed — other modules import them.

The constants quoted in that table carry a `secret-scan:allow` HTML comment (invisible when rendered):
the hardlinker's pre-mirror gate scans the mirror payload, and to the scanner's assignment pass a
documentation line quoting an `X = "Y"` pair is indistinguishable from a real assignment. The marker
suppresses that pass only — the HEX64, AKIA, PEM and JWT patterns still scan the line.

## 4. Accepted risk (53 findings) — live secrets in non-shipped files

| file | findings | tracked? | ignored by | ever committed? |
|---|---|---|---|---|
| `src/multimodal_rag/utils/pcai_models.py` | 28 | no | `.gitignore:22` | never (`git log --all` empty) |
| `helm-scale-large/local/secrets.g2.yaml` | 8 | no | `.gitignore:30` (`helm*/local/*`) | never |
| `helm-scale-medium/local/values.g2.yaml` | 8 | no | idem | never |
| `helm-scale-large/local/values.omnilife.yaml` | 5 | no | idem | never |
| `helm/local/secrets.schneider.yaml` | 4 | no | idem | never |

Containment verified independently of the ignore rules:
- **Image** — `.dockerignore` excludes `pcai_models.py` and `helm*/local`.
- **Chart package** — every `.helmignore` starts with `local/`; live values are never packaged.
- **Hardlink mesh** — `hardlink_config.json` ignores `pcai_models.py`, and the mirror tree contains
  **none** of the six files (checked on disk).
- **Permissions** — site files were already `600`; `pcai_models.py` was `644` and was tightened to `600`.

**This is where the real risk is.** 22 of the 26 JWT access tokens are still **live** (`exp` between
2027-01 and 2027-12); only the four omniLife / Schneider tokens have expired. The scanner's claim that
they are "committed in source" is factually wrong, but they are valid PCAI platform credentials in
plaintext on this workstation. See operator actions.

## 5. Test-suite work

- **Baseline failure fixed.** `test_p2_33_image_interpreter_matches_ci` compared the image's pinned
  `3.14.10` with CI's `python-version: "3.14"` — structurally wrong, because `setup-python` takes a
  major.minor series while the Dockerfile deliberately pins a reviewed patch. It now compares the
  series and still fails on 3.13-vs-3.14 drift.
- **17 regression tests added**, all mutation-verified:
  - `tests/security/test_tls_verify_policy.py` (6) — CA-bundle wiring, legacy fallback, missing-bundle
    fallback, bearer header, URL shape, `model is None`.
  - `tests/security/test_shell_injection_guards.py` (11) — metacharacters stay literal, `$(...)` not
    executed, stdin preserved, the OSError/ValueError/empty error contracts, hardlinker argv integrity
    with a `dest` containing a space, a semicolon and a quote, and the fail-closed exit 1.
- Mutation checks: `verify=False` back → CA test fails; `shell=True` back → 2 tests fail; `os.system`
  back → the hardlinker argv test fails with the real shell parse error.
- None of the 8 heuristic-flagged tests was rewritten to silence a scanner; only annotations were added.

## 6. Cross-validation (what the reviewers caught)

Two independent reviewers ran read-only against the ledger and the tree.

**Wave 2 — execution completeness (Qwen3.8-27B)**: no P1. Confirmed all 12 fixed findings in-tree, no
surviving unverified TLS client or shell sink in production code, only two manifests pin the four
packages, and all 84 findings triaged. Caught: **no test would fail if `shell=True` returned**, the
hardlinker fail-closed gate had **zero** coverage, a stale README sentence still called `--executor` a
shell command, and a verdict row mislabelled a code fix as a false positive.

**Wave 1 — factual integrity (Inkling-2-Small)**: caught **9 llm annotations, not 8**; that the replay
error contract was only partially preserved (`PermissionError`/`IsADirectoryError`/`ENOEXEC` still
escaped, because only `FileNotFoundError` was caught); that two new comments overstated their claims
(the shlex comment said all well-formed strings behave as before — false for env prefixes/pipes; the
lazy-import comment claimed a cycle that does not exist); and that the `pcai-token` comment implied a
suppression marker that is not there.

All of it was fixed in this tree before the final run: the OSError contract (with a new test), the two
comments, the pcai-token comment, the README sentence, the verdict row, and the 17 regression tests.

## 7. Verification evidence (final)

```
pytest -q (full suite)            2413 passed, 2 skipped, 1 xpassed, 0 failed   (~87s)
baseline before this work          2395 passed, 1 failed,  2 skipped, 1 xpassed
new regression tests               17 passed; each of the three fixes mutation-verified
ruff check (all changed files)     All checks passed
ruff format --check (new files)    clean (4 touched files carry PRE-EXISTING drift elsewhere)
helm template (all charts)         exercised by the deploy tests, which ran (helm v4.3.0 present)
py_compile / bash -n (changed)     clean
fleet secret scanner on the tree   CLEAN
```

## 8. Operator actions (cannot be done from a session)

1. **Rotate the 22 live PCAI access tokens** in `src/multimodal_rag/utils/pcai_models.py` and the
   `helm*/local/*` values files (exp 2027-01 … 2027-12); the four in `values.omnilife.yaml` /
   `secrets.schneider.yaml` are already expired.
2. **omniLife REST key** — `helm-scale-large/local/values.omnilife.yaml` `security.apiKey` is a live
   32-char key in plaintext. Rotate it and move it to `security.existingSecret` (the chart supports it;
   `''` auto-generates per install). Left in place deliberately: it is the live site values file and
   changing it silently would break clients on the next deploy.
3. Decide whether AEGIS should scan gitignored paths — 53 of 84 findings live in files the repo's own
   gates exclude. If not, add a scan-scope exclusion; no blanket ignore file was added here, because it
   would also hide a future real leak in those paths.
4. `pip install -e .` on this workstation will now try to fetch Pillow>=13 / cryptography>=51 /
   gunicorn>=27 (`.venv` has 12.3.0 / 50.0.1 / 26.2.0). Expected; the image resolves fresh at build time.

## 9. Residual items found but NOT changed (out of the report's scope)

- `scripts/configure-oidc-rag.sh:38` — `curl -k` fallback when no CA bundle exists, on calls that carry
  the Keycloak admin password. Behaviour is deliberate and pinned by two tests; the file is a shared
  fleet script. Suggest failing closed or gating behind an explicit opt-in.
- `tests/benchmark.py` (`--insecure`, explicit opt-in) and `tests/embeddings/old_tests/` (an archived
  one-off with unconditional `verify=False`) — test/archive code, not runtime paths.
- `hardlinker.py` gate calls can raise an uncaught `subprocess.TimeoutExpired`; that is still
  fail-closed (non-zero exit, no CLEAN) but without the documented message. Pre-existing in the sibling
  `secret_scan_gate_files` too; left alone to keep the diff minimal.
- `utils/fleet_reconcile.py:555` invokes the hardlinker without a timeout (pre-existing; shared fleet file).

## Appendix

- `findings-table.md` — all 84 findings, one row each, with verdict and action.
- `findings-verdicts.json` — the same as machine-readable data.
- `LEDGER.md` — the remediation ledger the reviewers checked.
- `reports/` — per-zone implementer reports with their own diffs, plus both cross-validation reviews.
- `PLAN.md` — the initial triage and zone partition.
- `verify.py` / `verification.txt` — 25 machine assertions over the fixed tree (floors, helper wiring,
  argv lists, annotation counts, git-tracking, file mode); **25 / 25 pass**.