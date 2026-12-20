## Automated Tests

Automated tests live in `tests/` and `anagnorisis_core/tests/`, split into tiers based on their hardware requirements.

The test container (`tests/Dockerfile.test`) is a thin layer on top of the production `anagnorisis:cuda` image (adding only `pytest` and `colorama`). Build the app image once (`docker compose build`) and the test image builds in ~2 seconds against the exact environment that ships—no duplicate CUDA/PyTorch download.

For everyday manual use, `./tests/run_tests.sh` wraps all test tiers into one-word commands (`fast`, `smoke`, `gpu`, `clean`, `all`). See `tests/commands.sh` for both the wrapper shortcuts and the raw Docker Compose commands.

### Two suites, split along the engine boundary

`pytest.ini` points at both suites and skips `@pytest.mark.gpu` by default, so a bare `pytest` runs all fast CPU/engine/security tests. Running one suite at a time tells you which side of the boundary a failure is on.

**`anagnorisis_core/tests/` — the engine.** These must pass with no Flask, no
database and no browser present, because that is exactly the situation anyone
who installs the package on its own is in — the data server included. Verified
by copying only
`anagnorisis_core/` into an empty tree and running them there.

| Test file | Covers |
|---|---|
| `test_caching.py` | `RAMCache` TTL & thread-safety; `DiskCache` round-trip, TTL, corrupt-shard recovery (live cache, fresh reader, and reusability afterwards), atomic writes, warming callback, write-back; `TwoLevelCache` RAM-first / disk-fallback |
| `test_cache_multiprocess.py` | Two real processes writing one cache directory: neither loses its entries. Guards the read-modify-write race that file locking now prevents |
| `test_core_boundary.py` | No module under `anagnorisis_core` imports `src`, Flask or SQLAlchemy — by AST, so a mention in a docstring does not count. Also that the media-type taxonomy ships with the package |
| `test_model_hash.py` | The model fingerprint is stable across processes, changes when weights/task/dimension change, and is computable **without loading the model** — the property the search path depends on |
| `test_embedder_no_network.py` | The embedding model never fetches a URL it finds inside text. Includes a test that the *unpatched* code does reach the network, so the suite cannot pass vacuously |
| `test_description.py` | The one canonical description: section order, the injected describer, the remote-file branch, the data server's two omissions, and the sidecar reader's caps |
| `test_api_search_and_ratings.py` | Name search without an index; unindexed files dropped rather than ranked last; results are VFS URLs; hidden directories skipped; remote paths refused rather than downloaded; ratings survive a rename; your rating outranks the model's |
| `test_sinks_and_describe.py` | `.meta` is never overwritten, deletion regenerates it, no path is published, no `.partial` files remain, and a file still being copied is not described |
| `test_training_pairs.py` | Reading memory files: the rating comes off line 1 and never reaches the embedder; the gather loop reads every usable file |
| `test_metadata_proxy.py` | `quantize_embedding()` — zero embedding, output length, alphabet, histogram equalisation, similar/orthogonal embeddings |
| `test_file_paths.py` | `resolve_subpath()` — `../`, multi-hop, URL-encoded and double-encoded traversal, absolute escape, symlinks; `authorize_vfs_path()`; `get_folder_structure()` |
| `test_common_filters.py` | `_normalize_text()` — accents, separators, case folding; `filter_by_text(mode='file-name')` |
| `test_recommendation_engine.py` | `sort_files_by_recommendation()` and `weighted_shuffle()` — rating ordering, all-`None` ratings, single-file edge case, non-negative finite scores |

**`tests/` — the application, and the seam.**

| Test file | Covers |
|---|---|
| `test_config_loader.py` | `${VAR:-default}` substitution, plain `$VAR`, missing env vars, nested YAML, invalid YAML |
| `test_task_manager.py` | Task submission, FIFO order, worker survives an exception, cancel, pause/resume, history, `get_state()` |
| `test_db_models.py` | `export_db_to_csv()` / `import_db_from_csv()` round-trips |
| `test_description_consumers.py` | The seam: the text search embeds, the text the UI shows, and a memory file's body are one string |
| `test_core_reexports.py` | The application's re-exports of moved engine code still resolve, and its soft hash is identical to the engine's |
| `test_routes_smoke.py` | Every page answers without a 500. **Opt-in** (`ANAGNORISIS_ROUTE_TESTS=1`): building the real app leaves background threads running, so pytest would not exit |

### Tier 3 — Security tests (no GPU required)

```
docker-compose -f tests/docker-compose.test.yml run --rm anagnorisis-test pytest tests/test_security_path_traversal.py -v
```

`test_security_path_traversal.py` covers:
- `_looks_like_path` / `_has_parent_segment` helper logic
- Flask `before_request` middleware: query params, JSON body (nested & list), form data
- All standard traversal variants: `../`, `%2e%2e/`, `%252e%252e/`, backslash, mixed-case `/ETC/`
- `/etc/` and `/proc/` blocked; safe paths (normal filenames, image paths) pass through

### Tier 2 — ML model tests (requires GPU; reuses `./models`)

GPU model tests live in `tests/test_gpu_models.py`, marked with `@pytest.mark.gpu` (skipped on bare `pytest`, opt-in with `-m gpu`). They use small sample media files already checked into the repository and reuse weights already downloaded in `./models/` (and unload each worker subprocess between classes so models never fight for VRAM on 8 GB cards):

```bash
./tests/run_tests.sh gpu
# or directly:
docker compose -f tests/docker-compose.test.yml run --rm anagnorisis-test pytest -m gpu -v
```

`tests/test_gpu_models.py` covers:
- **`TestOmniEmbedderGPU`**: loads `OmniEmbedder`, embeds a real image, audio clip, video clip, and text file, verifies dimension, finiteness, and basic cross-modal ranking, and asserts that the CPU `QueryEmbedder` matches the GPU worker (`cosine > 0.99`, so search queries stay aligned with indexed file vectors).
- **`TestOmniDescriptorGPU`**: loads `OmniDescriptor` (Gemma 4), describes a real image, audio clip, video clip, and text snippet, and checks each output is non-empty and not flagged by `looks_like_a_refusal()`.
- **`TestUniversalEvaluatorGPU`**: runs `predict()`, a 3-epoch `train_full()` loop into a temporary folder, verifies progress callbacks, checkpoint writing, `.hash` mirroring, and transparent subprocess reload after `unload()`.

### TODO — Structural improvements (future work)

- **Shared test fixtures** — create `tests/fixtures/` with one real JPEG, WAV, and TXT file reused across all engine tests instead of generating synthetic data per test.
- **Two-tier CI** — run Tier 1 & 3 tests in GitHub Actions on every push (no GPU needed); keep Tier 2 as manual Docker-only tests.
- **`src/metadata/search.py` integration test** — the full `generate_full_description()` pipeline (extractor → proxy → embedder → description) on a known file, verifying caching on the second call.
- **A GPU-isolation regression test** — assert that no search path invokes the GPU worker. This is easy to check by stubbing `OmniEmbedder._execute` to raise, and easy to break accidentally.
- **`src/media_types` coverage** — the registry rejects duplicate extensions across types and derives each module's `media_formats`; both are startup-critical and untested.

---

## Clean-Install Test (Fresh Git Clone)

To verify that a brand-new clone of the repository builds and boots cleanly—with no untracked files, no gitignored private modules, and a completely empty `project_config`—run:

```bash
./tests/run_tests.sh clean
```

What this does automatically (no permanent duplicate repo folder required):
1. Exports a clean archive of `git HEAD` into a temporary directory (pass `--working-tree` to test uncommitted edits before committing).
2. Builds the real production `Dockerfile` strictly from that clean export.
3. Starts a throwaway container on `http://127.0.0.1:5099` with an empty `/mnt/project_config`, checked-in demo media mounted read-only, and host `./models` mounted read-only (pass `--fresh-models` to start with an empty `/app/models` and test HuggingFace downloads from scratch).
4. Waits for `"All extensions initialized."`, verifies HTTP 200 on `/`, `/images`, `/music`, `/text`, `/videos`, `/train`, and `/wiki/change_history.md`, confirms `project.db` and default `config.yaml` were created cleanly, and fails if any Python traceback or module init error appears in the log.
5. Tears down the container and removes the temporary directory automatically on exit.

### Interactive Browser Verification on a Clean Instance

Pass `--keep` to leave the clean container running after the automated checks pass so you can open `http://127.0.0.1:5099` in your browser and click through searches, uploads, and training by hand:

```bash
./tests/run_tests.sh clean --keep
# or with empty models folder to test first-run model download UI:
./tests/run_tests.sh clean --fresh-models --keep
```

Press Enter in the terminal when finished to stop and remove the container and temp directory.

### Persistent Manual Test Instance (`instances/for-test.yaml`)

If you also want a longer-lived manual test instance on port `5005` against your larger demo media dataset (so cached embeddings and descriptions persist across restarts), run it directly from this repo without copying source code to a second directory:

```bash
docker compose -f docker-compose.yaml -f instances/for-test.yaml up -d --build
```

Because `Dockerfile` bakes the application code into the image, rebuilding from the main repo automatically updates the test instance without any `rsync` routine.