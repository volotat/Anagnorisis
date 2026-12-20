# =============================================================================
# Quick wrapper script (recommended for day-to-day human use):
# =============================================================================
./tests/run_tests.sh fast                     # CPU engine + app + security tests (default)
./tests/run_tests.sh smoke                    # Real-app GET route smoke tests
./tests/run_tests.sh gpu                      # Tier 2 GPU ML model tests (embedder, descriptor, evaluator)
./tests/run_tests.sh clean                    # Fresh git-clone Docker build + empty project_config boot check
./tests/run_tests.sh clean --working-tree     # Same clean-install check, including uncommitted tracked edits
./tests/run_tests.sh clean --keep             # Keep the clean instance running to inspect it in your browser
./tests/run_tests.sh all                      # Run fast + smoke + gpu in sequence

# =============================================================================
# Underlying Docker Compose commands (if you prefer running them directly):
# =============================================================================
# Build the base app image first (only needed once or when dependencies change),
# then layer the thin test image (~2 seconds) on top of it:
docker compose build
docker compose -f tests/docker-compose.test.yml build

# Open an interactive shell inside the test container for manual debugging:
docker compose -f tests/docker-compose.test.yml run --rm anagnorisis-test

# ─────────────────────────────────────────────────────────────────────────────
# The suite is split in two, and which half fails tells you where the problem is:
#
#   anagnorisis_core/tests   the engine. Must pass with no Flask, no database and
#                            no browser — the same boundary the annotator relies on.
#   tests                    the Flask application, plus the few tests that sit on
#                            the seam between it and the engine.
#
# All fast tests (pytest.ini points at both and skips @pytest.mark.gpu by default):
docker compose -f tests/docker-compose.test.yml run --rm anagnorisis-test pytest -q
#
# One side at a time:
docker compose -f tests/docker-compose.test.yml run --rm anagnorisis-test pytest anagnorisis_core/tests -q
docker compose -f tests/docker-compose.test.yml run --rm anagnorisis-test pytest tests -q

# Individual modules, engine side:
docker compose -f tests/docker-compose.test.yml run --rm anagnorisis-test pytest anagnorisis_core/tests/test_caching.py -v
docker compose -f tests/docker-compose.test.yml run --rm anagnorisis-test pytest anagnorisis_core/tests/test_metadata_proxy.py -v
docker compose -f tests/docker-compose.test.yml run --rm anagnorisis-test pytest anagnorisis_core/tests/test_core_boundary.py -v
docker compose -f tests/docker-compose.test.yml run --rm anagnorisis-test pytest anagnorisis_core/tests/test_model_hash.py -v
docker compose -f tests/docker-compose.test.yml run --rm anagnorisis-test pytest anagnorisis_core/tests/test_file_paths.py -v
docker compose -f tests/docker-compose.test.yml run --rm anagnorisis-test pytest anagnorisis_core/tests/test_common_filters.py -v
docker compose -f tests/docker-compose.test.yml run --rm anagnorisis-test pytest anagnorisis_core/tests/test_recommendation_engine.py -v

# Individual modules, application side:
docker compose -f tests/docker-compose.test.yml run --rm anagnorisis-test pytest tests/test_config_loader.py -v
docker compose -f tests/docker-compose.test.yml run --rm anagnorisis-test pytest tests/test_task_manager.py -v
docker compose -f tests/docker-compose.test.yml run --rm anagnorisis-test pytest tests/test_db_models.py -v

# Route smoke tests are opt-in: building the real app leaves background threads
# running, so run them in their own container process:
docker compose -f tests/docker-compose.test.yml run --rm -e ANAGNORISIS_ROUTE_TESTS=1 anagnorisis-test pytest tests/test_routes_smoke.py -v

# Tier 3 — Security tests (no GPU required):
docker compose -f tests/docker-compose.test.yml run --rm anagnorisis-test pytest tests/test_security_path_traversal.py -v

# ─────────────────────────────────────────────────────────────────────────────
# Tier 2 — ML model tests (requires GPU; reuses weights in ./models)
# Run all GPU model tests through pytest:
docker compose -f tests/docker-compose.test.yml run --rm anagnorisis-test pytest -m gpu -v

# Or target a single model class:
docker compose -f tests/docker-compose.test.yml run --rm anagnorisis-test pytest -m gpu -k TestOmniEmbedderGPU -v
docker compose -f tests/docker-compose.test.yml run --rm anagnorisis-test pytest -m gpu -k TestOmniDescriptorGPU -v
docker compose -f tests/docker-compose.test.yml run --rm anagnorisis-test pytest -m gpu -k TestUniversalEvaluatorGPU -v
