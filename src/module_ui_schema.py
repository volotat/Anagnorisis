"""src/module_ui_schema.py — Authoritative module ordering and declarative UI schema registry.

Modules in Anagnorisis do NOT ship client-specific HTML, CSS, or JavaScript.
Instead, each module exposes a pure, platform-agnostic structural UI schema
(via ``modules/<name>/ui_schema.py`` or ``get_ui_schema()`` / ``UI_SCHEMA`` in
``modules/<name>/serve.py``). Every front-end (desktop ``clients/webapp``,
10-foot ``clients/tv-web``, Samsung Tizen ``clients/tizen``, and future iOS /
Android apps) builds its UI automatically from these structural descriptors.

Authoritative module order across all clients:
  1. ``files``
  2. ``images``, ``music``, ``text``, ``videos``
  3. External modules (sorted alphabetically, case-insensitive)
  4. Built-in management tools such as ``train`` (web-only; omitted on TV/mobile)
"""
from __future__ import annotations

import copy
import importlib
import os
import sys
from typing import Any


# Canonical order of built-in content modules across every front-end.
CORE_CONTENT_MODULE_ORDER: tuple[str, ...] = (
    'files',
    'images',
    'music',
    'text',
    'videos',
)

# Built-in tool / management modules (desktop web only; excluded from TV/mobile).
CORE_TOOL_MODULE_ORDER: tuple[str, ...] = (
    'train',
)

CORE_ALL_MODULES: frozenset[str] = frozenset(CORE_CONTENT_MODULE_ORDER + CORE_TOOL_MODULE_ORDER)

SCHEMA_VERSION = 1


def module_title(name: str) -> str:
    """Format a module folder name as a display title (e.g. ``web_search`` -> ``WebSearch``)."""
    if not name:
        return ''
    if '_' not in name:
        return name[0].upper() + name[1:]
    return ''.join(word.capitalize() for word in name.split('_'))


def order_module_names(names, *, include_tools: bool = True) -> list[str]:
    """Return *names* sorted in Anagnorisis's canonical order:

    ``files`` -> ``images`` -> ``music`` -> ``text`` -> ``videos`` ->
    external modules (case-insensitive alphabetical) -> tool modules (``train``).
    """
    unique = set(names or ())
    ordered: list[str] = []

    for core in CORE_CONTENT_MODULE_ORDER:
        if core in unique:
            ordered.append(core)

    externals = sorted(
        (m for m in unique if m not in CORE_ALL_MODULES),
        key=str.casefold,
    )
    ordered.extend(externals)

    if include_tools:
        for tool in CORE_TOOL_MODULE_ORDER:
            if tool in unique:
                ordered.append(tool)

    return ordered


def split_nav_modules(names) -> tuple[list[str], list[str], list[str]]:
    """Split *names* into ``(core_content, external_modules, tool_modules)`` in canonical order."""
    unique = set(names or ())
    core = [m for m in CORE_CONTENT_MODULE_ORDER if m in unique]
    external = sorted((m for m in unique if m not in CORE_ALL_MODULES), key=str.casefold)
    tools = [m for m in CORE_TOOL_MODULE_ORDER if m in unique]
    return core, external, tools


def module_has_legacy_template(root_folder: str | None, module_name: str) -> bool:
    """Return True if *module_name* still provides a legacy ``modules/<name>/page.html``."""
    if not root_folder or not module_name:
        return False
    return os.path.isfile(os.path.join(root_folder, 'modules', module_name, 'page.html'))


def _default_category(module_name: str) -> str:
    if module_name in CORE_CONTENT_MODULE_ORDER:
        return 'core'
    if module_name in CORE_TOOL_MODULE_ORDER:
        return 'tool'
    return 'external'


def build_generic_schema(module_name: str) -> dict[str, Any]:
    """Fallback declarative UI schema for any third-party module that does not
    declare its own ``UI_SCHEMA`` / ``get_ui_schema()``.
    """
    category = _default_category(module_name)
    prefix = f'emit_{module_name}_page'
    return {
        'schema_version': SCHEMA_VERSION,
        'name': module_name,
        'title': module_title(module_name),
        'kind': 'generic',
        'icon': 'cube',
        'category': category,
        'clients': ['web', 'tv', 'mobile'] if category != 'tool' else ['web'],
        'page_type': 'media_browser',
        'events': {
            'get_folders': f'{prefix}_get_folders',
            'get_files': f'{prefix}_get_files',
            'rate': 'emit_set_file_rating',
            'meta_prefix': prefix,
            'status': 'emit_show_search_status',
        },
        'sidebar': {
            'label': None,
            'folder_tree': {
                'enabled': True,
                'allow_mutations': False,
                'toggle_root_on_active': False,
                'context_actions': [],
            },
            'actions': [],
            'status_event': None,
        },
        'search': {
            'enabled': True,
            'modes': ['file-name', 'semantic-metadata'],
            'disable_content_on_remote': True,
            'show_order': True,
            'show_temperature': True,
            'temperatures': [0, 0.2, 1, 2],
            'keywords': ['rating', 'random'],
            'default_sort': 'rating',
            'placeholder': None,
            'filters': [],
        },
        'collection': {
            'page_size': 24,
            'layout': 'grid',
            'allow_layout_toggle': True,
            'min_tile_width': '18rem',
            'preview': {'kind': 'auto', 'aspect_ratio': '1:1'},
            'card_fields': [
                {'field': 'search_score', 'label': 'Search Score'},
                {'field': 'title', 'label': None},
                {'field': 'user_rating', 'label': 'User rating', 'interactive': False},
                {'field': 'model_rating', 'label': 'Model rating'},
                {'field': 'file_size', 'label': 'Size'},
            ],
            'card_actions': [],
            'selection': {'enabled': False, 'requires': 'write', 'batch_actions': []},
            'context_menu': [
                {'id': 'open_new_tab', 'label': 'Open in new tab', 'icon': 'up-right-from-square'},
                {'id': 'edit_meta', 'label': 'Edit .meta file', 'icon': 'file-pen'},
                {'id': 'show_description', 'label': 'Show full search description', 'icon': 'info-circle'},
            ],
            'supports_similarity': False,
        },
        'viewer': {'kind': 'external_open'},
    }


def normalize_ui_schema(module_name: str, raw: dict[str, Any] | None) -> dict[str, Any]:
    """Deep-merge *raw* over the default schema structure and attach convenience
    top-level capability keys consumed by REST API v1 clients (TV / mobile).
    """
    base = build_generic_schema(module_name)
    if isinstance(raw, dict):
        for key, val in raw.items():
            if isinstance(val, dict) and isinstance(base.get(key), dict):
                merged = copy.deepcopy(base[key])
                merged.update(copy.deepcopy(val))
                base[key] = merged
            else:
                base[key] = copy.deepcopy(val)

    base['schema_version'] = SCHEMA_VERSION
    base['name'] = module_name
    base.setdefault('title', module_title(module_name))
    base.setdefault('category', _default_category(module_name))
    base.setdefault('clients', ['web', 'tv', 'mobile'] if base['category'] != 'tool' else ['web'])

    # Mirror frequently accessed search/filter properties at top level so both
    # schema-driven clients and existing API v1 clients read one consistent shape.
    search = base.get('search') or {}
    collection = base.get('collection') or {}
    base['search_modes'] = list(search.get('modes') or [])
    base['keywords'] = list(search.get('keywords') or [])
    base['default_sort'] = search.get('default_sort', '')
    base['supports_similarity'] = bool(collection.get('supports_similarity', False))

    # Extract media_type filter values if declared (e.g. 'files' module)
    media_types = None
    for flt in (search.get('filters') or ()):
        if isinstance(flt, dict) and flt.get('id') == 'media_type':
            media_types = [opt['value'] for opt in (flt.get('options') or ()) if 'value' in opt]
            break
    if media_types:
        base['media_types'] = media_types

    return base


def _load_schema_from_module_obj(mod) -> dict[str, Any] | None:
    if mod is None:
        return None
    fn = getattr(mod, 'get_ui_schema', None)
    if callable(fn):
        res = fn()
        if isinstance(res, dict):
            return res
    raw = getattr(mod, 'UI_SCHEMA', None)
    if isinstance(raw, dict):
        return raw
    return None


def discover_module_ui_schema(root_folder: str | None, module_name: str) -> dict[str, Any] | None:
    """Load a module's lightweight ``ui_schema.py`` (zero heavy ML imports) if present."""
    if not module_name:
        return None

    # 1. Check dedicated lightweight modules/<name>/ui_schema.py first.
    if root_folder:
        ui_schema_path = os.path.join(root_folder, 'modules', module_name, 'ui_schema.py')
        if os.path.isfile(ui_schema_path):
            try:
                mod = importlib.import_module(f'modules.{module_name}.ui_schema')
                found = _load_schema_from_module_obj(mod)
                if found is not None:
                    return found
            except Exception as exc:
                print(f"[UISchema] Failed loading modules.{module_name}.ui_schema: {exc}")

    # 2. If serve.py is already imported in sys.modules, check it without triggering heavy imports.
    serve_mod = sys.modules.get(f'modules.{module_name}.serve')
    if serve_mod is not None:
        found = _load_schema_from_module_obj(serve_mod)
        if found is not None:
            return found

    return None


def get_module_ui_schema(app, module_name: str, *, require_explicit: bool = False) -> dict[str, Any] | None:
    """Return the normalized declarative UI schema for *module_name*.

    Lookup order:
      1. ``app.module_ui_schemas[module_name]`` (registered on module boot)
      2. ``app.registered_modules[module_name].get_ui_schema()``
      3. ``modules/<module_name>/ui_schema.py`` (lightweight pure-Python descriptor)
      4. Already-loaded ``modules.<module_name>.serve`` (``get_ui_schema`` / ``UI_SCHEMA``)
      5. Generic fallback schema (unless *require_explicit* is True, in which case
         ``None`` is returned so legacy third-party ``page.html`` templates can run).
    """
    cache = getattr(app, 'module_ui_schemas', None)
    if isinstance(cache, dict) and module_name in cache:
        return normalize_ui_schema(module_name, cache[module_name])

    registered = getattr(app, 'registered_modules', None) or {}
    instance = registered.get(module_name)
    raw = _load_schema_from_module_obj(instance)

    if raw is None:
        root_folder = getattr(app, 'root_folder', None)
        raw = discover_module_ui_schema(root_folder, module_name)

    if raw is None:
        if require_explicit:
            return None
        return normalize_ui_schema(module_name, None)

    return normalize_ui_schema(module_name, raw)
