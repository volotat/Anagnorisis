"""Declarative UI schema template for new Anagnorisis modules.

Modules do NOT ship HTML, CSS, or JavaScript. Instead, declare structural UI
elements here (or via `get_ui_schema()` in `serve.py`) and every front-end
(desktop webapp, TV web, Samsung Tizen, future mobile apps) builds its UI
automatically from this descriptor.
"""

UI_SCHEMA = {
    'name': 'my_module',
    'title': 'My Module',
    'kind': 'generic',
    'icon': 'cube',
    'category': 'external',
    'clients': ['web', 'tv', 'mobile'],
    'page_type': 'media_browser',
    'events': {
        'get_folders': 'emit_my_module_page_get_folders',
        'get_files': 'emit_my_module_page_get_files',
        'rate': 'emit_set_file_rating',
        'meta_prefix': 'emit_my_module_page',
        'status': 'emit_show_search_status',
    },
    'sidebar': {
        'label': 'My Module',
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
        'modes': ['file-name', 'semantic-content', 'semantic-metadata'],
        'disable_content_on_remote': True,
        'show_order': True,
        'show_temperature': True,
        'temperatures': [0, 0.2, 1, 2],
        'keywords': ['recommendation', 'rating', 'random'],
        'default_sort': 'recommendation',
        'placeholder': None,
        'filters': [],
    },
    'collection': {
        'page_size': 24,
        'layout': 'grid',
        'allow_layout_toggle': True,
        'min_tile_width': '18rem',
        'preview': {
            'kind': 'auto',
            'aspect_ratio': '1:1',
        },
        'card_fields': [
            {'field': 'search_score', 'label': 'Search Score'},
            {'field': 'title', 'clamp': 2},
            {'field': 'user_rating', 'label': 'User rating', 'interactive': False, 'format': 'number_10'},
            {'field': 'model_rating', 'label': 'Model rating', 'format': 'number_10'},
            {'field': 'file_size', 'label': 'Size'},
        ],
        'card_actions': [],
        'selection': {
            'enabled': False,
            'requires': 'write',
            'batch_actions': [],
        },
        'context_menu': [
            {'id': 'open_new_tab', 'label': 'Open in new tab', 'icon': 'up-right-from-square'},
            {'id': 'edit_meta', 'label': 'Edit .meta file', 'readonly_label': 'View .meta file', 'icon': 'file-pen'},
            {'id': 'show_description', 'label': 'Show full search description', 'icon': 'info-circle'},
        ],
        'supports_similarity': False,
    },
    'viewer': {
        'kind': 'external_open',
    },
}


def get_ui_schema() -> dict:
    return UI_SCHEMA
