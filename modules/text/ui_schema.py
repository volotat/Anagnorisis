"""Declarative UI schema for the 'text' module."""

UI_SCHEMA = {
    'name': 'text',
    'title': 'Text',
    'kind': 'text',
    'icon': 'file-lines',
    'category': 'core',
    'clients': ['web', 'tv', 'mobile'],
    'page_type': 'media_browser',
    'events': {
        'get_folders': 'emit_text_page_get_folders',
        'get_files': 'emit_text_page_get_files',
        'get_content': 'emit_text_page_get_file_content',
        'show_content': 'emit_text_page_show_file_content',
        'save_content': 'emit_text_page_save_file_content',
        'rate': 'emit_set_file_rating',
        'meta_prefix': 'emit_text_page',
        'status': 'emit_show_search_status',
    },
    'sidebar': {
        'label': None,
        'folder_tree': {
            'enabled': True,
            'allow_mutations': True,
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
        'keywords': ['rating', 'file_size'],
        'default_sort': '',
        'placeholder': None,
        'filters': [],
    },
    'collection': {
        'page_size': 24,
        'layout': 'grid',
        'allow_layout_toggle': True,
        'min_tile_width': '20rem',
        'preview': {
            'kind': 'text',
            'aspect_ratio': '1:1',
        },
        'card_fields': [
            {'field': 'search_score', 'label': 'Search Score'},
            {'field': 'path', 'label': 'Path'},
            {'field': 'user_rating', 'label': 'User rating', 'interactive': False, 'format': 'number_10'},
            {'field': 'model_rating', 'label': 'Model rating', 'format': 'number_10'},
            {'field': 'file_size', 'label': 'File size'},
        ],
        'card_actions': [],
        'selection': {
            'enabled': False,
            'requires': 'write',
            'batch_actions': [],
        },
        'context_menu': [
            {'id': 'open_new_tab', 'label': 'Open in new tab', 'icon': 'up-right-from-square'},
        ],
        'supports_similarity': False,
    },
    'viewer': {
        'kind': 'text_editor',
        'tabs': ['raw', 'markdown', 'html'],
        'allow_rating': True,
        'allow_save_for_write': True,
    },
}


def get_ui_schema() -> dict:
    return UI_SCHEMA
