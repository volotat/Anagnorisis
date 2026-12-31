"""Declarative UI schema for the 'images' module."""

UI_SCHEMA = {
    'name': 'images',
    'title': 'Images',
    'kind': 'images',
    'icon': 'image',
    'category': 'core',
    'clients': ['web', 'tv', 'mobile'],
    'page_type': 'media_browser',
    'events': {
        'get_folders': 'emit_images_page_get_folders',
        'get_files': 'emit_images_page_get_files',
        'rate': 'emit_set_file_rating',
        'meta_prefix': 'emit_images_page',
        'move_files': 'emit_images_page_move_files',
        'move_complete': 'emit_images_page_move_complete',
        'delete_files': 'emit_images_page_send_files_to_trash',
        'show_error': 'emit_images_page_show_error',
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
        'modes': ['file-name', 'semantic-content', 'semantic-metadata'],
        'disable_content_on_remote': True,
        'show_order': True,
        'show_temperature': True,
        'temperatures': [0, 0.2, 1, 2],
        'keywords': ['rating', 'random', 'file_size', 'resolution', 'proportion', 'similarity'],
        'default_sort': '',
        'placeholder': None,
        'filters': [],
    },
    'collection': {
        'page_size': 24,
        'layout': 'grid',
        'allow_layout_toggle': True,
        'min_tile_width': '18rem',
        'preview': {
            'kind': 'image',
            'aspect_ratio': '1:1',
            'lightbox': True,
        },
        'card_fields': [
            {'field': 'search_score', 'label': 'Search Score'},
            {'field': 'path', 'label': 'Path'},
            {'field': 'hash', 'label': 'Hash'},
            {'field': 'user_rating', 'label': 'User rating', 'interactive': False, 'format': 'stars'},
            {'field': 'model_rating', 'label': 'Model rating', 'format': 'number_10'},
            {'field': 'file_size', 'label': 'File size'},
            {'field': 'resolution', 'label': 'Resolution'},
        ],
        'card_actions': [],
        'selection': {
            'enabled': True,
            'requires': 'write',
            'batch_actions': [
                {'id': 'move', 'label': 'Move', 'style': 'info', 'requires': 'write'},
                {'id': 'delete', 'label': 'Delete', 'style': 'danger', 'requires': 'write'},
            ],
        },
        'context_menu': [
            {'id': 'open_new_tab', 'label': 'Open in new tab', 'icon': 'up-right-from-square'},
            {'id': 'find_similar', 'label': 'Find similar images', 'icon': 'magnifying-glass'},
            {'type': 'divider'},
            {'id': 'edit_meta', 'label': 'Edit .meta file', 'readonly_label': 'View .meta file', 'icon': 'file-pen'},
            {'id': 'show_description', 'label': 'Show full search description', 'icon': 'info-circle'},
            {'type': 'divider', 'requires': 'write'},
            {'id': 'move_single', 'label': 'Move to...', 'icon': 'file-import', 'requires': 'write'},
        ],
        'supports_similarity': True,
    },
    'viewer': {
        'kind': 'image_lightbox',
        'allow_rating': True,
    },
}


def get_ui_schema() -> dict:
    return UI_SCHEMA
