"""Declarative UI schema for the unified 'files' module.

Describes structural UI elements only (no HTML, CSS, or JavaScript). All
front-ends (desktop webapp, TV web, Samsung Tizen, future mobile apps) build
their interface automatically from this schema.
"""

UI_SCHEMA = {
    'name': 'files',
    'title': 'Files',
    'kind': 'files',
    'icon': 'folder-open',
    'category': 'core',
    'clients': ['web', 'tv', 'mobile'],
    'page_type': 'media_browser',
    'events': {
        'get_folders': 'emit_files_page_get_folders',
        'get_files': 'emit_files_page_get_files',
        'rate': 'emit_set_file_rating',
        'meta_prefix': 'emit_files_page',
        'move_files': 'emit_files_page_move_files',
        'move_complete': 'emit_files_page_move_complete',
        'delete_files': 'emit_files_page_send_files_to_trash',
        'show_error': 'emit_files_page_show_error',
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
        'actions': [
            {
                'id': 'manage_remote_servers',
                'label': 'Remote Servers',
                'icon': 'server',
                'style': 'light',
                'size': 'small',
                'requires': 'admin',
                'kind': 'remote_servers_panel',
                'events': {
                    'list': 'emit_files_page_list_servers',
                    'add': 'emit_files_page_add_server',
                    'update': 'emit_files_page_update_server',
                    'remove': 'emit_files_page_remove_server',
                    'test': 'emit_files_page_test_server',
                },
            },
        ],
        'status_event': None,
    },
    'search': {
        'enabled': True,
        'modes': ['file-name', 'semantic-content', 'semantic-metadata'],
        'disable_content_on_remote': False,
        'show_order': True,
        'show_temperature': True,
        'temperatures': [0, 0.2, 1, 2],
        'keywords': ['recommendation', 'rating', 'file_size', 'random'],
        'default_sort': 'recommendation',
        'placeholder': None,
        'filters': [
            {
                'id': 'media_type',
                'label': 'Type',
                'param': 'media_type',
                'payload_key': 'media_type_filter',
                'default': 'all',
                'options': [
                    {'value': 'all', 'label': 'All', 'icon': 'layer-group'},
                    {'value': 'images', 'label': 'Images', 'icon': 'image'},
                    {'value': 'audio', 'label': 'Audio', 'icon': 'music'},
                    {'value': 'videos', 'label': 'Videos', 'icon': 'film'},
                    {'value': 'text', 'label': 'Text', 'icon': 'file-lines'},
                    {'value': 'documents', 'label': 'Documents', 'icon': 'file-pdf'},
                    {'value': 'other', 'label': 'Other', 'icon': 'file'},
                ],
            },
        ],
    },
    'collection': {
        'page_size': 24,
        'layout': 'grid',
        'allow_layout_toggle': True,
        'min_tile_width': '16rem',
        'preview': {
            'kind': 'auto',
            'aspect_ratio': '1:1',
        },
        'card_fields': [
            {'field': 'header_type_and_score'},
            {'field': 'title', 'clamp': 2},
            {'field': 'folder_path'},
            # Setting ratings directly from the grid is intentionally disabled
            # on the Files page to avoid accidental ratings.
            {'field': 'user_rating', 'label': 'User rating', 'interactive': False, 'format': 'number_10'},
            {'field': 'model_rating', 'label': 'Model rating', 'format': 'number_10'},
            {'field': 'meta_summary', 'parts': ['file_size', 'resolution', 'length']},
        ],
        'card_actions': [
            {'id': 'download', 'label': 'Download file', 'icon': 'download'},
        ],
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
            {'id': 'download', 'label': 'Download', 'icon': 'download'},
            {'id': 'find_similar', 'label': 'Find similar', 'icon': 'magnifying-glass', 'media_types': ['images', 'audio', 'videos', 'text']},
            {'type': 'divider'},
            {'id': 'edit_meta', 'label': 'Edit .meta file', 'readonly_label': 'View .meta file', 'icon': 'file-pen'},
            {'id': 'show_description', 'label': 'Show full search description', 'icon': 'info-circle'},
            {'type': 'divider', 'requires': 'write'},
            {'id': 'move_single', 'label': 'Move file...', 'icon': 'folder-open', 'requires': 'write'},
        ],
        'supports_similarity': True,
    },
    'viewer': {
        'kind': 'external_open',
    },
}


def get_ui_schema() -> dict:
    return UI_SCHEMA
