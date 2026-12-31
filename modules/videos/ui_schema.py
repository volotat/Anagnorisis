"""Declarative UI schema for the 'videos' module."""

UI_SCHEMA = {
    'name': 'videos',
    'title': 'Videos',
    'kind': 'videos',
    'icon': 'film',
    'category': 'core',
    'clients': ['web', 'tv', 'mobile'],
    'page_type': 'media_browser',
    'events': {
        'get_folders': 'emit_videos_page_get_folders',
        'get_files': 'emit_videos_page_get_files',
        'start_streaming': 'emit_videos_page_start_streaming',
        'stop_streaming': 'emit_videos_page_stop_streaming',
        'video_start_playing': 'emit_videos_page_video_start_playing',
        'rate': 'emit_set_file_rating',
        'meta_prefix': 'emit_videos_page',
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
        'keywords': ['recommendation', 'random', 'rating'],
        'default_sort': 'recommendation',
        'placeholder': None,
        'filters': [],
    },
    'collection': {
        'page_size': 20,
        'layout': 'grid',
        'allow_layout_toggle': True,
        'min_tile_width': '22rem',
        'preview': {
            'kind': 'video',
            'aspect_ratio': '16:9',
        },
        'card_fields': [
            {'field': 'search_score', 'label': 'Search Score'},
            {'field': 'path', 'label': 'Path'},
            {'field': 'hash', 'label': 'Hash'},
            {'field': 'user_rating', 'label': 'User rating', 'interactive': False, 'format': 'number_1'},
            {'field': 'model_rating', 'label': 'Model rating', 'format': 'number_1'},
            {'field': 'file_size', 'label': 'Size'},
            {'field': 'length', 'label': 'Length'},
            {'field': 'last_played', 'label': 'Last Played'},
        ],
        'card_actions': [],
        'selection': {
            'enabled': False,
            'requires': 'write',
            'batch_actions': [],
        },
        'context_menu': [
            {'id': 'open_new_tab', 'label': 'Open in new tab', 'icon': 'up-right-from-square'},
            {'type': 'divider'},
            {'id': 'edit_meta', 'label': 'Edit .meta file', 'readonly_label': 'View .meta file', 'icon': 'file-pen'},
            {'id': 'show_description', 'label': 'Show full search description', 'icon': 'info-circle'},
        ],
        'supports_similarity': True,
    },
    'viewer': {
        'kind': 'video_hls',
        'allow_rating': True,
        'prev_next': True,
    },
}


def get_ui_schema() -> dict:
    return UI_SCHEMA
