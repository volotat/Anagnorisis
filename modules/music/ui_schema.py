"""Declarative UI schema for the 'music' module."""

UI_SCHEMA = {
    'name': 'music',
    'title': 'Music',
    'kind': 'music',
    'icon': 'music',
    'category': 'core',
    'clients': ['web', 'tv', 'mobile'],
    'page_type': 'media_browser',
    'events': {
        'get_folders': 'emit_music_page_get_folders',
        'get_files': 'emit_music_page_get_files',
        'rate': 'emit_set_file_rating',
        'meta_prefix': 'emit_music_page',
        'get_song_details': 'emit_music_page_get_song_details',
        'show_song_details': 'emit_music_page_show_song_details',
        'song_start_playing': 'emit_music_page_song_start_playing',
        'set_song_play_rate': 'emit_music_page_set_song_play_rate',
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
        'keywords': ['recommendation', 'rating', 'random', 'file_size', 'length', 'similarity'],
        'default_sort': 'recommendation',
        'placeholder': None,
        'filters': [],
    },
    'collection': {
        'page_size': 24,
        'layout': 'grid',
        'allow_layout_toggle': True,
        'min_tile_width': '20rem',
        'preview': {
            'kind': 'audio',
            'aspect_ratio': '1:1',
        },
        'card_fields': [
            {'field': 'search_score', 'label': 'Search Score'},
            {'field': 'path', 'label': 'Path'},
            {'field': 'file_size', 'label': 'Size'},
            {'field': 'user_rating', 'label': 'User rating', 'interactive': False, 'format': 'number'},
            {'field': 'model_rating', 'label': 'Model rating', 'format': 'number'},
            {'field': 'length', 'label': 'Length'},
            {'field': 'last_played', 'label': 'Last played'},
        ],
        'card_actions': [],
        'selection': {
            'enabled': False,
            'requires': 'write',
            'batch_actions': [],
        },
        'context_menu': [
            {'id': 'open_new_tab', 'label': 'Open in new tab', 'icon': 'up-right-from-square'},
            {'id': 'find_similar', 'label': 'Find similar music', 'icon': 'magnifying-glass'},
            {'type': 'divider'},
            {'id': 'edit_meta', 'label': 'Edit .meta file', 'readonly_label': 'View .meta file', 'icon': 'file-pen'},
            {'id': 'show_description', 'label': 'Show full search description', 'icon': 'info-circle'},
        ],
        'supports_similarity': True,
    },
    'viewer': {
        'kind': 'audio_deck',
        'allow_rating': True,
    },
}


def get_ui_schema() -> dict:
    return UI_SCHEMA
