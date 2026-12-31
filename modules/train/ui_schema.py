"""Declarative UI schema for the 'train' (Universal Evaluator) module."""

UI_SCHEMA = {
    'name': 'train',
    'title': 'Train',
    'kind': 'train',
    'icon': 'graduation-cap',
    'category': 'tool',
    'clients': ['web'],
    'page_type': 'training_dashboard',
    'events': {
        'get_status': 'emit_train_page_get_training_status',
        'status_update': 'emit_train_page_status',
        'train_data': 'emit_train_page_display_train_data',
        'start_training': 'emit_train_page_start_universal_evaluator_training',
    },
    'dashboard': {
        'primary_action': {
            'label': 'Train universal evaluator',
            'modal_title': 'Universal Evaluator Training',
            'confirm_label': 'Start Training',
            'limit_modes': [
                {
                    'id': 'steps',
                    'label': 'Number of training steps',
                    'default': True,
                    'fields': [
                        {
                            'name': 'max_steps',
                            'label': 'Training steps',
                            'type': 'number',
                            'min': 1,
                            'max': 100000,
                            'step': 100,
                            'default': 5001,
                            'help': 'Number of training epochs to run (default: 5001).',
                        },
                    ],
                },
                {
                    'id': 'budget',
                    'label': 'Time budget (starts after data preparation)',
                    'default': False,
                    'fields': [
                        {
                            'name': 'budget_minutes',
                            'label': 'Minutes',
                            'type': 'number',
                            'min': 0,
                            'max': 1440,
                            'step': 1,
                            'default': 10,
                            'unit': 'min',
                        },
                        {
                            'name': 'budget_seconds',
                            'label': 'Seconds',
                            'type': 'number',
                            'min': 0,
                            'max': 59,
                            'step': 1,
                            'default': 0,
                            'unit': 'sec',
                        },
                    ],
                    'help': 'Wall-clock time allowed for the training loop (data gathering is excluded).',
                },
            ],
        },
        'chart': {
            'title': 'Train and Test Accuracy',
            'decimation_points': 400,
            'description': (
                "This graph shows (1 / (1 - MAPE) * 100%) metric of how well the model predicts "
                "your preferences. Baseline line shows metric of mean value of all training scores "
                "calculated relative to test scores (with some additional resampling to normalize "
                "training data scores distribution). If the 'Test accuracy' is not much greater "
                "than the baseline, it means there are not enough user-rated datapoints yet or "
                "user rating values are too similar to each other, as well as very few low-score "
                "examples in the database."
            ),
        },
    },
    'search': {'enabled': False, 'modes': [], 'keywords': [], 'filters': []},
    'collection': {'supports_similarity': False},
    'viewer': {'kind': 'none'},
}


def get_ui_schema() -> dict:
    return UI_SCHEMA
