"""Unit tests for the recommendation scoring engine (CPU-only, no Flask/DB).

Covers the pure scoring logic previously run only via
``python3 -m anagnorisis_core.search.recommendation_engine``.
"""
import datetime
import numpy as np

from anagnorisis_core.search.ranking import weighted_shuffle
from anagnorisis_core.search.recommendation_engine import sort_files_by_recommendation


def _make_music_data():
    return [
        {
            'user_rating': 8.0,
            'model_rating': None,
            'full_play_count': 10,
            'skip_count': 2,
            'last_played': datetime.datetime.fromtimestamp(100),
        },
        {
            'user_rating': None,
            'model_rating': 6.0,
            'full_play_count': 5,
            'skip_count': 1,
            'last_played': datetime.datetime.fromtimestamp(50),
        },
        {
            'user_rating': 9.0,
            'model_rating': None,
            'full_play_count': 12,
            'skip_count': 0,
            'last_played': datetime.datetime.fromtimestamp(120),
        },
        {
            'user_rating': None,
            'model_rating': None,
            'full_play_count': 3,
            'skip_count': 3,
            'last_played': None,
        },
    ]


def test_weighted_shuffle_all_zeros_returns_valid_permutation():
    scores = np.array([0, 0, 0, 0])
    order = weighted_shuffle(scores)
    assert sorted(order) == list(range(4))


def test_scores_shape_finite_and_non_negative():
    files_list = ['a.mp3', 'b.mp3', 'c.mp3', 'd.mp3']
    scores = sort_files_by_recommendation(files_list, _make_music_data())
    assert len(scores) == len(files_list)
    assert np.isfinite(scores).all()
    assert (scores >= 0).all()


def test_higher_rating_produces_higher_score():
    files_list = ['low.mp3', 'high.mp3']
    music_data = [
        {
            'user_rating': 4.0,
            'model_rating': None,
            'full_play_count': 5,
            'skip_count': 0,
            'last_played': datetime.datetime.fromtimestamp(50),
        },
        {
            'user_rating': 9.0,
            'model_rating': None,
            'full_play_count': 5,
            'skip_count': 0,
            'last_played': datetime.datetime.fromtimestamp(50),
        },
    ]
    scores = sort_files_by_recommendation(files_list, music_data)
    assert scores[1] > scores[0]


def test_all_none_ratings_do_not_crash():
    files_list = ['x.mp3', 'y.mp3']
    music_data = [
        {'user_rating': None, 'model_rating': None, 'full_play_count': 0, 'skip_count': 0, 'last_played': None},
        {'user_rating': None, 'model_rating': None, 'full_play_count': 0, 'skip_count': 0, 'last_played': None},
    ]
    scores = sort_files_by_recommendation(files_list, music_data)
    assert len(scores) == 2
    assert np.isfinite(scores).all()


def test_single_file_does_not_crash():
    files_list = ['solo.mp3']
    music_data = [
        {
            'user_rating': 7.0,
            'model_rating': None,
            'full_play_count': 3,
            'skip_count': 1,
            'last_played': datetime.datetime.fromtimestamp(200),
        },
    ]
    scores = sort_files_by_recommendation(files_list, music_data)
    assert len(scores) == 1
    assert np.isfinite(scores[0])
