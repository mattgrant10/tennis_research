import pandas as pd
from pathlib import Path

from scoping_analysis.core.data_handler import preprocess_point_level
from scoping_analysis.research_questions.rq4_rq6 import analyze_rq4_micro_momentum


def test_analyze_rq4_generates_match_id(tmp_path):
    df = pd.DataFrame({
        'year': [2021]*20,
        'tournament': ['ausopen']*20,
        'SetNo': [1]*20,
        'GameNo': [1]*20,
        'PointNumber': list(range(1,21)),
        'PointWinner': ([1,2]*10),
        'PointServer': ([1,2]*10),
        'P1GamesWon': [0]*20,
        'P2GamesWon': [0]*20,
    })
    pre = preprocess_point_level(df)
    pre = pre.drop(columns=['match_id'])
    res = analyze_rq4_micro_momentum(pre, alpha=0.05, out_dir=tmp_path, dpi=50)
    assert 'overall_decision' in res
