import pandas as pd
from scoping_analysis.core.data_handler import preprocess_point_level

def test_preprocess_creates_match_id():
    df = pd.DataFrame({
        'SetNo': [1],
        'GameNo': [1],
        'PointNumber': [1],
        'PointWinner': [1],
        'PointServer': [1],
        'P1GamesWon': [0],
        'P2GamesWon': [0],
        'year': [2020],
        'tournament': ['usopen']
    })
    out = preprocess_point_level(df)
    assert out['match_id'].iloc[0] == '2020-usopen'
