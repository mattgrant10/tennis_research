import io
import pandas as pd
from contextlib import redirect_stdout

from scoping_analysis.core.utils import render_head_tail

def test_render_head_tail_groups_columns():
    df = pd.DataFrame({chr(65+i): range(4) for i in range(8)})
    buf = io.StringIO()
    with redirect_stdout(buf):
        groups = render_head_tail(df, "test", n=2, cols_per_group=3)
    assert len(groups) == 3
    assert groups[0][0] == ['A', 'B', 'C']
