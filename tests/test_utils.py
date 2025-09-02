import io
import pandas as pd
from contextlib import redirect_stdout

from scoping_analysis.core.utils import render_head_tail, render_tabulate

def test_render_head_tail_groups_columns():
    df = pd.DataFrame({chr(65+i): range(4) for i in range(8)})
    buf = io.StringIO()
    with redirect_stdout(buf):
        groups = render_head_tail(df, "test", n=2, cols_per_group=3)
    assert len(groups) == 3
    assert groups[0][0] == ['A', 'B', 'C']


def test_render_tabulate_formats_decimals_and_nan():
    df = pd.DataFrame({'A': [1, 2.3456, float('nan')]})
    buf = io.StringIO()
    with redirect_stdout(buf):
        render_tabulate(df, decimals=2)
    out = buf.getvalue()
    assert '1.00' in out
    assert '2.35' in out
    assert 'NaN' in out
