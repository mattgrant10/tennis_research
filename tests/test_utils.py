import io
import pandas as pd
from contextlib import redirect_stdout

from scoping_analysis.core.utils import (
    render_head_tail,
    render_tabulate,
    consolidate_outputs_to_pdf,
    df_to_decimal_str,
)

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


def test_df_to_decimal_str_two_decimals():
    df = pd.DataFrame({'A': [1.234, 2.5]})
    formatted = df_to_decimal_str(df)
    assert list(formatted['A']) == ['1.23', '2.50']


def test_consolidate_outputs_to_pdf(tmp_path):
    # create text file
    text_file = tmp_path / 'a.txt'
    text_file.write_text('hello world')
    # create simple image
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    img_path = tmp_path / 'b.png'
    fig.savefig(img_path)
    plt.close(fig)
    pdf_path = tmp_path / 'out.pdf'
    consolidate_outputs_to_pdf(tmp_path, pdf_path)
    assert pdf_path.exists() and pdf_path.stat().st_size > 0
