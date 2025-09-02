from datetime import datetime
from scoping_analysis.config import Settings


def test_finalize_creates_dated_folder(tmp_path):
    today = datetime.now().strftime('%Y-%m-%d')
    cfg = Settings(output_dir=tmp_path).finalize()
    assert cfg.run_dir.name == today
    assert cfg.output_dir == cfg.run_dir / 'files'
    assert cfg.output_dir.exists()
