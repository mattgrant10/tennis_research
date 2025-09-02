from datetime import datetime
from scoping_analysis.config import Settings


def test_finalize_creates_timestamped_folder(tmp_path):
    today = datetime.now().strftime('%Y-%m-%d')
    cfg = Settings(output_dir=tmp_path).finalize()
    # run_dir should include the date and time; verify it starts with today's date
    assert cfg.run_dir.name.startswith(today)
    assert cfg.output_dir == cfg.run_dir / 'files'
    assert cfg.output_dir.exists()
