"""Verify the documented rules interface and a full match without importing Torch."""

import subprocess
import sys
from pathlib import Path


def test_rules_import_is_lightweight():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "import riichiforge as mj\n"
            "assert 'torch' not in sys.modules\n"
            "assert mj.OBSERVATION_SHAPE == (34, 64)\n"
            "assert mj.MatchEngine(seed=42).game.phase == mj.Phase.DISCARD\n"
            "assert mj.RiichiEngine(three_player=True).player_count == 3\n",
        ],
        check=True,
    )


def test_readme_example():
    example = Path(__file__).resolve().parents[2] / "examples" / "first_match.py"
    result = subprocess.check_output([sys.executable, str(example), "--seed", "42"], text=True)
    assert result.strip() == "hands=13 points=[24000, 24000, 24000, 28000] ranks=[2, 3, 4, 1]"
