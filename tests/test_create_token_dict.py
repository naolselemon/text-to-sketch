"""Tests for create_token_dict metadata K consistency.

Bug: when K exceeds the number of drawing deltas, build_codebook returns fewer
centers than requested K, but main saved metadata with the requested K, so
metadata K / token_layout.vocab_size no longer matched codebook.npy.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from prep_data.sketch_token import create_token_dict as ctd


class TokenDictMetadataKTest(unittest.TestCase):
    def _run(self, source_dir: Path, output_dir: Path, K: int):
        argv = [
            "create_token_dict",
            "--source-dir", str(source_dir),
            "--output-dir", str(output_dir),
            "--K", str(K),
        ]
        old = sys.argv
        sys.argv = argv
        try:
            ctd.main()
        finally:
            sys.argv = old
        metadata = json.loads((output_dir / "metadata.json").read_text())
        codebook = np.load(output_dir / "codebook.npy")
        return metadata, codebook

    def _write_source(self, root: Path, pen_points_per_stroke: int) -> None:
        src = root / "src"
        src.mkdir()
        def s5(pts):
            return np.asarray(pts, dtype=np.float32)
        for i in range(2):
            pts = [[j * 10, 0, 1, 0, 0] for j in range(pen_points_per_stroke)]
            np.savez(src / f"stroke{i}.npz", stroke5=s5(pts))

    def test_metadata_k_matches_codebook_when_k_exceeds_deltas(self) -> None:
        # K (100) far exceeds the number of drawing deltas -> codebook reduced.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_source(root, pen_points_per_stroke=3)
            metadata, codebook = self._run(root / "src", root / "out", K=100)
            self.assertEqual(metadata["K"], codebook.shape[0])
            self.assertLess(metadata["K"], 100)

    def test_metadata_k_equals_requested_when_k_within_deltas(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_source(root, pen_points_per_stroke=50)
            metadata, codebook = self._run(root / "src", root / "out", K=10)
            self.assertEqual(metadata["K"], codebook.shape[0])
            self.assertEqual(metadata["K"], 10)


if __name__ == "__main__":
    unittest.main()