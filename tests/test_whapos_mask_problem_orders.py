import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from ceres3.instruments.whaposAIpipe import PipelineConfig, WhaposPipeline


class MaskProblemOrdersTests(unittest.TestCase):
    def test_configured_ranges_mask_only_overlapping_orders(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pipeline = WhaposPipeline(PipelineConfig(root, root))
            pipeline.instrument = replace(
                pipeline.instrument, telluric_mask_ranges=((10, 20), (30, 40))
            )
            spec = np.zeros((1, 5, 2))
            spec[0] = [[11, 12], [30, 31], [10, 20], [40, 50], [21, 29]]
            weights = np.array([1.0, 2.0, 3.0, 0.0, 5.0])

            pipeline._mask_problem_orders(spec, weights)

            np.testing.assert_array_equal(weights, [0.0, 0.0, 3.0, 0.0, 5.0])


if __name__ == "__main__":
    unittest.main()
