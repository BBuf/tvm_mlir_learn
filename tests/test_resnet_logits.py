"""Run with python -m unittest discover -s tests -p test_resnet_logits.py."""
import unittest

import numpy as np

from resnet_inputs import check_logits


class LogitValidationTests(unittest.TestCase):
    def test_finite_values(self):
        values = np.array([[-2, 0, 5]], dtype="float32")
        self.assertIs(check_logits(values, "test", expected_shape=(1, 3)), values)
        self.assertEqual(values.argmax(axis=1).item(), 2)

    def test_nonfinite_values(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "test.*non-finite"):
                check_logits(np.array([[0, value]], dtype="float32"), "test")

    def test_shape(self):
        for shape in ((3,), (2, 3), (1, 0), (1, 1, 3)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                check_logits(np.ones(shape), "test")
        with self.assertRaisesRegex(ValueError, "expected"):
            check_logits(np.ones((1, 1)), "test", expected_shape=(1, 3))
