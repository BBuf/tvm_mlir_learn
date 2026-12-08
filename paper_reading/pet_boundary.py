"""A one-dimensional analogue of PET's cross-image convolution boundary."""
import numpy as np


def correlate(x, kernel):
    # Correlation with one zero on either side, preserving the input length.
    padded = np.pad(x, (1, 1))
    return np.lib.stride_tricks.sliding_window_view(padded, 3) @ kernel


def compare(images, kernel):
    if images.ndim != 2 or images.shape[0] != 2 or images.shape[1] < 1:
        raise ValueError("expected two nonempty one-dimensional images")
    reference = np.stack([correlate(row, kernel) for row in images])
    packed = correlate(images.reshape(-1), kernel).reshape(images.shape)
    corrected = packed.copy()
    corrected[0, -1] -= kernel[2] * images[1, 0]
    corrected[1, 0] -= kernel[0] * images[0, -1]
    np.testing.assert_array_equal(packed[0, :-1], reference[0, :-1])
    np.testing.assert_array_equal(packed[1, 1:], reference[1, 1:])
    np.testing.assert_array_equal(corrected, reference)
    return packed - reference


if __name__ == "__main__":
    error = compare(np.array([[1, 2, 3], [4, 5, 6]]), np.array([2, 3, 4]))
    np.testing.assert_array_equal(error, [[0, 0, 16], [6, 0, 0]])
    print("Excess introduced at the seam:\n", error)
    rng = np.random.default_rng(31)
    for width in (1, 2, 5, 11):
        for _ in range(20):
            compare(rng.integers(-6, 7, (2, width)), rng.integers(-4, 5, 3))
