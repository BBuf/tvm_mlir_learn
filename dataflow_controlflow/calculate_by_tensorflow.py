"""Compare eager evaluation with graph execution in TensorFlow 2."""
import tensorflow as tf


def cal(a, b, c):
    return (a + b) * c


def main():
    # Tracing the scalar graph keeps the two arithmetic nodes visible.
    scalar = tf.TensorSpec([], tf.float32)
    scalar_graph = tf.function(cal, input_signature=[scalar] * 3)
    inputs = tuple(tf.constant(value, tf.float32) for value in (1, 2, 3))
    tf.debugging.assert_equal(scalar_graph(*inputs), 9.0)
    print("eager:", cal(*inputs).numpy(), "graph:", scalar_graph(*inputs).numpy())
    operations = [op.type for op in scalar_graph.get_concrete_function().graph.get_operations()]
    assert "AddV2" in operations and "Mul" in operations
    print("graph operations:", operations)

    # None in the dimension admits new vector lengths without another trace.
    vector = tf.TensorSpec([None], tf.float32)
    vector_graph = tf.function(cal, input_signature=[vector] * 3)
    for length in (2, 3):
        a = tf.range(length, dtype=tf.float32)
        inputs = a, tf.ones_like(a), tf.fill([length], 3.0)
        tf.debugging.assert_equal(vector_graph(*inputs), cal(*inputs))
    assert vector_graph.experimental_get_tracing_count() == 1


if __name__ == "__main__":
    main()
