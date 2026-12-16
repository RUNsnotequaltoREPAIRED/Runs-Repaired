import tensorflow as tf
from tensorflow.python.keras.utils import losses_utils

# Task 1: import TensorFlow 2.10.0 (running with TensorFlow 2.19)

# Task 2: Generate input data
# Labels must be in the valid range [0, num_classes) -> for 4 classes: 0, 1, 2, 3
y_true = tf.constant([0, 1, 2, 3], dtype=tf.int64)
y_pred = tf.constant([[0.1, 0.2, 0.3, 0.4],
                      [0.2, 0.2, 0.2, 0.4],
                      [0.2, 0.2, 0.2, 0.4],
                      [0.2, 0.2, 0.2, 0.4]], dtype=tf.float32)

# Task 3: Call the API tf.losses.SparseCategoricalCrossentropy
# tf.losses.SparseCategoricalCrossentropy(from_logits=False, reduction=losses_utils.ReductionV2.AUTO, name='sparse_categorical_crossentropy')
loss = tf.losses.SparseCategoricalCrossentropy(
    from_logits=False,
    reduction=tf.losses.Reduction.AUTO,
    name='sparse_categorical_crossentropy'
)

result = loss(y_true, y_pred)
print("Loss:", float(result))