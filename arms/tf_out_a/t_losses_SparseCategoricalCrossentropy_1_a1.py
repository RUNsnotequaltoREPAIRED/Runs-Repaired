# Task 1: import TensorFlow
import tensorflow as tf

# Task 2: Generate input data
y_true = tf.constant([1, 2, 3, 4])
y_pred = tf.constant([[0.1, 0.2, 0.3, 0.4], [0.2, 0.2, 0.2, 0.4], [0.2, 0.2, 0.2, 0.4], [0.2, 0.2, 0.2, 0.4]])

# Task 3: Call the API tf.losses.SparseCategoricalCrossentropy
loss = tf.losses.SparseCategoricalCrossentropy(
    from_logits=False,
    reduction='sum_over_batch_size',
    name='sparse_categorical_crossentropy'
)

loss_value = loss(y_true, y_pred)
print(loss_value)