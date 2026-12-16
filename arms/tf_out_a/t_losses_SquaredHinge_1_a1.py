import tensorflow as tf

# Task 1: import TensorFlow
# Task 2: Generate input data
labels = tf.constant([[0.0], [1.0], [1.0], [0.0], [1.0], [1.0], [1.0], [0.0]])
predictions = tf.constant([[0.1], [0.8], [0.1], [0.3], [0.6], [0.4], [0.9], [0.8]])

# Task 3: Call the API tf.losses.SquaredHinge
loss = tf.losses.SquaredHinge(
    reduction=tf.keras.losses.Reduction.SUM_OVER_BATCH_SIZE,
    name='squared_hinge'
)
result = loss(labels, predictions)
print(result.numpy())