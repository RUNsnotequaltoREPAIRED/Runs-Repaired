# Task 1: import TensorFlow
import tensorflow as tf

# Task 2: Generate input data
y_true = tf.constant([[0.0, 1.0], [0.0, 0.0]])
y_pred = tf.constant([[1.0, 1.0], [1.0, 1.0]])

# Task 3: Call the API tf.keras.losses.KLDivergence
kl_divergence = tf.keras.losses.KLDivergence(
    reduction=tf.keras.losses.Reduction.SUM_OVER_BATCH_SIZE,
    name='kl_divergence'
)

loss = kl_divergence(y_true, y_pred)
print('KL divergence loss:', loss.numpy())