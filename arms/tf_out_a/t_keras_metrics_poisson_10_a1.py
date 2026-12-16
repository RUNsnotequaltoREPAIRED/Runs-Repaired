```python
import tensorflow as tf

print(tf.__version__)

# Task 2: Generate input data
# Task 3: Call the API tf.keras.metrics.Poisson
y_true = [0, 1, 1, 1, 0, 1, 0]
y_pred = [0, 0, 1, 1, 0, 0, 0]
poisson = tf.keras.metrics.Poisson(name='poisson', dtype=None)
poisson.update_state(
    tf.constant(y_true, dtype=tf.float32),
    tf.constant(y_pred, dtype=tf.float32),
)
print(poisson.result().numpy())

# Task 2: Generate input data
# Task 3: Call the API tf.keras.metrics.Precision
y_true = [0, 1, 1, 1, 0, 1, 0]
y_pred = [0, 0, 1, 1, 0, 0, 0]
precision = tf.keras.metrics.Precision(
    thresholds=None, top_k=None, class