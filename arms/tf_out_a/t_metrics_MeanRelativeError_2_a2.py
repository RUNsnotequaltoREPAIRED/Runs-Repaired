```python
import tensorflow as tf

# Task 1: import TensorFlow 2.x (TensorFlow 2.19)
# Task 2: Generate input data
# Task 3: Call the API tf.keras.metrics.MeanRelativeError
#         tf.keras.metrics.MeanRelativeError(normalizer, name=None, dtype=None)

y_true = tf.constant([[0.0, 1.0], [0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
y_pred = tf.constant([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1.0, 1.0]])

mre = tf.keras.metrics.MeanRelativeError(normalizer=1.0, name='mre')
mre.update_state(y_true, y_pred)
mre_result