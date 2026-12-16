import tensorflow as tf

# Task 1: import TensorFlow 2.10.0
print(tf.__version__)

# Task 2: Generate input data
y_true = [0, 1, 1, 1, 0, 1, 0]
y_pred = [0, 0, 1, 1, 0, 0, 0]

# Task 3: Call the API tf.keras.metrics.Poisson
# tf.keras.metrics.Poisson(name='poisson', dtype=None)
poisson = tf.keras.metrics.Poisson(name='poisson')
poisson.update_state(y_true, y_pred)

# Task 1: import TensorFlow 2.10.0
print(tf.__version__)

# Task 2: Generate input data
y_true = [0, 1, 1, 1, 0, 1, 0]
y_pred = [0, 0, 1, 1, 0, 0, 0]

# Task 3: Call the API tf.keras.metrics.Precision
# tf.keras.metrics.Precision(thresholds=None, top_k=None, class_id=None, name=None, dtype=None)
precision = tf.keras.metrics.Precision()
precision.update_state(y_true, y_pred)