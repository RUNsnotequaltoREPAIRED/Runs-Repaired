import tensorflow as tf

# Task 1: Print TensorFlow version
print(tf.__version__)

# Task 2: Generate input data
y_true = [0, 1, 1, 1, 0, 1, 0]
y_pred = [0, 0, 1, 1, 0, 0, 0]

# Task 3: Call the API tf.keras.metrics.Poisson
poisson = tf.keras.metrics.Poisson(name='poisson', dtype=None)
poisson.update_state(y_true, y_pred)
print('Poisson result:', float(poisson.result()))

# Task 3: Call the API tf.keras.metrics.Precision
precision = tf.keras.metrics.Precision(thresholds=None, top_k=None,
                                       class_id=None, name=None, dtype=None)
precision.update_state(y_true, y_pred)
print('Precision result:', float(precision.result()))