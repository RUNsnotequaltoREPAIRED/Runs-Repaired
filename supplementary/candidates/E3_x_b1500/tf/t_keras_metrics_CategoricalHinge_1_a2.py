import tensorflow as tf

"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.metrics.CategoricalHinge
tf.keras.metrics.CategoricalHinge(name='categorical_hinge',dtype=None)
"""
y_true = tf.constant([[0, 1, 0], [0, 0, 1]])
y_pred = tf.constant([[0.6, 0.4, 0.1], [0.4, 0.6, 0.1]])
cat_hinge = tf.keras.metrics.CategoricalHinge()
cat_hinge.update_state(y_true, y_pred)
cat_hinge.reset_state()