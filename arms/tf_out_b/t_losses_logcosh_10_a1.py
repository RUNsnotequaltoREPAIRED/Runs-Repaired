"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.losses.LogCosh
tf.losses.LogCosh(reduction=losses_utils.ReductionV2.AUTO,name='log_cosh')
"""
y_true = tf.constant([[1, 1, 1], [1, 1, 1]], dtype=tf.float32)
y_pred = tf.constant([[0, 1, 0], [0, 1, 0]], dtype=tf.float32)
loss = tf.losses.LogCosh(name='log_cosh')