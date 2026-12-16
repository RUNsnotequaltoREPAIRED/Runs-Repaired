"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.losses.Poisson
tf.losses.Poisson(reduction=losses_utils.ReductionV2.AUTO,name='poisson')
"""
y_true = tf.constant([[1.0], [0.0], [1.0], [1.0]], dtype=tf.float32)
y_pred = tf.constant([[0.9], [0.2], [0.8], [0.8]], dtype=tf.float32)
loss = tf.losses.Poisson(name='poisson')
result = loss(y_true, y_pred)