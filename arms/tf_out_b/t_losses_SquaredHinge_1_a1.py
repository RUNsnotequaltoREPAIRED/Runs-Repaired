"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.losses.SquaredHinge
tf.losses.SquaredHinge(reduction=losses_utils.ReductionV2.AUTO,name='squared_hinge')
"""
labels = tf.constant([[0.0], [1.0], [1.0], [0.0], [1.0], [1.0], [1.0], [0.0]])
predictions = tf.constant([[0.1], [0.8], [0.1], [0.3], [0.6], [0.4], [0.9], [0.8]])
loss = tf.losses.SquaredHinge(name='squared_hinge')