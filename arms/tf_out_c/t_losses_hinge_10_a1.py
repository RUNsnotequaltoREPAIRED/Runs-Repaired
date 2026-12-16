"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.losses.Hinge
tf.losses.Hinge(reduction=losses_utils.ReductionV2.AUTO,name='hinge')
"""
labels = tf.constant([1, 1, 0, 0])
logits = tf.constant([[1.0, 1.0], [1.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
loss = tf.losses.Hinge(name='hinge')