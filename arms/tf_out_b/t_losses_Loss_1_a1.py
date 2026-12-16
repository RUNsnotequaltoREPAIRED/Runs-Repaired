"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.losses.Loss
tf.losses.Loss(reduction=losses_utils.ReductionV2.AUTO,name=None)
"""
y_true = tf.constant([1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1])
y_pred = tf.constant([1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1])
loss = tf.losses.Loss(name=None)