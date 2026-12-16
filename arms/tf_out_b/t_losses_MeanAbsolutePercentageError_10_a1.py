"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.losses.MeanAbsolutePercentageError
tf.losses.MeanAbsolutePercentageError(reduction=losses_utils.ReductionV2.AUTO,name='mean_absolute_percentage_error')
"""
y_true = tf.constant([1, 2, 3])
y_pred = tf.constant([1, 2, 3])
loss = tf.losses.MeanAbsolutePercentageError(name='mean_absolute_percentage_error')