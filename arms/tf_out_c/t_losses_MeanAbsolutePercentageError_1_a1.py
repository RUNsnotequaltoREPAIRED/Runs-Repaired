"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.losses.MeanAbsolutePercentageError
tf.losses.MeanAbsolutePercentageError(reduction=losses_utils.ReductionV2.AUTO,name='mean_absolute_percentage_error')
"""
y_true = tf.constant([1.0, 2.0, 3.0], shape=[3, 1])
y_pred = tf.constant([1.0, 2.0, 3.0], shape=[3, 1])
tf.losses.MeanAbsolutePercentageError(name='mean_absolute_percentage_error')
tf.losses.MeanAbsolutePercentageError(reduction=tf.losses.Reduction.SUM, name='mean_absolute_percentage_error')
tf.losses.MeanAbsolutePercentageError(reduction=tf.losses.Reduction.NONE, name='mean_absolute_percentage_error')