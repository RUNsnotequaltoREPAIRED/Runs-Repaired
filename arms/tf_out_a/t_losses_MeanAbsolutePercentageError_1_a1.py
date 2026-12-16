import tensorflow as tf

"\nTask 1: import TensorFlow 2.10.0\nTask 2: Generate input data\nTask 3: Call the API tf.losses.MeanAbsolutePercentageError\ntf.losses.MeanAbsolutePercentageError(reduction=losses_utils.ReductionV2.SUM_OVER_BATCH_SIZE,name='mean_absolute_percentage_error')\n"
y_true = tf.constant([1.0, 2.0, 3.0], shape=[3, 1])
y_pred = tf.constant([1.0, 2.0, 3.0], shape=[3, 1])
tf.losses.MeanAbsolutePercentageError(reduction=tf.losses.Reduction.SUM_OVER_BATCH_SIZE, name='mean_absolute_percentage_error')
tf.losses.MeanAbsolutePercentageError(reduction=tf.losses.Reduction.SUM, name='mean_absolute_percentage_error')
tf.losses.MeanAbsolutePercentageError(reduction=tf.losses.Reduction.NONE, name='mean_absolute_percentage_error')