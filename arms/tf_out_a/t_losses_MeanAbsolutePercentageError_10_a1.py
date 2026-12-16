"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.losses.MeanAbsolutePercentageError
tf.losses.MeanAbsolutePercentageError(reduction=losses_utils.ReductionV2.AUTO,name='mean_absolute_percentage_error')
"""
import tensorflow as tf

# Task 2: Generate input data
y_true = tf.constant([1, 2, 3], dtype=tf.float32)
y_pred = tf.constant([1, 2, 3], dtype=tf.float32)

# Task 3: Call the API tf.losses.MeanAbsolutePercentageError
loss = tf.losses.MeanAbsolutePercentageError(
    reduction=tf.keras.losses.Reduction.SUM_OVER_BATCH_SIZE,
    name='mean_absolute_percentage_error'
)

result = loss(y_true, y_pred)
print("Loss:", float(result))