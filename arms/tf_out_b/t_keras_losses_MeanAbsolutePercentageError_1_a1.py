"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.losses.MeanAbsolutePercentageError
tf.keras.losses.MeanAbsolutePercentageError(reduction=losses_utils.ReductionV2.AUTO,name='mean_absolute_percentage_error')
"""
y_true = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
y_pred = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
loss = tf.keras.losses.MeanAbsolutePercentageError(name='mean_absolute_percentage_error')