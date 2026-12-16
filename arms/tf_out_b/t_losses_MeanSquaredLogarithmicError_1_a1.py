"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.losses.MeanSquaredLogarithmicError
tf.losses.MeanSquaredLogarithmicError(reduction=losses_utils.ReductionV2.AUTO,name='mean_squared_logarithmic_error')
"""
y_true = tf.constant([[1, 2, 3], [4, 5, 6]])
y_pred = tf.constant([[1, 2, 3], [4, 5, 7]])
tf.losses.MeanSquaredLogarithmicError(name='mean_squared_logarithmic_error')