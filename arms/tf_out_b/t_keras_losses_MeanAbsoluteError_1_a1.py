"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.losses.MeanAbsoluteError
tf.keras.losses.MeanAbsoluteError(reduction=losses_utils.ReductionV2.AUTO,name='mean_absolute_error')
"""
x_input = tf.constant([[1, 2, 3], [4, 5, 6]])
y_input = tf.constant([[1, 2, 3], [4, 5, 6]])
mae_loss = tf.keras.losses.MeanAbsoluteError(name='mae_loss')
mae_loss_result = mae_loss(y_input, x_input)
"\nTask 1: import TensorFlow 2.10.0\nTask 2: Generate input data\nTask 3: Call the API tf.keras.losses.MeanSquaredError\ntf.keras.losses.MeanSquaredError(reduction=losses_utils.ReductionV2.AUTO,name='mean_squared_error')\n"
x_input = tf