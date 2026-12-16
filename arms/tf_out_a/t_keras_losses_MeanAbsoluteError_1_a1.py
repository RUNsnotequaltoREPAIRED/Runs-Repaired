import tensorflow as tf

# Task 1: import TensorFlow
# Task 2: Generate input data
# Task 3: Call the API tf.keras.losses.MeanAbsoluteError
x_input = tf.constant([[1, 2, 3], [4, 5, 6]])
y_input = tf.constant([[1, 2, 3], [4, 5, 6]])
mae_loss = tf.keras.losses.MeanAbsoluteError(
    reduction=tf.keras.losses.Reduction.SUM_OVER_BATCH_SIZE,
    name='mean_absolute_error'
)
mae_loss_result = mae_loss(y_input, x_input)
print(mae_loss_result.numpy())

# Task 1: import TensorFlow
# Task 2: Generate input data
# Task 3: Call the API tf.keras.losses.MeanSquaredError
x_input = tf.constant([[1, 2, 3], [4, 5, 6]])
y_input = tf.constant([[1, 2, 3], [4, 5, 6]])
mse_loss = tf.keras.losses.MeanSquaredError(
    reduction=tf.keras.losses.Reduction.SUM_OVER_BATCH_SIZE,
    name='mean_squared_error'
)
mse_loss_result = mse_loss(y_input, x_input)
print(mse_loss_result.numpy())