"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.losses.mean_absolute_percentage_error
tf.losses.mean_absolute_percentage_error(y_true,y_pred)
"""
x_data = np.linspace(-1, 1, 100)
y_data = 2 * x_data + 1.0 + np.random.randn(*x_data.shape) * 0.4
y_true = tf.constant(y_data)
y_pred = tf.constant(x_data)
loss = tf.losses.MeanAbsolutePercentageError()(y_true, y_pred)