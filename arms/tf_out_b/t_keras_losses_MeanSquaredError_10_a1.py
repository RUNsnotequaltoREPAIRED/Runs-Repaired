"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.losses.MeanSquaredError
tf.keras.losses.MeanSquaredError(reduction=losses_utils.ReductionV2.AUTO,name='mean_squared_error')
"""
x = np.random.rand(10, 1)
y = np.random.rand(10, 1)
loss = tf.keras.losses.MeanSquaredError(name='mean_squared_error')