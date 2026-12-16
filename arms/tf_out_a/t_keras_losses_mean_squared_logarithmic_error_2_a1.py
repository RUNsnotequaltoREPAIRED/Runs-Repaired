import tensorflow as tf

# Task 1: import TensorFlow
# Task 2: Generate input data
y_true = [0.0, 1.0, 1.0, 0.0]
y_pred = [1.0, 1.0, 1.0, 0.0]

# Task 3: Call the API tf.keras.losses.mean_squared_logarithmic_error
# (functional alias removed in Keras 3 / TF 2.19; use the class instead)
loss = tf.keras.losses.MeanSquaredLogarithmicError()(y_true, y_pred)
print(loss)