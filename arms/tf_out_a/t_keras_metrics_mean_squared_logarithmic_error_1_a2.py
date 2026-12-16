import tensorflow as tf

# Task 1: import TensorFlow
# Task 2: Generate input data
# Task 3: Compute mean squared logarithmic error (functional API removed in Keras 3 / TF 2.19)
y_true = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
y_pred = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])


def mean_squared_logarithmic_error(y_true, y_pred):
    if hasattr(tf.keras.losses, "mean_squared_logarithmic_error"):
        return tf.keras.losses.mean_squared_logarithmic_error(y_true, y_pred)
    return tf.reduce_mean(
        tf.square(tf.math.log1p(y_pred) - tf.math.log1p(y_true)), axis=-1
    )


loss = mean_squared_logarithmic_error(y_true, y_pred)
print(loss)