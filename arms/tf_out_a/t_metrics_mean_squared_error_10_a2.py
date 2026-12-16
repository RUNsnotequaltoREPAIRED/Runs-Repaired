import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf

# Task 1: import TensorFlow
# Task 2: Generate input data
y_true = tf.constant([1, 0, 1, 0], shape=[2, 2])
y_pred = tf.constant([1, 1, 1, 0], shape=[2, 2])
# Task 3: Call the API tf.metrics.mean_squared_error
# (functional keras.losses.mean_squared_error was removed in Keras 3 / TF 2.16+;
#  replicate its per-sample behavior: mean over the last axis)
mse = tf.reduce_mean(tf.square(y_pred - y_true), axis=-1)
print(mse)