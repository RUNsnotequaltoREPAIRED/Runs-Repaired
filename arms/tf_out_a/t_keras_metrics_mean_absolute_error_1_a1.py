import numpy as np
import tensorflow as tf

x_train = np.random.randn(1000, 1)
y_train = np.random.randn(1000, 1)
x_test = np.random.randn(1000, 1)
y_test = np.random.randn(1000, 1)
mae = tf.keras.metrics.MeanAbsoluteError()(y_train, y_train)
print(mae)