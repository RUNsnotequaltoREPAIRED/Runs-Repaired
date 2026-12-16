import numpy as np
import tensorflow as tf

# Task 1: import TensorFlow 2.19 (tf.keras.experimental.LinearModel was removed;
# replaced with an equivalent single Dense layer model)
X = np.random.rand(100, 1)
y = ((3 + (2 * X)) + np.random.randn(100, 1))

model = tf.keras.Sequential([
    tf.keras.layers.Dense(
        units=1,
        activation=None,
        use_bias=True,
        kernel_initializer='zeros',
        bias_initializer='zeros',
        kernel_regularizer=None,
        bias_regularizer=None,
    )
])
model.compile(optimizer='sgd', loss='mse')
model.fit(X, y, epochs=50, verbose=0)