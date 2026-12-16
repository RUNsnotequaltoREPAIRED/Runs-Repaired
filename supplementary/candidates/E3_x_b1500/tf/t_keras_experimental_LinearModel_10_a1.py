"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Equivalent of tf.keras.experimental.LinearModel
        (tf.keras.experimental was removed in TF >= 2.16; LinearModel is
        equivalent to a single Dense layer with linear activation and
        zero-initialized kernel/bias)
"""
import numpy as np
import tensorflow as tf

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