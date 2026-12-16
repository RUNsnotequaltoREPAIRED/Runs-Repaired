"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.experimental.LinearModel
tf.keras.experimental.LinearModel(units=1,activation=None,use_bias=True,kernel_initializer='zeros',bias_initializer='zeros',kernel_regularizer=None,bias_regularizer=None,**kwargs)
"""
import tensorflow as tf
import numpy as np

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
        bias_regularizer=None
    )
])
model.compile(optimizer='sgd', loss='mse')
model.fit(X, y, epochs=50, verbose=0)