import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.experimental import LinearModel

X = np.random.rand(100, 1)
y = ((3 + (2 * X)) + np.random.randn(100, 1))
model = LinearModel(units=1)
model.compile(optimizer='sgd', loss='mse')
model.fit(X, y, epochs=50, verbose=0)