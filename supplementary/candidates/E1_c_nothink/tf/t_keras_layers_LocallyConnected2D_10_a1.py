import numpy as np
import tensorflow as tf
from tensorflow import keras
from keras.api._v2.keras.layers import LocallyConnected1D, LocallyConnected2D

input_data = np.random.random((1, 3, 3, 1))
layer = LocallyConnected2D(1, 1)
output = layer(input_data)