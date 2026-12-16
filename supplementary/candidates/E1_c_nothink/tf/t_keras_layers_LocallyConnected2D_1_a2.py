import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

data = np.random.random((1, 4, 4, 1))
x = tf.keras.layers.Conv2D(1, 2, strides=2, padding='valid', use_bias=False, data_format='channels_last')(data)