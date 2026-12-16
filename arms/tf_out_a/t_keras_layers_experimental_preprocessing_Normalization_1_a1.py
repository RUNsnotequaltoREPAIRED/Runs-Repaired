import numpy as np
import tensorflow as tf

x = np.random.randint(0, 100, (100, 1))
norm = tf.keras.layers.Normalization(axis=-1, mean=None, variance=None)
norm.adapt(x)
y = norm(x)
print(y)