import numpy as np
import tensorflow as tf

x = np.array([-1.0, 2.0, -3.0, 4.0])
y = tf.keras.activations.relu(x)
y = tf.keras.activations.relu(x, negative_slope=0.2)
y = tf.keras.activations.relu(x, max_value=3)
y = tf.keras.activations.relu(x, threshold=0.4)