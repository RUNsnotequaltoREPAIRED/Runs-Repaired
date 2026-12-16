import numpy as np
import tensorflow as tf
from tensorflow.keras.metrics import MeanTensor
input_data = np.random.randint(0, 100, (10, 10))
input_tensor = tf.convert_to_tensor(input_data, dtype=tf.float32)
mean_tensor = MeanTensor('mean_tensor')