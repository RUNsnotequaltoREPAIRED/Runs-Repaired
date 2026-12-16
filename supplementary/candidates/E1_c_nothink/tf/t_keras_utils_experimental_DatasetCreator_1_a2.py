# Task 1: import TensorFlow
import numpy as np
import tensorflow as tf


# Task 2: Generate input data
# Task 3: Call the API tf.keras.utils.DatasetCreator
# tf.keras.utils.DatasetCreator(dataset_fn, input_options=None)

def gen_data():
    '''
    Generate input data
    '''
    x = np.arange(0, 10, 0.1)
    y = np.sin(x)
    return (x, y)


(x, y) = gen_data()
dataset = tf.keras.utils.DatasetCreator(gen_data, input_options=None)