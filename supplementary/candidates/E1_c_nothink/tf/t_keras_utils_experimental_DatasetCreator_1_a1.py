import numpy as np
import tensorflow as tf


def gen_data():
    x = np.arange(0, 10, 0.1)
    y = np.sin(x)
    return (x, y)


x, y = gen_data()
dataset = tf.keras.utils.experimental.DatasetCreator(gen_data)