import numpy as np
import tensorflow as tf

def input_fn():
    'Generate an input function for the Estimator.'
    ds = tf.data.Dataset.from_tensor_slices(({'a': np.array([1.0, 2.0, 3.0, 4.0])}, np.array([1, 1, 0, 0])))
    ds = ds.batch(2)
    return ds

ds = input_fn()
dataset_creator = tf.keras.utils.DatasetCreator(input_fn)