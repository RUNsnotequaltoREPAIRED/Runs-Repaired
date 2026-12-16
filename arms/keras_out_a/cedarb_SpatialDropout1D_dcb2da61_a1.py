import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/dcb2da61b0dc29154127121915446469f0ff60c5.p', 'rb'))

def to_scalar(value):
    if isinstance(value, np.ndarray):
        value = np.ravel(value)[0]
    return value

data = {key: to_scalar(value) for key, value in data.items()}

tensorflow.keras.layers.SpatialDropout1D(**data)