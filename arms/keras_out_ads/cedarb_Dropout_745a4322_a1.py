import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/745a432213221d1d5ba1fb26abb2b590ab4827ce.p', 'rb'))

if isinstance(data, dict):
    for key, value in list(data.items()):
        if isinstance(value, np.ndarray) and value.size == 1:
            data[key] = value.item()
        elif isinstance(value, np.ndarray):
            data[key] = value.ravel()[0].item()

tensorflow.keras.layers.Dropout(**data)