import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/7c6c56e4060cecfb16e234f2a9b40fa2b43b48c7.p', 'rb'))

for key in list(data.keys()):
    value = data[key]
    if isinstance(value, np.ndarray):
        if value.size == 1:
            data[key] = value.item()
        else:
            data[key] = value.tolist()
    elif isinstance(value, np.generic):
        data[key] = value.item()

tensorflow.keras.layers.Dropout(**data)