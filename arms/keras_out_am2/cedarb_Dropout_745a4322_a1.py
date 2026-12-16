import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/745a432213221d1d5ba1fb26abb2b590ab4827ce.p', 'rb'))
for key in data:
    if isinstance(data[key], np.ndarray):
        data[key] = float(data[key].flat[0])
tensorflow.keras.layers.Dropout(**data)