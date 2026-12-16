import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ReLU/0062bf669adc3ecb1c084c726b19f71019298230.p', 'rb'))

for key, value in data.items():
    if isinstance(value, (np.ndarray, list, tuple)):
        if len(value) > 0:
            data[key] = abs(float(np.ravel(value)[0]))
        else:
            data[key] = None

tensorflow.keras.layers.ReLU(**data)