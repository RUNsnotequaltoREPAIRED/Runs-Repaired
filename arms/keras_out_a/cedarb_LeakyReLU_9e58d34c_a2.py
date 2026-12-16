import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/9e58d34cf19486fba66d6529fe2b00d4b8c836ec.p', 'rb'))
for key in ('negative_slope', 'alpha'):
    if key in data and data[key] is not None and data[key] < 0:
        data[key] = abs(data[key])
tensorflow.keras.layers.LeakyReLU(**data)