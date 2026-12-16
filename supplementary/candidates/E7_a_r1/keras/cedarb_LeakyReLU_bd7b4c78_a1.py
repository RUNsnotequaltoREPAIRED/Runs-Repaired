import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/bd7b4c78cbe641aca3fb2ba89dae80f47c2e652f.p', 'rb'))

if 'negative_slope' in data and data['negative_slope'] is not None:
    negative_slope = float(data['negative_slope'])
    if negative_slope < 0:
        negative_slope = abs(negative_slope)
    data['negative_slope'] = negative_slope
else:
    data['negative_slope'] = 0.3

tensorflow.keras.layers.LeakyReLU(**data)