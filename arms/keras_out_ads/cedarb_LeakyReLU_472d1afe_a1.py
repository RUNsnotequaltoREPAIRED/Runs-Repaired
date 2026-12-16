import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/472d1afeac5a3091b86b3c76e5a99bb5111c4d96.p', 'rb'))

if 'negative_slope' in data:
    ns = data['negative_slope']
    if ns is None or ns < 0:
        data['negative_slope'] = 0.3

tensorflow.keras.layers.LeakyReLU(**data)