import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/472d1afeac5a3091b86b3c76e5a99bb5111c4d96.p', 'rb'))
if 'negative_slope' in data and (data['negative_slope'] is None or data['negative_slope'] < 0):
    data['negative_slope'] = abs(data['negative_slope']) if data['negative_slope'] is not None else 0.3
if 'alpha' in data and (data['alpha'] is None or data['alpha'] < 0):
    data['alpha'] = abs(data['alpha']) if data['alpha'] is not None else 0.3
tensorflow.keras.layers.LeakyReLU(**data)