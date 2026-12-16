import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/4ae51c0652fe112cfc945a9a97e834b3512d3dbe.p', 'rb'))

if isinstance(data, dict) and 'negative_slope' in data:
    if data['negative_slope'] is None or data['negative_slope'] < 0:
        data['negative_slope'] = 0.3 if data['negative_slope'] is None else abs(data['negative_slope'])

tensorflow.keras.layers.LeakyReLU(**data)