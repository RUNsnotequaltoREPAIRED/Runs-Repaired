import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/280c56473a186043e55644827fe1e06a187db8a8.p', 'rb'))

if 'negative_slope' in data and data['negative_slope'] is not None:
    try:
        slope = float(data['negative_slope'])
    except (TypeError, ValueError):
        slope = 0.3
    if slope < 0:
        slope = abs(slope)
    data['negative_slope'] = slope

tensorflow.keras.layers.LeakyReLU(**data)