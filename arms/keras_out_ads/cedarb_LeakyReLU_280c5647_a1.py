import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/280c56473a186043e55644827fe1e06a187db8a8.p', 'rb'))

if isinstance(data, dict):
    negative_slope = data.get('negative_slope')
    if negative_slope is None or (isinstance(negative_slope, (int, float)) and negative_slope < 0):
        data['negative_slope'] = 0.3

tensorflow.keras.layers.LeakyReLU(**data)