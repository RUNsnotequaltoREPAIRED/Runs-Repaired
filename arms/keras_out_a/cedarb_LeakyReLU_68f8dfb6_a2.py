import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/68f8dfb6cea3781269e16b61db008eac02ed53e8.p', 'rb'))

if 'alpha' in data:
    data['negative_slope'] = data.pop('alpha')

if 'negative_slope' in data:
    slope = data['negative_slope']
    try:
        slope = float(slope)
    except (TypeError, ValueError):
        slope = 0.3
    if slope is None or slope < 0:
        slope = abs(slope) if slope is not None else 0.3
    data['negative_slope'] = slope

tensorflow.keras.layers.LeakyReLU(**data)