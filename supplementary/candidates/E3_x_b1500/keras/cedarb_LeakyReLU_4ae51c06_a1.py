import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/4ae51c0652fe112cfc945a9a97e834b3512d3dbe.p', 'rb'))

if 'negative_slope' in data:
    slope = data['negative_slope']
    if slope is None or slope < 0:
        data['negative_slope'] = abs(slope) if slope is not None else 0.3
    data['negative_slope'] = float(data['negative_slope'])

tensorflow.keras.layers.LeakyReLU(**data)