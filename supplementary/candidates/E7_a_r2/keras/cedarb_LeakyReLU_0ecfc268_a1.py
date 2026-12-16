import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/0ecfc26882a23eb484e6ad1edb7285ba68116403.p', 'rb'))

if 'negative_slope' in data:
    slope = data['negative_slope']
    if slope is None:
        data['negative_slope'] = 0.3
    elif isinstance(slope, (int, float, np.integer, np.floating)) and float(slope) < 0:
        data['negative_slope'] = float(abs(slope))

tensorflow.keras.layers.LeakyReLU(**data)