import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/0ecfc26882a23eb484e6ad1edb7285ba68116403.p', 'rb'))
if 'negative_slope' in data and data['negative_slope'] is not None:
    try:
        slope = float(data['negative_slope'])
        if slope < 0:
            data['negative_slope'] = abs(slope)
    except (TypeError, ValueError):
        data['negative_slope'] = 0.3
elif 'negative_slope' in data and data['negative_slope'] is None:
    data['negative_slope'] = 0.3
tensorflow.keras.layers.LeakyReLU(**data)