import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/dfc78222ae1a4901fcb8d33b7f446daa3415a9ed.p', 'rb'))
if data.get('negative_slope') is not None and data['negative_slope'] < 0:
    data['negative_slope'] = abs(float(data['negative_slope']))
tensorflow.keras.layers.LeakyReLU(**data)