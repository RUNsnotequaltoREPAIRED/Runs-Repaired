import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/dfc78222ae1a4901fcb8d33b7f446daa3415a9ed.p', 'rb'))
# Removed negative_slope: invalid negative value; layer now uses default positive slope of 0.3 for downstream users
data.pop('negative_slope', None)
tensorflow.keras.layers.LeakyReLU(**data)