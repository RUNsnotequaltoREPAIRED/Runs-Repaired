import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/280c56473a186043e55644827fe1e06a187db8a8.p', 'rb'))
data.pop('negative_slope', None)  # removed invalid negative_slope; default slope of 0.3 applies
tensorflow.keras.layers.LeakyReLU(**data)