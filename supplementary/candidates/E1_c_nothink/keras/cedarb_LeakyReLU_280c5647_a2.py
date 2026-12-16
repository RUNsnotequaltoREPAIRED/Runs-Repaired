import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/280c56473a186043e55644827fe1e06a187db8a8.p', 'rb'))
# negative_slope removed: negative values are invalid; layer defaults to negative_slope=0.3
data.pop('negative_slope', None)
tensorflow.keras.layers.LeakyReLU(**data)