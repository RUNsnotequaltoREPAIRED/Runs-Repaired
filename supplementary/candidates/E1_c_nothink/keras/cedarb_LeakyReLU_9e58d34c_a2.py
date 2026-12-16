import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/9e58d34cf19486fba66d6529fe2b00d4b8c836ec.p', 'rb'))
# negative_slope removed: negative values are invalid for LeakyReLU; default 0.3 slope is used instead.
data.pop('negative_slope', None)
tensorflow.keras.layers.LeakyReLU(**data)