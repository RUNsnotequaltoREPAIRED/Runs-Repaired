import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/68f8dfb6cea3781269e16b61db008eac02ed53e8.p', 'rb'))
data.pop('negative_slope', None)
# negative_slope removed: invalid negative value rejected by LeakyReLU; default slope of 0.3 applies
tensorflow.keras.layers.LeakyReLU(**data)