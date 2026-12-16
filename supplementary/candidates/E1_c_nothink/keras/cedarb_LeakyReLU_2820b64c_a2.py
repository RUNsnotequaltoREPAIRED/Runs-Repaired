import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/2820b64cd447cc08b1b5cccd923225e42dc2f967.p', 'rb'))
data.pop('negative_slope', None)
# negative_slope removed: invalid negative value rejected by LeakyReLU; default slope (0.3) applies
tensorflow.keras.layers.LeakyReLU(**data)