import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/9e58d34cf19486fba66d6529fe2b00d4b8c836ec.p', 'rb'))
# negative_slope removed: the invalid negative value changed activation slope semantics; default slope (0.3) now applies
data.pop('negative_slope', None)
tensorflow.keras.layers.LeakyReLU(**data)