import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/9423aa891b2797e806c94048102671b63dddf40f.p', 'rb'))
# negative_slope removed: it was negative, which is invalid for LeakyReLU; default alpha (0.3) is used instead
data.pop('negative_slope', None)
tensorflow.keras.layers.LeakyReLU(**data)