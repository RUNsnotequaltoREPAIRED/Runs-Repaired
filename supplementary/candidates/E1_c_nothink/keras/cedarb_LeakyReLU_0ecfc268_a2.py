import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/0ecfc26882a23eb484e6ad1edb7285ba68116403.p', 'rb'))
# negative_slope removed: invalid negative value; layer now uses default slope of 0.3
data.pop('negative_slope', None)
tensorflow.keras.layers.LeakyReLU(**data)