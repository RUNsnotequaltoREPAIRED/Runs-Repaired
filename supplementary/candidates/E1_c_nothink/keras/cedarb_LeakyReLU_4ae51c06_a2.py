import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/4ae51c0652fe112cfc945a9a97e834b3512d3dbe.p', 'rb'))
# negative_slope removed: original value was negative/invalid; layer now uses default slope of 0.3
data.pop('negative_slope', None)
tensorflow.keras.layers.LeakyReLU(**data)