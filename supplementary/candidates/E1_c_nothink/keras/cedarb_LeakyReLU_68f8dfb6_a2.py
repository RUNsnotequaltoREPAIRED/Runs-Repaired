import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/68f8dfb6cea3781269e16b61db008eac02ed53e8.p', 'rb'))
# negative_slope removed: invalid negative value; layer will use default slope semantics
data.pop('negative_slope', None)
tensorflow.keras.layers.LeakyReLU(**data)