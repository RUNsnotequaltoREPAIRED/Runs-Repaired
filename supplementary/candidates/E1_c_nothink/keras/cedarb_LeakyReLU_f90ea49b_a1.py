import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/f90ea49bc81a31a9f4acdbbfc7124b9585f4d68c.p', 'rb'))
# Removed invalid negative_slope; layer now uses the default positive slope for all inputs.
data.pop('negative_slope', None)
tensorflow.keras.layers.LeakyReLU(**data)