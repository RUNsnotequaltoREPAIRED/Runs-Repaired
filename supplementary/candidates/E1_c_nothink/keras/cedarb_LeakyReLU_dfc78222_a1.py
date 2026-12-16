import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/dfc78222ae1a4901fcb8d33b7f446daa3415a9ed.p', 'rb'))
# negative_slope removed: it was negative, which is invalid for LeakyReLU; the layer will use the default negative_slope=0.3, so outputs for negative inputs will use that default slope instead of the removed value
data.pop('negative_slope', None)
tensorflow.keras.layers.LeakyReLU(**data)