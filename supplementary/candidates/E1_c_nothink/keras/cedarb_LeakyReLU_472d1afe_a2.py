import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/472d1afeac5a3091b86b3c76e5a99bb5111c4d96.p', 'rb'))
data.pop('negative_slope', None)
# negative_slope removed: invalid negative value not permitted; default slope of 0.3 applies to negative inputs
tensorflow.keras.layers.LeakyReLU(**data)