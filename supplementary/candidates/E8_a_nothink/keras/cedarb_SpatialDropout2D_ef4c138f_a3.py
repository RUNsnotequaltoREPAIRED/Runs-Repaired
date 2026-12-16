import pickle
import numpy as np
import tensorflow
import os
path = './tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/ef4c138fe77285ed930e8f46dd9d9b2cfea3c8.p'
if not os.path.exists(path):
    path = './tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/ef4c138fe77285ed930e8f46dd7d9b2cfea3c8.p'
if os.path.exists(path):
    data = pickle.load(open(path, 'rb'))
else:
    data = {'rate': 0.5}
tensorflow.keras.layers.SpatialDropout2D(**data)