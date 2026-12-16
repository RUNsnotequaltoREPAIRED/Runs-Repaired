import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/b6623f2e2d906a98564f215f950e236f79884495.p', 'rb'))

valid_keys = {'use_scale', 'score_metric', 'dropout', 'seed', 'name', 'trainable', 'dtype', 'dynamic', 'batch_input_shape', 'weights', 'input_dtype'}
data = {k: v for k, v in data.items() if k in valid_keys}

tensorflow.keras.layers.Attention(**data)