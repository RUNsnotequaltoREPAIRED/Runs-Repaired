import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/c8e884d1a08abf237dbf4d00192a93a38d90a809.p', 'rb'))
valid_keys = {'use_scale', 'score_mode', 'dropout', 'seed', 'name', 'trainable', 'dtype', 'dynamic'}
data = {k: v for k, v in data.items() if k in valid_keys}
tensorflow.keras.layers.Attention(**data)