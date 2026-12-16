import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/3e0dda59661e8e400f4d1b8a62497da6def15e82.p', 'rb'))
valid_keys = {'use_scale': data.get('use_scale', False), 'dropout': data.get('dropout', 0.0)}
tensorflow.keras.layers.AdditiveAttention(**valid_keys)