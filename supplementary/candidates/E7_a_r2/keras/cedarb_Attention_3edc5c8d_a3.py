import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/3edc5c8db9b264f4291e106188b6484c80beb8f4.p', 'rb'))
valid_keys = {'use_scale', 'score_mode'}
data = {k: v for k, v in data.items() if k in valid_keys}
tensorflow.keras.layers.Attention(**data)