import pickle
import numpy as np
import tensorflow

path = './tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/f060d42e0fba3d92f5aaee73235b74f28a76dbb6.p'
data = pickle.load(open(path, 'rb'))

if isinstance(data, dict):
    allowed = {'use_scale', 'name', 'trainable', 'dtype', 'dynamic'}
    data = {k: v for k, v in data.items() if k in allowed}

tensorflow.keras.layers.Attention(**data)