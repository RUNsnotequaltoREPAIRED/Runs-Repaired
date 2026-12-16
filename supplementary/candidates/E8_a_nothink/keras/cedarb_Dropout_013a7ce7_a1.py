import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/013a7ce7b5aa1717151db7200266594f26f0b4e0.p', 'rb'))
data = {k: v for k, v in data.items() if v is not None and not (isinstance(v, list) and len(v) == 0)}
if 'rate' not in data:
    data['rate'] = 0.5
tensorflow.keras.layers.Dropout(**data)