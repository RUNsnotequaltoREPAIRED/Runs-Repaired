import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/c397a1dfc5297fbd87b7d8b1c3ebff6fab67de22.p', 'rb'))

if not isinstance(data, dict):
    data = {'name': str(data)}

kwargs = {}
for k, v in data.items():
    if k == 'name':
        if v is None or not isinstance(v, str):
            v = str(v)
        v = v.replace('/', '_').replace(' ', '_')
    kwargs[k] = v

tensorflow.keras.layers.Layer(**kwargs)