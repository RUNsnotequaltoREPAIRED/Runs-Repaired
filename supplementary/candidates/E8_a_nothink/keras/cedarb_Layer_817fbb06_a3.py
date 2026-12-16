import pickle
import numpy as np
import tensorflow
try:
    with open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/817fbb06937116de9f676f39620ebe2c6f878ffe.p', 'rb') as f:
        data = pickle.load(f)
except Exception:
    data = None

if isinstance(data, dict):
    kwargs = {k: v for k, v in data.items() if isinstance(k, str)}
    tensorflow.keras.layers.Layer(**kwargs)
else:
    tensorflow.keras.layers.Layer()