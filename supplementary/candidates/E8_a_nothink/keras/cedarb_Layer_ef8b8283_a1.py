import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/ef8b8283223e514500993b4d2331aea0a944c53a.p', 'rb'))
def fix(v):
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return v
    if isinstance(v, dict):
        return {k: fix(x) for k, x in v.items()}
    return v
data = fix(data)
tensorflow.keras.layers.Layer(**data)