import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/ab31a1e2edd01bfe3fc5783931d3e653fcf8a166.p', 'rb'))
if 'rate' in data:
    try:
        rate = float(data['rate'])
    except (TypeError, ValueError):
        rate = 0.5
    if not (0.0 <= rate < 1.0):
        rate = rate % 1.0
    if not (0.0 <= rate < 1.0):
        rate = 0.5
    data['rate'] = rate
tensorflow.keras.layers.SpatialDropout2D(**data)