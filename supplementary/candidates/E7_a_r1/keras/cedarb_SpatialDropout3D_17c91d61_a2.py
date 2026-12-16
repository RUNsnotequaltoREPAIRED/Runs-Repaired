import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/17c91d61cc97243d874d3e696075b16490cb904b.p', 'rb'))

if 'rate' in data:
    try:
        rate = float(data['rate'])
    except (TypeError, ValueError):
        rate = 0.5
    if rate < 0.0 or rate > 1.0:
        rate = min(max(rate, 0.0), 1.0)
    data['rate'] = rate

tensorflow.keras.layers.SpatialDropout3D(**data)