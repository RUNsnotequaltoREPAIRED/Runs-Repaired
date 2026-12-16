import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/fe5976253360d6aa4cf642f1efa9136ac0b551f7.p', 'rb'))

if isinstance(data, dict):
    rate = data.get('rate', 0.5)
    try:
        rate = float(rate)
    except Exception:
        rate = 0.5
    if not (0.0 <= rate < 1.0):
        rate = 0.5
    data['rate'] = rate

tensorflow.keras.layers.SpatialDropout1D(**data)