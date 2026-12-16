import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/fe5976253360d6aa4cf642f1efa9136ac0b551f7.p', 'rb'))
if 'rate' in data:
    try:
        r = float(data['rate'])
    except (TypeError, ValueError):
        r = 0.5
    if not (np.isfinite(r) and 0.0 <= r < 1.0):
        r = 0.5
    data['rate'] = r
tensorflow.keras.layers.SpatialDropout1D(**data)