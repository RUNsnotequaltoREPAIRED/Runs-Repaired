import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/b1c9145a848d698e3ce4919fef8ab0466266e47b.p', 'rb'))
if 'rate' in data:
    try:
        r = float(data['rate'])
    except (TypeError, ValueError):
        r = 0.5
    if not (np.isfinite(r) and 0.0 <= r < 1.0):
        r = 0.5
    data['rate'] = r
tensorflow.keras.layers.SpatialDropout2D(**data)