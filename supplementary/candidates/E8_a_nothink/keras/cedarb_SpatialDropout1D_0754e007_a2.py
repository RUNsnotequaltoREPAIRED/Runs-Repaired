import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/0754e0070bc3448c914813a010a5fcd3d1edca82.p', 'rb'))
if 'rate' in data:
    rate = float(data['rate'])
    if not np.isfinite(rate) or rate < 0.0 or rate >= 1.0:
        rate = 0.5
    data['rate'] = rate
tensorflow.keras.layers.SpatialDropout1D(**data)