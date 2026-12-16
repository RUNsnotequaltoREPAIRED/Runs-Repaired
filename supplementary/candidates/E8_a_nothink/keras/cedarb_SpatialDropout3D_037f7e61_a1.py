import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/037f7e6104379241a61504dbfba7d53d7a96d52a.p', 'rb'))
if 'rate' in data:
    try:
        r = float(data['rate'])
        if not (np.isfinite(r) and 0.0 <= r < 1.0):
            r = 0.5
    except (TypeError, ValueError):
        r = 0.5
    data['rate'] = r
tensorflow.keras.layers.SpatialDropout3D(**data)