import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/037f7e6104379241a61504dbfba7d53d7a96d52a.p', 'rb'))
if 'rate' in data and data['rate'] is not None:
    try:
        rate = float(data['rate'])
    except (TypeError, ValueError):
        rate = 0.5
    if not (np.isfinite(rate) and 0.0 <= rate <= 1.0):
        rate = 0.5
    data['rate'] = rate
else:
    data['rate'] = 0.5
tensorflow.keras.layers.SpatialDropout3D(**data)