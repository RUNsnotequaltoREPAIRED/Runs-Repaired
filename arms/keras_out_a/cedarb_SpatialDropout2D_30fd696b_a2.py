import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/30fd696bdcda9f3a198c56a45624bdc8916bf0e6.p', 'rb'))
if 'rate' in data:
    try:
        rate = float(data['rate'])
    except (TypeError, ValueError):
        rate = 0.5
    if not (np.isfinite(rate) and 0.0 <= rate <= 1.0):
        rate = min(max(rate, 0.0), 1.0) if np.isfinite(rate) else 0.5
    data['rate'] = rate
tensorflow.keras.layers.SpatialDropout2D(**data)