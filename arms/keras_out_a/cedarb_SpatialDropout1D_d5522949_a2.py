import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/d55229497f960151a60279ac566181af4f89ea60.p', 'rb'))

if 'rate' in data:
    try:
        rate = float(data['rate'])
    except (TypeError, ValueError):
        rate = 0.0
    if not np.isfinite(rate) or rate < 0.0 or rate >= 1.0:
        rate = min(max(rate if np.isfinite(rate) else 0.0, 0.0), 0.5)
    data['rate'] = rate

tensorflow.keras.layers.SpatialDropout1D(**data)