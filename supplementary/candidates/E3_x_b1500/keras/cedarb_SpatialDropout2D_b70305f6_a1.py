import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/b70305f6d912d1edce6974046f1b921db0268053.p', 'rb'))

if not isinstance(data, dict):
    data = {}

rate = data.get('rate', None)
if isinstance(rate, (list, tuple, np.ndarray)):
    rate = rate[0] if len(rate) > 0 else None

if rate is None or isinstance(rate, (bool, str)) or not isinstance(rate, (int, float, np.integer, np.floating)) or not (0.0 <= float(rate) <= 1.0):
    rate = 0.5

data['rate'] = float(rate)

tensorflow.keras.layers.SpatialDropout2D(**data)