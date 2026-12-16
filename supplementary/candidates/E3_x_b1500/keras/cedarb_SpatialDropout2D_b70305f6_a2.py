import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/b70305f6d912d1edce6974046f1b921db0268053.p', 'rb'))

# Sanitize the 'rate' argument so it is a valid float between 0 and 1
if 'rate' in data:
    rate = data['rate']
    if isinstance(rate, (list, tuple, np.ndarray)):
        rate = rate[0] if len(rate) > 0 else 0.5
    if not isinstance(rate, (int, float, np.integer, np.floating)):
        rate = 0.5
    rate = float(rate)
    if not (0.0 <= rate <= 1.0):
        rate = 0.5
    data['rate'] = rate

tensorflow.keras.layers.SpatialDropout2D(**data)