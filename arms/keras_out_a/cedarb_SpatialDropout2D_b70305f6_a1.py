import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/b70305f6d912d1edce6974046f1b921db0268053.p', 'rb'))


def sanitize_rate(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        value = list(value)
        if len(value) == 1:
            return float(value[0])
        return 0.5
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.5


if 'rate' in data:
    data['rate'] = sanitize_rate(data['rate'])

tensorflow.keras.layers.SpatialDropout2D(**data)