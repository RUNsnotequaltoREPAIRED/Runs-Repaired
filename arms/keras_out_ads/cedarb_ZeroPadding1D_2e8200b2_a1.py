import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ZeroPadding1D/2e8200b28974f942a576d789273ad7024e6f9657.p', 'rb'))

if not isinstance(data, dict):
    data = {}

padding = data.get('padding', 1)

def _sanitize(p):
    if isinstance(p, (tuple, list)):
        return tuple(max(0, int(v)) for v in p)
    try:
        return max(0, int(p))
    except (TypeError, ValueError):
        return 1

data['padding'] = _sanitize(padding)

tensorflow.keras.layers.ZeroPadding1D(**data)