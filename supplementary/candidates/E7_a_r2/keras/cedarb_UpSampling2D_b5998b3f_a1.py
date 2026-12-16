import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/b5998b3f8c15d97bb871aacb328a8985e17e083e.p', 'rb'))


def _to_positive_int(v):
    try:
        v = int(v)
    except (TypeError, ValueError):
        return 1
    v = abs(v)
    return v if v > 0 else 1


size = data.get('size', None)
if size is not None:
    if isinstance(size, (tuple, list)):
        data['size'] = tuple(_to_positive_int(s) for s in size)
    else:
        data['size'] = _to_positive_int(size)

tensorflow.keras.layers.UpSampling2D(**data)