import pickle
import numpy as np
import tensorflow


def _to_scalar(value):
    arr = np.asarray(value)
    if arr.dtype == object or arr.size != 1:
        return _to_scalar(np.ravel(arr)[0])
    return arr.item()


data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/b1c9145a848d698e3ce4919fef8ab0466266e47b.p', 'rb'))

if data.get('rate') is not None:
    data['rate'] = float(_to_scalar(data['rate']))

if data.get('seed') is not None:
    data['seed'] = int(_to_scalar(data['seed']))

if data.get('noise_shape') is not None:
    data['noise_shape'] = tuple(
        None if d is None else int(_to_scalar(d))
        for d in np.ravel(np.asarray(data['noise_shape'], dtype=object))
    )

tensorflow.keras.layers.SpatialDropout2D(**data)