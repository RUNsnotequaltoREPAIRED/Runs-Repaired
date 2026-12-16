import pickle
import numpy as np
import tensorflow


data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/27d870038fd3c5c3aa23f6cbddd4e221f57d2a82.p', 'rb'))


def to_scalar(v):
    if isinstance(v, np.ndarray):
        flat = v.ravel()
        v = flat[0] if flat.size > 0 else None
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, bytes):
        v = v.decode()
    return v


data = {k: to_scalar(v) for k, v in data.items()}

tensorflow.keras.layers.SpatialDropout3D(**data)