import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/1d7017b5641a75c0ea45c8231a570fc5400a88a3.p', 'rb'))


def _scalarize(value):
    if isinstance(value, np.ndarray):
        if value.size >= 1:
            return value.reshape(-1)[0].item()
        return None
    return value


data = {key: _scalarize(value) for key, value in data.items()}

tensorflow.keras.layers.SpatialDropout2D(**data)