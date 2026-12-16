import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/75613b4a075d2e9cd0530de286adca4e43b2ceb0.p', 'rb'))

if isinstance(data, dict):
    size = data.get('size', None)
    if size is not None:
        try:
            flattened = np.ravel(np.asarray(size))
            size = tuple(int(s) for s in flattened[:3])
            if len(size) != 3 or any((not isinstance(s, int)) or s <= 0 for s in size):
                raise ValueError("Invalid size values")
        except Exception:
            size = (2, 2, 2)
        data['size'] = size

tensorflow.keras.layers.UpSampling3D(**data)