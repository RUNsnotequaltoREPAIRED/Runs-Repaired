import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/9d13354f6f576d0de606bb48886cf4e0ef74fb67.p', 'rb'))

if isinstance(data, dict) and 'rate' in data:
    rate = data['rate']
    if isinstance(rate, (np.ndarray, list, tuple)):
        arr = np.asarray(rate).ravel()
        rate = arr.item() if arr.size == 1 else arr[0]
    data['rate'] = float(rate)

tensorflow.keras.layers.SpatialDropout2D(**data)