import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/60cf1ab8664b7da32a66f9853a6a558dbd20fe6f.p', 'rb'))

for k, v in list(data.items()):
    if isinstance(v, (list, tuple, np.ndarray)):
        arr = np.asarray(v).ravel()
        if arr.size > 0:
            data[k] = arr[0].item() if hasattr(arr[0], 'item') else arr[0]

tensorflow.keras.layers.SpatialDropout1D(**data)