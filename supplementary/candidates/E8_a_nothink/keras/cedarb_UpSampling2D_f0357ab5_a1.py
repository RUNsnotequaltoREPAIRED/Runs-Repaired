import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/f0357ab53f864f1f6a4a806e94651d6b59f86734.p', 'rb'))

if isinstance(data, dict):
    size = data.get('size', None)
    if size is not None:
        if isinstance(size, (tuple, list)):
            size = tuple(int(s) if (isinstance(s, (int, np.integer)) and s > 0) else 2 for s in size)
        elif isinstance(size, (int, np.integer)) and size > 0:
            size = int(size)
        else:
            size = (2, 2)
        data['size'] = size
    else:
        data['size'] = (2, 2)
elif isinstance(data, (tuple, list)):
    data = [int(a) if (isinstance(a, (int, np.integer)) and a > 0) else 2 for a in data]
    data = tuple(data) if len(data) == 2 else (2, 2)

tensorflow.keras.layers.UpSampling2D(**data) if isinstance(data, dict) else tensorflow.keras.layers.UpSampling2D(*data)