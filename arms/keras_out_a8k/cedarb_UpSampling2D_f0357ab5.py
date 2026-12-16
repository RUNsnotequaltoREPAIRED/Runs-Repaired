import pickle
import numpy as np
import tensorflow

path = 'tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/f0357ab53f864f1f6a4a806e94651d6b59f86734.p'
with open(path, 'rb') as f:
    data = pickle.load(f)

if 'size' in data and data['size'] is not None:
    raw_size = data['size']
    if isinstance(raw_size, (int, np.integer)):
        raw_size = (raw_size, raw_size)
    raw_size = tuple(int(v) for v in raw_size)
    raw_size = tuple(v if v > 0 else 2 for v in raw_size)
    data['size'] = raw_size

tensorflow.keras.layers.UpSampling2D(**data)