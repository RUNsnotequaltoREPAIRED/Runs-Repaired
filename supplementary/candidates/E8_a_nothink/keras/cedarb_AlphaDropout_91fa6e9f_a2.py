import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/91fa6e9fa9ae649139e586dd92dbf7c72a559d70.p', 'rb'))

# Sanitize kwargs: keep only arguments accepted by AlphaDropout,
# converting numpy scalars to plain Python types.
supported = {'rate', 'noise_shape', 'seed', 'name', 'trainable', 'dtype'}
kwargs = {}
for k, v in data.items():
    if k not in supported:
        continue
    if isinstance(v, np.generic):
        v = v.item()
    elif isinstance(v, np.ndarray) and v.ndim == 0:
        v = v.item()
    kwargs[k] = v

if 'seed' in kwargs:
    seed = kwargs.pop('seed')
    tensorflow.random.set_seed(int(seed))

tensorflow.keras.layers.AlphaDropout(**kwargs)