import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/126dff1d337433cb5bc729c3c7786fa3ebba5643.p', 'rb'))

# Keep only the arguments accepted by tf.keras.layers.Layer
valid_keys = ('name', 'trainable', 'dtype', 'batch_input_shape', 'weights')
kwargs = {k: v for k, v in data.items() if k in valid_keys}

# Ensure dtype is a tf.DType / valid dtype value, not an arbitrary string
if 'dtype' in kwargs:
    try:
        kwargs['dtype'] = tensorflow.dtypes.as_dtype(kwargs['dtype']).as_numpy_dtype
    except Exception:
        del kwargs['dtype']

tensorflow.keras.layers.Layer(**kwargs)