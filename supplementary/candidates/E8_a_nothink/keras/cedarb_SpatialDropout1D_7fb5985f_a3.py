import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/7fb5985f23a2f3a665040c7ec888e4b418169c9c.p', 'rb'))

if isinstance(data, dict):
    for k, v in data.items():
        if isinstance(v, (np.ndarray, list, tuple)) and getattr(v, 'size', len(v)) == 1:
            data[k] = np.ravel(v)[0]

tensorflow.keras.layers.SpatialDropout1D(**data)