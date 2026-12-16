import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/69e52655bd026325b1cb01c004dfbd6cf0b5c400.p', 'rb'))
data = {k: (float(np.asarray(v).ravel()[0]) if k == 'rate' else v) for k, v in data.items()}
tensorflow.keras.layers.SpatialDropout1D(**data)