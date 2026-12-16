import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/60cf1ab8664b7da32a66f9853a6a558dbd20fe6f.p', 'rb'))
data = {k: (float(np.asarray(v).item()) if k == 'rate' else v) for k, v in data.items()}
tensorflow.keras.layers.SpatialDropout1D(**data)