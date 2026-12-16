import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.InputLayer/bf21a9e8fbc5a3846fb05b4fa0859e0917b2202f.p', 'rb'))

if 'shape' not in data and 'batch_input_shape' not in data and 'input_tensor' not in data:
    data['shape'] = (1,)

tensorflow.keras.layers.InputLayer(**data)