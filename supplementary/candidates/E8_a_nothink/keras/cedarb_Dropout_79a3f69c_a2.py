import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/79a3f69c1b073df0a16bdb47eb1b07c4e24cffaf.p', 'rb'))
if 'seed' in data and data['seed'] is not None and not isinstance(data['seed'], int):
    data['seed'] = int(data['seed'])
tensorflow.keras.layers.Dropout(**data)