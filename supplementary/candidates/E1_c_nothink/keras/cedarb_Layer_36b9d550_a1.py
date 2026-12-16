import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/36b9d550054df7864058dda9424e9ae5.p'.replace('36b9d550054df7864058dda9424e9ae5.p', '36b9d550054df7864058dda9424e9ae5ad511257.p'), 'rb'))
# 'dynamic': True was removed; Layer will default to graph (static) execution rather than eager/dynamic mode
data.pop('dynamic', None)
tensorflow.keras.layers.Layer(**data)