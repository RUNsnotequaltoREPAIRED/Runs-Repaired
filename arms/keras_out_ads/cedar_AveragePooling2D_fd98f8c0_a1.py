import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import pickle
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AveragePooling2D/fd98f8c09cfa2786eaab97161905bdfbb66c46e8.p', 'rb'))

if 'pool_size' not in data or data.get('pool_size') is None:
    data['pool_size'] = (2, 2)

tensorflow.keras.layers.AveragePooling2D(**data)