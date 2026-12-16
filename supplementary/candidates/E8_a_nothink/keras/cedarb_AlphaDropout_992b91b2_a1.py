import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/992b91b299150a7495a9a6bd16647db33637dad4.p', 'rb'))
if 'seed' in data and data['seed'] is not None:
    try:
        data['seed'] = int(data['seed'])
    except (TypeError, ValueError):
        data['seed'] = None
tensorflow.keras.layers.AlphaDropout(**data)