import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/992b91b299150a7495a9a6bd16647db33637dad4.p', 'rb'))
if 'seed' in data and not isinstance(data['seed'], int):
    data['seed'] = int(data['seed']) if np.isscalar(data['seed']) else int(np.array(data['seed']).flat[0])
tensorflow.keras.layers.AlphaDropout(**data)