import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/f0af127715bc158611d45bd800e7dea3b13d7303.p', 'rb'))
if 'seed' in data and not isinstance(data['seed'], int):
    data['seed'] = int(data['seed'].flat[0]) if hasattr(data['seed'], 'flat') else int(data['seed'])
tensorflow.keras.layers.AlphaDropout(**data)