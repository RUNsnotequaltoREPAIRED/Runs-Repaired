import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/f0af127715bc158611d45bd800e7dea3b13d7303.p', 'rb'))

if isinstance(data, dict) and 'seed' in data and data['seed'] is not None:
    try:
        seed = int(data['seed'])
        # Clamp into the valid int32 range for Keras seed tensors
        seed = max(min(seed, 2**31 - 1), -(2**31))
        data['seed'] = seed
    except (TypeError, ValueError, OverflowError):
        data['seed'] = 42

tensorflow.keras.layers.AlphaDropout(**data)