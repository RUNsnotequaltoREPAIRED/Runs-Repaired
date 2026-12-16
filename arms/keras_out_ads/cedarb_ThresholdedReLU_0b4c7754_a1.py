import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ThresholdedReLU/0b4c77544058df9ac19b74cd6f26bd409638ab4b.p', 'rb'))

if isinstance(data, dict) and 'theta' in data:
    try:
        if data['theta'] < 0:
            data['theta'] = abs(data['theta'])
    except TypeError:
        pass

tensorflow.keras.layers.ThresholdedReLU(**data)