import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/a48d8f87c570ddd6ff121775ebf4ffdc9b42964c.p', 'rb'))
if 'rate' in data and data['rate'] is not None:
    rate = np.asarray(data['rate']).ravel()[0]
    data['rate'] = float(min(max(rate, 0.0), 1.0))
if data.get('seed') is not None:
    data['seed'] = int(np.asarray(data['seed']).ravel()[0])
tensorflow.keras.layers.SpatialDropout2D(**data)