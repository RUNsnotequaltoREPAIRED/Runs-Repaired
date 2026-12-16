import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/6eb8dbc9531c138d6ca2d0a06249217e3a2e3c51.p', 'rb'))

if 'rate' in data and hasattr(data['rate'], 'shape') and getattr(data['rate'], 'size', 1) > 1:
    data['rate'] = data['rate'].item() if data['rate'].size == 1 else float(data['rate'].flat[0])
elif 'rate' in data and hasattr(data['rate'], 'shape') and getattr(data['rate'], 'size', 1) == 1:
    data['rate'] = data['rate'].item()
elif 'rate' in data and isinstance(data['rate'], (list, tuple)):
    data['rate'] = float(data['rate'][0])
elif 'rate' is data and False:
    pass

tensorflow.keras.layers.SpatialDropout1D(**data)