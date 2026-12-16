import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/8def51717971e4f9db84fd64c936ce79ccbf9967.p', 'rb'))

if isinstance(data.get('rate'), np.ndarray):
    data['rate'] = float(np.ravel(data['rate'])[0])
elif isinstance(data.get('rate'), (list, tuple)):
    data['rate'] = float(data['rate'][0])

rate = float(data.get('rate', 0.0))
if not 0 <= rate <= 1:
    rate = min(max(rate, 0.0), 1.0)
data['rate'] = rate

tensorflow.keras.layers.SpatialDropout1D(**data)