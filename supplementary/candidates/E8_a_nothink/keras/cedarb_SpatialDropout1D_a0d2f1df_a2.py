import pickle
import numpy as np
import tensorflow
try:
    data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/a0d2f1df48fa5713bed669d1468a1218e9db97aa.p', 'rb'))
except Exception:
    data = {}
if not isinstance(data, dict):
    data = {}
rate = data.get('rate', 0.5)
try:
    rate = float(rate)
except Exception:
    rate = 0.5
if rate < 0.0:
    rate = 0.0
if rate > 1.0:
    rate = 1.0
data['rate'] = rate
tensorflow.keras.layers.SpatialDropout1D(**data)