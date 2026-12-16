import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/a0d2f1df48fa5713bed669d1468a1218e9db97aa.p', 'rb'))

if not isinstance(data, dict):
    data = {'rate': data}

if 'rate' in data and data['rate'] is not None:
    rate = np.asarray(data['rate'], dtype=float)
    if rate.size == 1:
        rate = float(rate.reshape(-1)[0])
    else:
        rate = float(np.mean(rate))
    rate = min(max(rate, 0.0), 1.0)
    data['rate'] = rate

if 'seed' in data and data['seed'] is not None and not isinstance(data['seed'], int):
    seed = np.asarray(data['seed'])
    data['seed'] = int(seed.reshape(-1)[0]) if seed.size > 0 else None

tensorflow.keras.layers.SpatialDropout1D(**data)