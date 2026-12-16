import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/745a432213221d1d5ba1fb26abb2b590ab4827ce.p', 'rb'))

rate = data.get('rate', None)
if isinstance(rate, (np.ndarray, list, tuple)):
    arr = np.ravel(np.asarray(rate, dtype=float))
    data['rate'] = float(arr[0]) if arr.size > 0 else 0.0
if 'rate' in data:
    data['rate'] = min(max(float(data['rate']), 0.0), 1.0)

if 'noise_shape' in data and isinstance(data['noise_shape'], np.ndarray):
    data['noise_shape'] = tuple(int(d) for d in np.ravel(data['noise_shape']))

if 'seed' in data and isinstance(data['seed'], np.ndarray):
    seed_arr = np.ravel(data['seed'])
    data['seed'] = int(seed_arr[0]) if seed_arr.size > 0 else None

tensorflow.keras.layers.Dropout(**data)